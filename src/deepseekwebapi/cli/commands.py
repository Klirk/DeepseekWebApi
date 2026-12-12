"""Object-oriented CLI command handlers."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import os
import shutil
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..api import ApiServer
from ..auth import (
    BrowserLocator,
    BrowserWindowSession,
    LoginFlowService,
    TokenAuthenticator,
)
from ..core.constants import DEFAULT_CLIENT_VERSION, DEFAULT_HOST, MODEL_IDS, USER_TOKEN_ENV
from ..core.credentials import AppPaths, CredentialStore, TokenExtractor
from ..core.errors import AuthError, BadRequest, LoginError, UpstreamError
from ..core.logging import logger
from ..service import App, ChatJob
from ..upstream.client import DeepSeekClient


class CliCommand(ABC):
    """Base contract for individual CLI subcommands."""

    @abstractmethod
    def execute(self, args: argparse.Namespace) -> int:
        """Execute the subcommand and return an OS exit status code."""

    @staticmethod
    def build_app(args: argparse.Namespace, store: CredentialStore) -> App:
        """Construct an App runtime configured from parsed CLI arguments."""
        return App(
            store,
            keep_sessions=getattr(args, "keep_sessions", False),
            history_window=getattr(args, "history_window", 0) or 0,
            auto_continue=not getattr(args, "no_auto_continue", False),
            auto_refresh=not getattr(args, "no_auto_refresh", False),
            api_key=getattr(args, "api_key", None),
            cors=getattr(args, "cors", False),
            check_host=getattr(args, "host", DEFAULT_HOST) in ("127.0.0.1", "localhost", "::1"),
            max_concurrency=getattr(args, "max_concurrency", 4) or 4,
            proxy=getattr(args, "proxy", None),
        )


class LoginCommand(CliCommand):
    """Handles interactive, browser-import, and manual token login."""

    @staticmethod
    def _manual_login(store: CredentialStore, token: str | None) -> int:
        text = token
        if text is None:
            logger.say("Paste your DeepSeek userToken and press Enter. Find it in the browser at")
            logger.say(
                "DevTools (F12) > Application > Local Storage > "
                "https://chat.deepseek.com > userToken."
            )
            logger.say("A request copied with DevTools 'Copy as cURL' works too.")
            lines: list[str] = []
            try:
                while len(lines) < 400:
                    line = input("> " if not lines else "")
                    lines.append(line)
                    if not line.rstrip().endswith(("^", "\\", "`")) and (
                        line.strip() or len(lines) > 1
                    ):
                        break
            except EOFError, KeyboardInterrupt:
                logger.say()
            text = "\n".join(lines)
        return LoginFlowService.save_manual(store, text or "")

    @classmethod
    def run_interactive(
        cls,
        store: CredentialStore,
        *,
        browser: str | None = None,
        timeout: float = 300.0,
        manual: bool = False,
        token: str | None = None,
        no_import: bool = False,
    ) -> int:
        """Run the login workflow with explicit options."""
        if token is not None or manual:
            return cls._manual_login(store, token)
        if not no_import and not browser:
            logger.say(
                "Looking for a DeepSeek login in your browsers (Chrome, Edge, Brave, ...)..."
            )
            creds = TokenAuthenticator.import_browser_login()
            if creds:
                logger.say(
                    "Using it. Signing out of DeepSeek in that browser also signs out this script."
                )
                return LoginFlowService.finish(store, creds)
            logger.say("None found, so a browser window will open for you to sign in.\n")
        picked = BrowserLocator.pick(browser)
        if not picked:
            if browser:
                logger.say(f"Browser not found: {browser}")
            else:
                logger.say(
                    "No Chromium-based browser found "
                    "(looked for Google Chrome, Microsoft Edge, Brave and Chromium)."
                )
            logger.say(
                "Install one, pass --browser <path-to-browser.exe>, "
                "or paste a token with: login --manual"
            )
            if sys.stdin is not None and sys.stdin.isatty():
                return cls._manual_login(store, None)
            return 1
        kind, exe = picked
        logger.say(f"Opening {kind}: {exe}")
        logger.say(
            "Sign in to DeepSeek in that window (Google, email or phone). It is an ordinary browser"
        )
        logger.say(
            "window that nothing controls, so the captcha behaves as usual. "
            "It closes by itself a few"
        )
        logger.say(
            "seconds after you are signed in; if it doesn't, close it yourself "
            "and the login is picked up."
        )
        logger.say(f"Waiting up to {int(timeout)} seconds; press Ctrl+C to cancel.")
        try:
            creds = BrowserWindowSession.login(exe, AppPaths.browser_profile_dir(), timeout=timeout)
        except LoginError as exc:
            logger.say(f"Login failed: {exc}")
            logger.say(
                "If the captcha keeps failing: sign in to chat.deepseek.com "
                "in the browser you normally"
            )
            logger.say(
                "use and run 'login' again (it reuses that login), "
                "or paste a token with 'login --manual'."
            )
            return 1
        except KeyboardInterrupt:
            logger.say("Cancelled.")
            return 130
        return LoginFlowService.finish(store, creds)

    def execute(self, args: argparse.Namespace) -> int:
        store = CredentialStore(AppPaths.credentials_path())
        return self.run_interactive(
            store,
            browser=args.browser,
            timeout=args.timeout,
            manual=args.manual,
            token=args.token,
            no_import=args.no_import,
        )


class LogoutCommand(CliCommand):
    """Deletes saved credentials and optionally removes the browser profile."""

    @staticmethod
    def _remove_tree(path: Path) -> None:
        def make_writable(func: Callable[..., Any], target: str, *_: Any) -> None:
            os.chmod(target, 0o700)
            func(target)

        shutil.rmtree(path, onexc=make_writable)

    def execute(self, args: argparse.Namespace) -> int:
        store = CredentialStore(AppPaths.credentials_path())
        logger.say("Removed the saved token." if store.delete() else "No saved token to remove.")
        profile = AppPaths.browser_profile_dir()
        if args.all and profile.exists():
            try:
                self._remove_tree(profile)
                logger.say(f"Removed the browser profile ({profile}).")
            except OSError as exc:
                logger.say(
                    f"Could not remove {profile}: {exc} (close the login browser window first)"
                )
                return 1
        elif profile.exists():
            logger.say(
                "The browser profile was kept (the next login is quicker); "
                "use 'logout --all' to remove it."
            )
        return 0


class StatusCommand(CliCommand):
    """Displays credential state and validates the active login against DeepSeek."""

    @staticmethod
    async def _check_async(store: CredentialStore) -> tuple[str, frozenset[str]]:
        async with DeepSeekClient(store) as client:
            access = await client.access_token(force=True)
            types = await client.enabled_model_types(access)
            return client.account.get("email") or "(unknown)", types

    def execute(self, args: argparse.Namespace) -> int:
        store = CredentialStore(
            AppPaths.credentials_path(), env_token=os.environ.get(USER_TOKEN_ENV)
        )
        creds = store.get()
        token = TokenExtractor.extract(creds.get("token"))
        origin = TokenAuthenticator.describe_source(creds)
        logger.say(f"Data folder     : {AppPaths.app_dir()}")
        logger.say(
            f"Credentials     : {store.path} ({'found' if store.path.exists() else 'not found'})"
        )
        suffix = " (from DEEPSEEK_USER_TOKEN)" if store.env_token else ""
        logger.say(f"Token           : {TokenExtractor.mask(token)}{suffix}")
        logger.say(f"Login from      : {origin}")
        logger.say(f"Client version  : {creds.get('client_version') or DEFAULT_CLIENT_VERSION}")
        if not token:
            logger.say("Not logged in. Run: deepseekwebapi login")
            return 1
        try:
            email, types = asyncio.run(self._check_async(store))
        except UpstreamError as exc:
            logger.say(f"Check failed    : {exc}")
            return 1
        logger.say(f"Account         : {email}")
        logger.say(f"Model types     : {', '.join(sorted(types))}")
        return 0


class ChatCommand(CliCommand):
    """Runs a single prompt completion directly in the terminal."""

    @staticmethod
    async def _chat_async(app: App, body: dict[str, Any]) -> int:
        out = sys.stdout
        in_reasoning = False
        async with app:
            events = ChatJob(app, body).run()
            try:
                async for event in events:
                    match event:
                        case ("reasoning", text):
                            if not in_reasoning:
                                out.write("[thinking]\n")
                                in_reasoning = True
                            out.write(text)
                        case ("content", text):
                            if in_reasoning:
                                out.write("\n[/thinking]\n\n")
                                in_reasoning = False
                            out.write(text)
                        case ("end", end_payload):
                            out.write("\n")
                            if end_payload.get("error"):
                                logger.say(f"Error: {end_payload['error']}")
                                return 1
                    out.flush()
            finally:
                await events.aclose()
        return 0

    def execute(self, args: argparse.Namespace) -> int:
        store = CredentialStore(
            AppPaths.credentials_path(), env_token=os.environ.get(USER_TOKEN_ENV)
        )
        app = self.build_app(args, store)
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [{"role": "user", "content": " ".join(args.prompt)}],
            "stream": True,
        }
        if args.think:
            body["thinking_enabled"] = True
        if args.search:
            body["search_enabled"] = True
        try:
            return asyncio.run(self._chat_async(app, body))
        except (UpstreamError, BadRequest) as exc:
            logger.say(f"Error: {exc}")
            return 1
        except KeyboardInterrupt:
            logger.say("\nCancelled.")
            return 130


class ServeCommand(CliCommand):
    """Runs the local OpenAI-compatible async HTTP API server."""

    @staticmethod
    def _is_unspecified_host(host: str) -> bool:
        try:
            return ipaddress.ip_address(host).is_unspecified
        except ValueError:
            return False

    async def _serve_async(self, args: argparse.Namespace, store: CredentialStore) -> int:
        app = self.build_app(args, store)
        async with app:
            account = ""
            try:
                await app.client.access_token(force=True)
                account = app.client.account.get("email") or ""
            except AuthError as exc:
                logger.log(f"{exc}", "WARN")
            except UpstreamError as exc:
                logger.log(f"Could not reach DeepSeek yet: {exc}", "WARN")
            try:
                server = ApiServer((args.host, args.port), app, manage_lifespan=False)
            except OSError as exc:
                logger.say(f"Could not listen on {args.host}:{args.port}: {exc}")
                logger.say(f"Another program may be using the port; try --port {args.port + 1}.")
                return 1
            shown_host = "127.0.0.1" if self._is_unspecified_host(args.host) else args.host
            if ":" in shown_host:
                shown_host = f"[{shown_host}]"
            logger.say("DeepSeek Web API is running")
            logger.say(f"  Base URL : http://{shown_host}:{server.server_address[1]}/v1")
            key_info = (
                "required (--api-key)"
                if app.api_key
                else "any value works (use --api-key to require one)"
            )
            logger.say(f"  API key  : {key_info}")
            if account:
                logger.say(f"  Account  : {account}")
            logger.say(f"  Models   : {', '.join(MODEL_IDS[:4])}, ... (GET /v1/models)")
            if args.host not in ("127.0.0.1", "localhost", "::1") and not app.api_key:
                logger.say(
                    "  WARNING  : listening beyond localhost without --api-key; "
                    "anyone on your network can use your account."
                )
            logger.say("Press Ctrl+C to stop.")
            await server.serve()
            logger.say("\nStopping.")
        return 0

    def execute(self, args: argparse.Namespace) -> int:
        store = CredentialStore(
            AppPaths.credentials_path(),
            env_token=args.token or os.environ.get(USER_TOKEN_ENV),
        )
        if not TokenExtractor.extract(store.get().get("token")):
            if args.no_auto_login:
                logger.say("Not logged in. Run: deepseekwebapi login")
                return 1
            logger.say("No saved DeepSeek login yet - starting the browser login first.\n")
            code = LoginCommand.run_interactive(store, browser=args.browser)
            if code != 0:
                return code
            logger.say()
        try:
            return asyncio.run(self._serve_async(args, store))
        except KeyboardInterrupt:
            logger.say("\nStopping.")
            return 0


class GuiCommand(CliCommand):
    """Launches the optional Tkinter desktop window."""

    def execute(self, args: argparse.Namespace) -> int:
        from ..gui import GuiApplication

        return GuiApplication.run_from_args(args)


class CliCommandRegistry:
    """Maps CLI subcommand names to their command handler instances."""

    def __init__(self) -> None:
        self._commands: dict[str, CliCommand] = {
            "serve": ServeCommand(),
            "login": LoginCommand(),
            "logout": LogoutCommand(),
            "status": StatusCommand(),
            "chat": ChatCommand(),
            "gui": GuiCommand(),
        }

    def get(self, name: str) -> CliCommand:
        """Return the handler for the named subcommand."""
        return self._commands[name]

    @property
    def names(self) -> set[str]:
        """Return the set of supported subcommand names."""
        return set(self._commands.keys())


cmd_login = LoginCommand().execute
cmd_logout = LogoutCommand().execute
cmd_status = StatusCommand().execute
cmd_chat = ChatCommand().execute
cmd_serve = ServeCommand().execute
cmd_gui = GuiCommand().execute
