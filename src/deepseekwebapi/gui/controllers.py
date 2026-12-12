"""Focused controllers for GUI account, server, and test-chat workflows."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..api import ApiServer
from ..auth import (
    BrowserLocator,
    BrowserWindowSession,
    LoginFlowService,
    TokenAuthenticator,
)
from ..core.constants import DEFAULT_HOST, USER_TOKEN_ENV
from ..core.credentials import AppPaths, TokenExtractor
from ..core.errors import AuthError, BadRequest, LoginError, UpstreamError
from ..core.logging import logger
from ..service import App, ChatJob
from ..upstream.client import DeepSeekClient
from .settings import GUI_DEFAULTS, NetworkProbe

if TYPE_CHECKING:
    from .app import DesktopApp


class AccountController:
    """Manages DeepSeek account status checks and sign-in/sign-out flows."""

    def __init__(self, gui: DesktopApp) -> None:
        self._gui = gui
        self.login_busy = False
        self.login_cancel: threading.Event | None = None

    def _set_account(self, color: str, title: str, detail: str) -> None:
        gui = self._gui
        gui.paint_dot(gui.account_dot, color)
        gui.account_var.set(title)
        gui.account_detail_var.set(detail)
        self.update_buttons()

    def update_buttons(self) -> None:
        """Enable or disable sign-in controls based on active login state."""
        gui = self._gui
        busy = self.login_busy
        for button in (gui.btn_import, gui.btn_window, gui.btn_paste):
            gui.set_enabled(button, not busy)
        signed_in = bool(TokenExtractor.extract(gui.store.get().get("token")))
        gui.set_enabled(gui.btn_signout, signed_in and not busy and not gui.store.env_token)
        if busy and self.login_cancel is not None:
            gui.btn_cancel.grid()
        else:
            gui.btn_cancel.grid_remove()

    def refresh(self, check: bool = False) -> None:
        """Refresh the account status label and optionally verify with DeepSeek."""
        gui = self._gui
        creds = gui.store.get()
        if not TokenExtractor.extract(creds.get("token")):
            self._set_account(
                "bad",
                "Not signed in",
                "Sign in at chat.deepseek.com in Chrome, Edge or Brave, then click "
                '"Use my browser\'s login", or click "Open sign-in window".',
            )
            return
        email = creds.get("email") or ""
        detail = f"Login from {TokenAuthenticator.describe_source(creds)}"
        if gui.store.env_token:
            detail = f"Login from the {USER_TOKEN_ENV} environment variable"
        title = f"Signed in as {email}" if email else "Signed in"
        if not check:
            self._set_account("ok", title, detail)
            return
        self._set_account("muted", title, detail + "  |  checking with DeepSeek...")

        async def check_async() -> tuple[str, frozenset[str]]:
            async with DeepSeekClient(gui.store) as client:
                access = await client.access_token(force=True)
                types = await client.enabled_model_types(access)
                return client.account.get("email") or "", types

        def work() -> None:
            try:
                who, types = asyncio.run(check_async())
            except AuthError:
                gui.call(
                    self._set_account,
                    "bad",
                    "The saved login no longer works",
                    "DeepSeek rejected it (you signed out, or it expired). Sign in again.",
                )
                return
            except UpstreamError as exc:
                gui.call(
                    self._set_account,
                    "warn",
                    title,
                    f"{detail}  |  could not reach DeepSeek: {exc}",
                )
                return
            except Exception as exc:
                logger.debug(traceback.format_exc())
                gui.call(
                    self._set_account,
                    "warn",
                    title,
                    f"{detail}  |  account check failed: {exc}",
                )
                return
            resolved = who or email
            if resolved and resolved != email and not gui.store.env_token:
                gui.store.update(email=resolved)
            heading = f"Signed in as {resolved}" if resolved else "Signed in"
            gui.call(
                self._set_account,
                "ok",
                heading,
                f"{detail}  |  model types: {', '.join(sorted(types))}",
            )

        threading.Thread(target=work, daemon=True, name="account-check").start()

    def _run_login(
        self,
        title: str,
        work: Callable[[], bool],
        cancel: threading.Event | None = None,
        detail: str = "",
    ) -> None:
        self.login_busy = True
        self.login_cancel = cancel
        self._set_account("muted", title, detail)
        said: list[str] = []

        def runner() -> None:
            me = threading.get_ident()

            def collect(level: str, line: str) -> None:
                if level == "SAY" and line.strip() and threading.get_ident() == me:
                    said.append(line.strip())

            logger.add_sink(collect)
            error: str | None = None
            try:
                ok = bool(work())
            except LoginError as exc:
                ok, error = False, str(exc)
            except Exception as exc:
                logger.debug(traceback.format_exc())
                ok, error = False, f"Unexpected error: {exc}"
            finally:
                logger.remove_sink(collect)
            self._gui.call(self._login_done, ok, error, said)

        threading.Thread(target=runner, daemon=True, name="login").start()

    def _login_done(self, ok: bool, error: str | None, said: list[str]) -> None:
        gui = self._gui
        self.login_busy = False
        self.login_cancel = None
        for app in (gui.chat_app, gui.server_app):
            if app is not None:
                app.client.invalidate()
        self.refresh(check=ok)
        if not ok and error != "Cancelled." and not gui.closed:
            message = error or (said[-1] if said else "The login did not work; see the Log tab.")
            gui.messagebox.showwarning("DeepSeek login", message, parent=gui.root)

    def login_from_browser(self) -> None:
        """Import an active DeepSeek session from an installed Chromium browser."""

        def work() -> bool:
            creds = TokenAuthenticator.import_browser_login()
            if not creds:
                raise LoginError(
                    "No working DeepSeek login was found in Chrome, Edge, Brave, Chromium, "
                    "Vivaldi or Opera.\n\n"
                    "Sign in at chat.deepseek.com in one of them, wait a few seconds and try "
                    'again, or use "Open sign-in window".'
                )
            return LoginFlowService.finish(self._gui.store, creds) == 0

        self._run_login("Looking for a DeepSeek login in your browsers...", work)

    def login_in_window(self) -> None:
        """Launch a dedicated browser window for signing in to DeepSeek."""
        gui = self._gui
        picked = BrowserLocator.pick(None)
        if not picked:
            gui.messagebox.showerror(
                "DeepSeek login",
                "No Chromium-based browser was found "
                "(Google Chrome, Microsoft Edge, Brave or Chromium).\n\n"
                'Install one, or use "Paste a token...".',
                parent=gui.root,
            )
            return
        kind, exe = picked
        cancel = threading.Event()

        def work() -> bool:
            logger.say(f"Opening {kind}: {exe}")
            creds = BrowserWindowSession.login(
                exe, AppPaths.browser_profile_dir(), timeout=900, cancel=cancel
            )
            return LoginFlowService.finish(gui.store, creds) == 0

        self._run_login(
            f"Sign in to DeepSeek in the {BrowserLocator.browser_name(exe)} window...",
            work,
            cancel,
            "It is an ordinary browser window, so the captcha works as usual. "
            "It closes by itself a few seconds after you are signed in; "
            "if it doesn't, close it yourself.",
        )

    def cancel_login(self) -> None:
        """Signal any in-progress browser window login to cancel."""
        if self.login_cancel is not None:
            self.login_cancel.set()

    def login_paste(self) -> None:
        """Open a modal dialog to paste a userToken or Copy as cURL snippet."""
        gui = self._gui
        tk, ttk = gui.tk, gui.ttk
        dialog = tk.Toplevel(gui.root)
        dialog.title("Paste a DeepSeek token")
        dialog.transient(gui.root)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(
            body,
            wraplength=round(480 * gui.scale),
            justify="left",
            text=(
                "In your browser, open chat.deepseek.com and press F12. "
                "Under Application > Local Storage > https://chat.deepseek.com, "
                "copy the value of userToken and paste it below. A request copied "
                'with "Copy as cURL" works too.'
            ),
        ).pack(anchor="w")
        text = tk.Text(body, width=66, height=7, wrap="char", relief="solid", borderwidth=1)
        text.pack(fill="both", expand=True, pady=10)
        text.focus_set()
        row = ttk.Frame(body)
        row.pack(fill="x")

        def save() -> None:
            content = text.get("1.0", "end").strip()
            dialog.destroy()
            if content:
                self._run_login(
                    "Checking the token...",
                    lambda: LoginFlowService.save_manual(gui.store, content) == 0,
                )

        ttk.Button(row, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(row, text="Save", command=save).pack(side="right", padx=6)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.wait_visibility()
        dialog.grab_set()
        gui.paste_dialog = (dialog, text, save)

    def sign_out(self) -> None:
        """Remove saved credentials from disk and invalidate cached clients."""
        gui = self._gui
        if not gui.messagebox.askyesno(
            "Sign out",
            "Remove the saved DeepSeek login from this app?\n\nYour browser stays signed in.",
            parent=gui.root,
        ):
            return
        gui.store.delete()
        for app in (gui.chat_app, gui.server_app):
            if app is not None:
                app.client.invalidate()
        logger.log("Removed the saved DeepSeek login")
        self.refresh()


class ServerController:
    """Manages the background Uvicorn HTTP server lifecycle and status display."""

    def __init__(self, gui: DesktopApp) -> None:
        self._gui = gui
        self._server_thread: threading.Thread | None = None
        self.stopping = False

    def toggle(self) -> None:
        """Start or stop the local HTTP API server."""
        if self._gui.server:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        """Start the OpenAI-compatible Uvicorn server on a background daemon thread."""
        gui = self._gui
        if gui.server or self.stopping:
            return
        port = gui.parse_port()
        if port is None:
            gui.messagebox.showerror(
                "API server", "The port must be a number from 1 to 65535.", parent=gui.root
            )
            return
        concurrency = gui.parse_concurrency()
        if concurrency is None:
            gui.messagebox.showerror(
                "API server",
                "Max parallel requests must be a number from 1 to 32.",
                parent=gui.root,
            )
            return
        lan = bool(gui.lan_var.get())
        api_key = gui.key_var.get().strip()
        if (
            lan
            and not api_key
            and not gui.messagebox.askyesno(
                "No API key",
                "Without an API key, anyone on your network can use your DeepSeek account "
                "through this server.\n\nStart anyway?",
                parent=gui.root,
            )
        ):
            return
        host = "0.0.0.0" if lan else DEFAULT_HOST  # noqa: S104  # Explicit LAN binding option
        keep_sessions = bool(gui.keep_sessions_var.get())
        app = App(
            gui.store,
            keep_sessions=keep_sessions,
            api_key=api_key or None,
            cors=bool(gui.cors_var.get()),
            check_host=not lan,
            max_concurrency=concurrency,
        )
        try:
            server = ApiServer((host, port), app)
        except OSError as exc:
            other = port + 1 if port < 65535 else port - 1
            gui.messagebox.showerror(
                "API server",
                f"Port {port} is not available ({exc}).\n\nAnother program, or another copy of "
                f"this app, may be using it. Try port {other}.",
                parent=gui.root,
            )
            return
        gui.server = server
        gui.server_app = app
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="api-server")
        self._server_thread = thread
        thread.start()
        logger.log(
            f"API server running at {gui.base_url()}" + (" (open to your network)" if lan else "")
        )
        if not TokenExtractor.extract(gui.store.get().get("token")):
            logger.log("Not signed in yet: requests will fail until you sign in.", "WARN")
        gui.save_settings()
        self.update_state()

    def stop(self, then: Callable[[], None] | None = None) -> None:
        """Shut down the running Uvicorn HTTP server asynchronously."""
        gui = self._gui
        server, app, thread = gui.server, gui.server_app, self._server_thread
        if server is None or app is None:
            if then:
                then()
            return
        gui.server = None
        gui.server_app = None
        self._server_thread = None
        self.stopping = True
        self.update_state()

        def work() -> None:
            server.shutdown()
            if thread is not None and thread.is_alive():
                thread.join(timeout=10.0)
            server.server_close()
            gui.call(self._stopped, then)

        threading.Thread(target=work, daemon=True, name="api-server-stop").start()

    def _stopped(self, then: Callable[[], None] | None) -> None:
        self.stopping = False
        logger.log("API server stopped")
        self.update_state()
        if then:
            then()

    def update_state(self) -> None:
        """Synchronize server buttons, indicator dot, and URL widgets."""
        gui = self._gui
        server = gui.server
        running = server is not None
        if self.stopping:
            gui.server_btn.configure(text="Stopping...")
            gui.set_enabled(gui.server_btn, False)
            gui.paint_dot(gui.server_dot, "muted")
            gui.server_var.set("Stopping...")
        elif server is not None:
            gui.server_btn.configure(text="Stop server")
            gui.set_enabled(gui.server_btn, True)
            gui.paint_dot(gui.server_dot, "ok")
            state = "Running"
            if gui.server_app is not None and not gui.server_app.check_host:
                address = NetworkProbe.lan_address()
                port = server.server_address[1]
                state += (
                    f" | other devices: http://{address}:{port}/v1"
                    if address
                    else " | open to your network"
                )
            gui.server_var.set(state)
        else:
            gui.server_btn.configure(text="Start server")
            gui.set_enabled(gui.server_btn, True)
            gui.paint_dot(gui.server_dot, "muted")
            gui.server_var.set("Stopped")
        gui.set_enabled(gui.port_entry, not running and not self.stopping)
        gui.set_enabled(gui.lan_check, not running and not self.stopping)
        gui.set_enabled(gui.concurrency_entry, not running and not self.stopping)
        gui.url_var.set(gui.base_url())
        gui.update_connect()

    def format_stats(self) -> str:
        """Format the status bar request statistics text."""
        app = self._gui.server_app
        if app is None:
            return "The API server is stopped." if not self.stopping else ""
        stats = app.stats_snapshot()
        text = f"Requests: {stats['requests']}  |  failed: {stats['errors']}"
        last = stats["last"]
        if last is not None:
            at = time.strftime("%H:%M:%S", time.localtime(last["at"]))
            text += f"  |  last: {last['model']} -> {last['status']} in {last['seconds']}s at {at}"
        return text


class ChatController:
    """Manages interactive test-chat requests inside the GUI."""

    def __init__(self, gui: DesktopApp) -> None:
        self._gui = gui
        self.chat_stop: threading.Event | None = None
        self._chat_cancel: tuple[asyncio.AbstractEventLoop, asyncio.Task[None]] | None = None
        self.history: list[dict[str, str]] = []
        self._generation = 0

    def write(self, text: str, tag: str | None = None) -> None:
        """Append styled text to the chat output box."""
        widget = self._gui.chat_out
        widget.configure(state="normal")
        widget.insert("end", text, tag or ())
        widget.see("end")
        widget.configure(state="disabled")

    def _write_for_gen(self, generation: int, text: str, tag: str | None = None) -> None:
        if generation != self._generation:
            return
        self.write(text, tag)

    def send(self) -> None:
        """Send the prompt text to DeepSeek and stream the reply in the Try it tab."""
        gui = self._gui
        if self.chat_stop is not None:
            return
        text = gui.prompt.get("1.0", "end").strip()
        if not text:
            return
        self._generation += 1
        generation = self._generation
        gui.prompt.delete("1.0", "end")
        model = gui.model_var.get().strip() or str(GUI_DEFAULTS["model"])
        self.history.append({"role": "user", "content": text})
        self.write("You\n", "who")
        self.write(text + "\n\n")
        self.write(f"DeepSeek | {model}\n", "who")
        body: dict[str, Any] = {"model": model, "messages": list(self.history), "stream": True}
        if gui.think_var.get():
            body["thinking_enabled"] = True
        if gui.search_var.get():
            body["search_enabled"] = True
        stop = threading.Event()
        self.chat_stop = stop
        self._chat_cancel = None
        gui.set_enabled(gui.send_btn, False)
        gui.set_enabled(gui.stop_btn, True)
        gui.save_settings()

        async def run_chat_async() -> tuple[list[str], str | None]:
            answer: list[str] = []
            thinking = False
            error: str | None = None
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            if task is not None:
                self._chat_cancel = (loop, task)
            try:
                async with gui.chat_app:
                    events = ChatJob(gui.chat_app, body).run()
                    try:
                        async for event in events:
                            if stop.is_set():
                                break
                            match event:
                                case ("reasoning", chunk):
                                    if not thinking:
                                        thinking = True
                                        gui.call(
                                            self._write_for_gen,
                                            generation,
                                            "Thinking...\n",
                                            "meta",
                                        )
                                    gui.call(self._write_for_gen, generation, chunk, "reasoning")
                                case ("content", chunk):
                                    if thinking:
                                        thinking = False
                                        gui.call(self._write_for_gen, generation, "\n\n")
                                    answer.append(chunk)
                                    gui.call(self._write_for_gen, generation, chunk)
                                case ("end", end_payload) if end_payload.get("error"):
                                    error = end_payload["error"]
                    finally:
                        await events.aclose()
            except asyncio.CancelledError:
                if not stop.is_set():
                    raise
            finally:
                self._chat_cancel = None
            return answer, error

        def work() -> None:
            answer: list[str] = []
            error: str | None = None
            try:
                answer, error = asyncio.run(run_chat_async())
            except (UpstreamError, BadRequest) as exc:
                error = str(exc)
            except Exception as exc:
                logger.debug(traceback.format_exc())
                error = f"Unexpected error: {exc}"
            gui.call(self._done, generation, "".join(answer), error, stop.is_set())

        threading.Thread(target=work, daemon=True, name="try-it").start()

    def _done(self, generation: int, answer: str, error: str | None, stopped: bool) -> None:
        gui = self._gui
        if generation != self._generation:
            return
        self.chat_stop = None
        self._chat_cancel = None
        if error:
            self.write(("\n" if answer else "") + error, "error")
        if stopped:
            self.write(" [stopped]", "meta")
        if answer:
            self.history.append({"role": "assistant", "content": answer})
        elif self.history and self.history[-1]["role"] == "user":
            self.history.pop()
        self.write("\n\n")
        gui.set_enabled(gui.send_btn, True)
        gui.set_enabled(gui.stop_btn, False)
        if error and ("login" in error.lower() or "token" in error.lower()):
            gui.refresh_account(check=True)

    def stop(self) -> None:
        """Abort the active chat stream immediately."""
        if self.chat_stop is not None:
            self.chat_stop.set()
        cancel_info = self._chat_cancel
        if cancel_info is not None:
            loop, task = cancel_info
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)

    def new_chat(self) -> None:
        """Stop any running chat and clear conversation history."""
        self._generation += 1
        self.stop()
        self.chat_stop = None
        self._chat_cancel = None
        self.history = []
        self._gui.set_enabled(self._gui.send_btn, True)
        self._gui.set_enabled(self._gui.stop_btn, False)
        self._gui.chat_out.configure(state="normal")
        self._gui.chat_out.delete("1.0", "end")
        self._gui.chat_out.configure(state="disabled")
