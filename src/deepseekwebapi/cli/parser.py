"""Command-line argument parser builder for deepseekwebapi."""

from __future__ import annotations

import argparse
import os

from .._version import __version__
from ..core.constants import API_KEY_ENV, DEFAULT_HOST, DEFAULT_PORT, LEGACY_API_KEY_ENV


class CliParserBuilder:
    """Constructs the argument parser and subcommands for the CLI."""

    @staticmethod
    def build() -> argparse.ArgumentParser:
        """Build and return the configured top-level ArgumentParser."""
        common = argparse.ArgumentParser(add_help=False)
        common.add_argument("--verbose", "-v", action="store_true", help="debug logging")
        common.add_argument(
            "--proxy",
            help="HTTP(S) proxy for DeepSeek requests (default: system proxy)",
        )

        parser = argparse.ArgumentParser(
            prog="deepseekwebapi",
            description="DeepSeek Web (chat.deepseek.com) as an OpenAI-compatible API.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=(
                "examples:\n"
                "  deepseekwebapi gui                 open the desktop window\n"
                "  deepseekwebapi login               "
                "reuse your browser's DeepSeek login or sign in\n"
                "  deepseekwebapi                     start the API on http://127.0.0.1:20129/v1\n"
                "  deepseekwebapi serve --port 8080 --api-key secret\n"
                '  deepseekwebapi chat "Hello!" --think\n'
                "  deepseekwebapi status | logout [--all]"
            ),
        )
        parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
        sub = parser.add_subparsers(dest="command")

        serve = sub.add_parser(
            "serve", parents=[common], help="run the OpenAI-compatible server (default)"
        )
        serve.add_argument(
            "--host", default=DEFAULT_HOST, help=f"interface to listen on (default {DEFAULT_HOST})"
        )
        serve.add_argument(
            "--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})"
        )
        serve.add_argument(
            "--api-key",
            default=os.environ.get(API_KEY_ENV) or os.environ.get(LEGACY_API_KEY_ENV),
            help="require this API key from clients",
        )
        serve.add_argument("--token", help="use this DeepSeek userToken instead of the saved login")
        serve.add_argument("--browser", help="browser for the automatic first login")
        serve.add_argument(
            "--no-auto-login",
            action="store_true",
            help="don't open the browser login when not logged in",
        )
        serve.add_argument(
            "--no-auto-refresh",
            action="store_true",
            help="don't refresh a rejected login from the browser profile",
        )
        serve.add_argument(
            "--no-auto-continue",
            action="store_true",
            help="don't auto-continue answers DeepSeek cuts off",
        )
        serve.add_argument(
            "--history-window",
            type=int,
            default=0,
            help="turns replayed for multi-turn chats (default: auto, 20)",
        )
        serve.add_argument(
            "--keep-sessions",
            action="store_true",
            help="keep the temporary chats in your DeepSeek history",
        )
        serve.add_argument(
            "--cors",
            action="store_true",
            help="allow browser apps on other origins (Access-Control-Allow-Origin: *)",
        )
        serve.add_argument(
            "--max-concurrency",
            type=int,
            default=4,
            help="parallel upstream requests (default 4)",
        )

        login = sub.add_parser(
            "login",
            parents=[common],
            help="reuse your browser's DeepSeek login, or sign in in a window",
        )
        login.add_argument(
            "--browser",
            help="open this browser to sign in: chrome, edge, brave, chromium or a path",
        )
        login.add_argument(
            "--timeout",
            type=float,
            default=300.0,
            help="seconds to wait for the sign-in (default 300)",
        )
        login.add_argument(
            "--manual", action="store_true", help="paste a token instead of using a browser"
        )
        login.add_argument("--token", help="save this token (or 'Copy as cURL' text) directly")
        login.add_argument(
            "--no-import",
            action="store_true",
            help="don't reuse a DeepSeek login found in your browsers",
        )

        logout = sub.add_parser("logout", parents=[common], help="delete the saved token")
        logout.add_argument("--all", action="store_true", help="also delete the browser profile")

        sub.add_parser("status", parents=[common], help="show the login state and check the token")

        gui = sub.add_parser(
            "gui",
            parents=[common],
            help="open the desktop window: sign in, run the server, try it",
        )
        gui.add_argument("--minimized", action="store_true", help="start minimized")
        gui.add_argument(
            "--start-server", action="store_true", help="start the API server right away"
        )

        chat = sub.add_parser("chat", parents=[common], help="send one prompt from the terminal")
        chat.add_argument("prompt", nargs="+", help="the message to send")
        chat.add_argument(
            "--model", default="deepseek-v4-flash", help="model name (default deepseek-v4-flash)"
        )
        chat.add_argument("--think", action="store_true", help="enable DeepThink reasoning")
        chat.add_argument("--search", action="store_true", help="enable web search")
        return parser


build_parser = CliParserBuilder.build
