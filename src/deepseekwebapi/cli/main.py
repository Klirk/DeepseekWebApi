"""Process entry point for the deepseekwebapi command."""

from __future__ import annotations

import contextlib
import os
import sys
import traceback

from ..core.logging import logger
from ..upstream.http import http_transport
from .commands import CliCommandRegistry
from .parser import CliParserBuilder


class CliApplication:
    """Orchestrates console setup, argument parsing, and subcommand dispatch."""

    def __init__(self, registry: CliCommandRegistry | None = None) -> None:
        self._registry = registry or CliCommandRegistry()

    @staticmethod
    def _setup_console() -> None:
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is None:
                continue
            with contextlib.suppress(AttributeError, ValueError, OSError):
                reconfigure(encoding="utf-8", errors="replace")

    @staticmethod
    def _owns_console_window() -> bool:
        if os.name != "nt" or "PROMPT" in os.environ:
            return False
        try:
            import ctypes

            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return False
            processes = (ctypes.c_uint * 8)()
            count = windll.kernel32.GetConsoleProcessList(processes, 8)
        except AttributeError, OSError, ImportError:
            return False
        return 0 < count <= 2

    def execute(self, argv: list[str] | None = None) -> int:
        """Run the CLI application and return an integer exit code."""
        self._setup_console()
        args_list = list(sys.argv[1:] if argv is None else argv)
        if not any(arg in self._registry.names for arg in args_list) and not {
            "-h",
            "--help",
            "--version",
        } & set(args_list):
            args_list.insert(0, "serve")
        args = CliParserBuilder.build().parse_args(args_list)
        logger.set_verbose(bool(getattr(args, "verbose", False)))
        http_transport.configure_proxy(getattr(args, "proxy", None))
        try:
            code = self._registry.get(args.command).execute(args)
        except KeyboardInterrupt:
            logger.say("\nCancelled.")
            return 130
        except Exception:
            traceback.print_exc()
            code = 1
        if code not in (0, 130) and self._owns_console_window():
            with contextlib.suppress(EOFError, KeyboardInterrupt):
                input("\nPress Enter to close this window...")
        return code

    @classmethod
    def run(cls, argv: list[str] | None = None) -> int:
        """Entry point helper creating and running a CliApplication."""
        return cls().execute(argv)


main = CliApplication.run
