"""Application launcher for the Tkinter desktop window."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys

from ..core.logging import logger
from .app import DesktopApp


class GuiApplication:
    """Initializes Tkinter, DPI scaling, and the DesktopApp main loop."""

    @staticmethod
    def _show_fatal(message: str) -> None:
        logger.say(message)
        if os.name == "nt" and sys.stdout is None:
            try:
                import ctypes

                windll = getattr(ctypes, "windll", None)
                if windll is not None:
                    windll.user32.MessageBoxW(None, message, "DeepSeek Web API", 0x10)
            except AttributeError, OSError, ImportError:
                pass

    @staticmethod
    def _configure_windows() -> None:
        if os.name != "nt":
            return
        try:
            import ctypes

            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return
            windll.shcore.SetProcessDpiAwareness(1)
            windll.shell32.SetCurrentProcessExplicitAppUserModelID("DeepSeekWebAPI.Window")
        except AttributeError, OSError, ImportError:
            pass

    @classmethod
    def run(cls, minimized: bool = False, start_server: bool = False) -> int:
        """Launch the desktop GUI and block until it closes."""
        try:
            import tkinter as tk
        except ImportError:
            cls._show_fatal(
                "The window needs Tkinter. On Windows it comes with the python.org installer "
                '(keep the "tcl/tk and IDLE" option ticked); on Linux install python3-tk. '
                "The command line works without it: py deepseekwebapi serve"
            )
            return 1
        cls._configure_windows()
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            cls._show_fatal(f"Could not open a window: {exc}")
            return 1
        DesktopApp(root, start_server=start_server)
        if minimized:
            root.iconify()
        with contextlib.suppress(KeyboardInterrupt):
            root.mainloop()
        return 0

    @classmethod
    def run_from_args(cls, args: argparse.Namespace) -> int:
        """Launch the desktop GUI using parsed CLI arguments."""
        return cls.run(minimized=args.minimized, start_server=args.start_server)


run_gui = GuiApplication.run
cmd_gui = GuiApplication.run_from_args
