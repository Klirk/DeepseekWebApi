"""Command-line interface."""

from __future__ import annotations

from .commands import (
    ChatCommand,
    CliCommand,
    CliCommandRegistry,
    GuiCommand,
    LoginCommand,
    LogoutCommand,
    ServeCommand,
    StatusCommand,
)
from .main import CliApplication, main
from .parser import CliParserBuilder, build_parser

__all__ = [
    "ChatCommand",
    "CliApplication",
    "CliCommand",
    "CliCommandRegistry",
    "CliParserBuilder",
    "GuiCommand",
    "LoginCommand",
    "LogoutCommand",
    "ServeCommand",
    "StatusCommand",
    "build_parser",
    "main",
]
