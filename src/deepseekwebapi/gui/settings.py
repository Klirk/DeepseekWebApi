"""Window settings persistence, connection snippets, and startup management."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import socket
from pathlib import Path
from typing import Any

from ..core.constants import DEFAULT_PORT
from ..core.credentials import AppPaths
from ..core.logging import logger

GUI_DEFAULTS: dict[str, Any] = {
    "port": DEFAULT_PORT,
    "api_key": "",
    "lan": False,
    "cors": False,
    "autostart": False,
    "keep_sessions": False,
    "max_concurrency": 4,
    "verbose": False,
    "model": "deepseek-v4-flash",
    "think": False,
    "search": False,
}

GUI_COLORS = {
    "ok": "#1a7f37",
    "bad": "#cf222e",
    "warn": "#9a6700",
    "muted": "#6e7781",
    "accent": "#4d6bfe",
}


class GuiSettingsStore:
    """Reads and writes validated GUI preferences in gui-settings.json."""

    DEFAULTS = GUI_DEFAULTS

    @staticmethod
    def path() -> Path:
        """Return the path to gui-settings.json."""
        return AppPaths.app_dir() / "gui-settings.json"

    @classmethod
    def load(cls) -> dict[str, Any]:
        """Load persisted GUI settings, ignoring invalid types or out-of-range ports."""
        settings = dict(cls.DEFAULTS)
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
        except OSError, ValueError:
            return settings
        if isinstance(data, dict):
            for key, default in cls.DEFAULTS.items():
                if type(data.get(key)) is type(default):
                    settings[key] = data[key]
        if not 1 <= settings["port"] <= 65535:
            settings["port"] = DEFAULT_PORT
        if not 1 <= settings["max_concurrency"] <= 32:
            settings["max_concurrency"] = GUI_DEFAULTS["max_concurrency"]
        return settings

    @classmethod
    def save(cls, settings: dict[str, Any]) -> None:
        """Atomically persist GUI settings with private file permissions."""
        path = cls.path()
        data = {key: settings.get(key, default) for key, default in cls.DEFAULTS.items()}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            os.replace(str(tmp), str(path))
        except OSError as exc:
            logger.log(f"Could not save the window settings: {exc}", "WARN")


class WindowsStartupManager:
    """Manages the per-user Windows Startup folder launcher script."""

    @staticmethod
    def entry_path() -> Path | None:
        """Return the path to the Windows Startup .pyw launcher, or None off Windows."""
        appdata = os.environ.get("APPDATA")
        if os.name != "nt" or not appdata:
            return None
        return (
            Path(appdata)
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / "Startup"
            / "DeepSeek Web API.pyw"
        )

    @classmethod
    def set_enabled(cls, enabled: bool, entry: Path | None = None) -> None:
        """Create or remove the Windows Startup launcher script."""
        target = entry or cls.entry_path()
        if target is None:
            raise OSError("Opening at sign-in is only available on Windows")
        if not enabled:
            with contextlib.suppress(FileNotFoundError):
                target.unlink()
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "from deepseekwebapi.gui import run_gui\n\n"
            "raise SystemExit(run_gui(minimized=True, start_server=True))\n",
            encoding="utf-8",
        )


class ConnectionSnippetBuilder:
    """Generates copy-paste Python and cURL client snippets."""

    @staticmethod
    def build(
        base_url: str,
        api_key: str,
        model: str,
        windows: bool | None = None,
    ) -> dict[str, str]:
        """Return Python SDK and cURL example snippets for the configured endpoint."""
        use_windows = os.name == "nt" if windows is None else windows
        key = api_key or "anything"
        python = (
            "from openai import OpenAI\n\n"
            f'client = OpenAI(base_url="{base_url}", api_key="{key}")\n'
            "reply = client.chat.completions.create(\n"
            f'    model="{model}",\n'
            '    messages=[{"role": "user", "content": "Hello!"}],\n'
            ")\n"
            "print(reply.choices[0].message.content)"
        )
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Hello!"}]})
        if use_windows:
            escaped = body.replace('"', '\\"')
            curl = (
                f'curl.exe {base_url}/chat/completions -H "Content-Type: application/json" '
                f'-H "Authorization: Bearer {key}" -d "{escaped}"'
            )
        else:
            curl = (
                f"curl {base_url}/chat/completions -H 'Content-Type: application/json' "
                f"-H 'Authorization: Bearer {key}' -d '{body}'"
            )
        return {"python": python, "curl": curl}


class NetworkProbe:
    """Discovers the host's local network IPv4 address without sending packets."""

    @staticmethod
    def lan_address() -> str | None:
        """Return the outgoing LAN IPv4 address or None if unavailable."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("192.0.2.1", 9))
                address = probe.getsockname()[0]
        except OSError:
            return None
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return None
        return None if ip.is_loopback or ip.is_unspecified else address


gui_settings_path = GuiSettingsStore.path
load_gui_settings = GuiSettingsStore.load
save_gui_settings = GuiSettingsStore.save
startup_entry_path = WindowsStartupManager.entry_path
set_open_at_login = WindowsStartupManager.set_enabled
connection_snippets = ConnectionSnippetBuilder.build
lan_address = NetworkProbe.lan_address
