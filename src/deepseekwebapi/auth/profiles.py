"""Browser profile discovery and locale resolution."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from ..core.constants import DEFAULT_USER_AGENT


class LocaleResolver:
    """Resolves DeepSeek client locales and HTTP Accept-Language headers."""

    _PREF_RE = re.compile(r"[a-z]{2,3}(?:[_-][A-Za-z]{2,4})?")
    _PRIMARY_RE = re.compile(r"[a-z]{2,3}")
    _DEFAULTS: ClassVar[dict[str, str]] = {"en": "en_US", "zh": "zh_CN"}

    @classmethod
    def client_locale(cls, preference: str | None, languages: Sequence[object]) -> str | None:
        """Resolve x-client-locale from an explicit preference or browser language list."""
        if preference and cls._PREF_RE.fullmatch(preference):
            return preference
        first = next((lang for lang in languages if isinstance(lang, str) and lang.strip()), "")
        primary = first.strip().split("-")[0].lower()
        if not cls._PRIMARY_RE.fullmatch(primary):
            return None
        return cls._DEFAULTS.get(primary, primary)

    @staticmethod
    def accept_language_header(languages: Sequence[object]) -> str:
        """Format an Accept-Language header from an ordered list of browser languages."""
        langs = [lang.strip() for lang in languages if isinstance(lang, str) and lang.strip()][:8]
        parts = [
            lang if i == 0 else f"{lang};q={max(0.1, 1 - i / 10):.1f}"
            for i, lang in enumerate(langs)
        ]
        return ",".join(parts) or "en-US,en;q=0.9"


class BrowserProfileDiscovery:
    """Discovers installed Chromium-based browser profiles and their metadata."""

    @classmethod
    def profile_languages(cls, profile: Path) -> dict[str, str]:
        """Extract Accept-Language and locale headers from a profile Preferences file."""
        try:
            prefs = json.loads((profile / "Preferences").read_text(encoding="utf-8"))
            languages = str(prefs["intl"]["accept_languages"]).split(",")
        except OSError, ValueError, KeyError, TypeError:
            return {}
        out = {"accept_language": LocaleResolver.accept_language_header(languages)}
        locale = LocaleResolver.client_locale(None, languages)
        if locale:
            out["locale"] = locale
        return out

    @staticmethod
    def user_agent_for(browser: str, user_data_dir: Path) -> str:
        """Build a User-Agent matching the installed browser major version."""
        try:
            last_version = (user_data_dir / "Last Version").read_text(encoding="utf-8").strip()
            major = last_version.split(".")[0]
        except OSError:
            major = ""
        known_prefixes = ("Google Chrome", "Microsoft Edge", "Brave", "Chromium")
        if not major.isdigit() or not browser.startswith(known_prefixes):
            return DEFAULT_USER_AGENT
        if os.name == "nt":
            platform = "Windows NT 10.0; Win64; x64"
        elif sys.platform == "darwin":
            platform = "Macintosh; Intel Mac OS X 10_15_7"
        else:
            platform = "X11; Linux x86_64"
        agent = (
            f"Mozilla/5.0 ({platform}) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36"
        )
        return agent + (f" Edg/{major}.0.0.0" if browser.startswith("Microsoft Edge") else "")

    @staticmethod
    def user_data_dirs() -> list[tuple[str, Path]]:
        """Return (browser_name, user_data_dir) pairs for installed Chromium browsers."""
        home = Path.home()
        if os.name == "nt":
            local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
            roaming = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
            candidates = [
                ("Google Chrome", local / "Google" / "Chrome" / "User Data"),
                ("Google Chrome Beta", local / "Google" / "Chrome Beta" / "User Data"),
                ("Google Chrome Canary", local / "Google" / "Chrome SxS" / "User Data"),
                ("Microsoft Edge", local / "Microsoft" / "Edge" / "User Data"),
                ("Microsoft Edge Beta", local / "Microsoft" / "Edge Beta" / "User Data"),
                ("Brave", local / "BraveSoftware" / "Brave-Browser" / "User Data"),
                ("Chromium", local / "Chromium" / "User Data"),
                ("Vivaldi", local / "Vivaldi" / "User Data"),
                ("Opera", roaming / "Opera Software" / "Opera Stable"),
                ("Opera GX", roaming / "Opera Software" / "Opera GX Stable"),
            ]
        elif sys.platform == "darwin":
            base = home / "Library" / "Application Support"
            candidates = [
                ("Google Chrome", base / "Google" / "Chrome"),
                ("Microsoft Edge", base / "Microsoft Edge"),
                ("Brave", base / "BraveSoftware" / "Brave-Browser"),
                ("Chromium", base / "Chromium"),
                ("Vivaldi", base / "Vivaldi"),
                ("Opera", base / "com.operasoftware.Opera"),
            ]
        else:
            config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
            candidates = [
                ("Google Chrome", config / "google-chrome"),
                ("Microsoft Edge", config / "microsoft-edge"),
                ("Brave", config / "BraveSoftware" / "Brave-Browser"),
                ("Chromium", config / "chromium"),
                ("Vivaldi", config / "vivaldi"),
                ("Opera", config / "opera"),
            ]
        return [(name, path) for name, path in candidates if path.is_dir()]

    @staticmethod
    def _has_storage(folder: Path) -> bool:
        return (folder / "LocalStorage").is_file() or (folder / "Local Storage").is_dir()

    @classmethod
    def profiles(cls, user_data_dir: Path) -> list[Path]:
        """Return profile directories containing localStorage inside user_data_dir."""
        result = [user_data_dir] if cls._has_storage(user_data_dir) else []
        try:
            children = sorted(user_data_dir.iterdir())
        except OSError:
            return result
        for child in children:
            if (
                child.is_dir()
                and (child.name == "Default" or child.name.startswith("Profile "))
                and cls._has_storage(child)
            ):
                result.append(child)
        return result


client_locale = LocaleResolver.client_locale
accept_language_header = LocaleResolver.accept_language_header
browser_user_data_dirs = BrowserProfileDiscovery.user_data_dirs
browser_profiles = BrowserProfileDiscovery.profiles
