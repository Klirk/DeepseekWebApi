"""Credential storage, path resolution, and token helpers."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Protocol, TypedDict

from .constants import APP_HOME_ENV, APP_NAME, LEGACY_APP_HOME_ENV, LEGACY_APP_NAMES
from .logging import logger


class CredentialSourceInfo(TypedDict, total=False):
    """Metadata describing how credentials were obtained."""

    type: str
    browser: str
    profile: str


class UaBrandInfo(TypedDict, total=False):
    """Browser brand/version pair for sec-ch-ua headers."""

    brand: str
    version: str


class CredentialData(TypedDict, total=False):
    """Typed structure of persisted DeepSeek session credentials."""

    token: str
    device_id: str
    user_agent: str
    accept_language: str
    locale: str
    client_version: str
    ua_brands: list[UaBrandInfo]
    ua_platform: str
    email: str
    source: CredentialSourceInfo
    saved_at: int


class CredentialSource(Protocol):
    """Protocol for objects providing a credential dictionary."""

    env_token: str | None

    def get(self) -> CredentialData: ...


class AppPaths:
    """Platform-specific application directory and file path resolver."""

    @staticmethod
    def _existing_default(root: Path) -> Path:
        """Prefer the current data folder, falling back to one left by an older release."""
        directory = root / APP_NAME
        if directory.exists():
            return directory
        for name in LEGACY_APP_NAMES:
            legacy = root / name
            if legacy.exists():
                return legacy
        return directory

    @staticmethod
    def app_dir() -> Path:
        """Return the per-user configuration and data directory."""
        override = os.environ.get(APP_HOME_ENV) or os.environ.get(LEGACY_APP_HOME_ENV)
        if override:
            return Path(override).expanduser()
        if os.name == "nt":
            base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
            return AppPaths._existing_default(Path(base) if base else Path.home())
        if sys.platform == "darwin":
            return AppPaths._existing_default(Path.home() / "Library" / "Application Support")
        config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        return AppPaths._existing_default(config_home)

    @classmethod
    def credentials_path(cls) -> Path:
        """Return the path to credentials.json."""
        return cls.app_dir() / "credentials.json"

    @classmethod
    def browser_profile_dir(cls) -> Path:
        """Return the dedicated browser profile directory used for sign-in."""
        return cls.app_dir() / "browser-profile"


class TokenExtractor:
    """Parser and masker for DeepSeek user tokens."""

    _TOKEN_CHARS_RE = re.compile(r"[A-Za-z0-9+/=._\-]{16,}")
    _BEARER_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9+/=._\-]{16,})")

    @classmethod
    def extract(cls, raw: object) -> str | None:
        """Extract a token from raw text, JSON wrapper, Bearer header, or cURL command."""
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                value = parsed.get("value")
                return value.strip() if isinstance(value, str) and value.strip() else None
        match = cls._BEARER_RE.search(text)
        if match:
            return match.group(1)
        text = text.strip("\"'")
        return text if cls._TOKEN_CHARS_RE.fullmatch(text) else None

    @staticmethod
    def mask(value: str | None) -> str:
        """Mask a secret token for safe display."""
        if not value:
            return "(none)"
        return f"{value[:4]}...{value[-4:]} ({len(value)} chars)" if len(value) > 12 else "***"


class CredentialStore:
    """Thread-safe JSON credential store with automatic change detection."""

    def __init__(self, path: Path, env_token: str | None = None) -> None:
        self.path = path
        self.env_token = env_token
        self._lock = threading.Lock()
        self._cache: CredentialData = {}
        self._stamp: tuple[int, int] | None = None

    @staticmethod
    def _coerce(raw: dict[str, Any]) -> CredentialData:
        creds: CredentialData = {}
        for key in (
            "token",
            "device_id",
            "user_agent",
            "accept_language",
            "locale",
            "client_version",
            "ua_platform",
            "email",
        ):
            val = raw.get(key)
            if isinstance(val, str):
                creds[key] = val
        if isinstance(raw.get("saved_at"), int) and not isinstance(raw.get("saved_at"), bool):
            creds["saved_at"] = raw["saved_at"]
        if isinstance(raw.get("source"), dict):
            src = raw["source"]
            source_info: CredentialSourceInfo = {}
            for key in ("type", "browser", "profile"):
                val = src.get(key)
                if isinstance(val, str):
                    source_info[key] = val
            creds["source"] = source_info
        if isinstance(raw.get("ua_brands"), list):
            brands: list[UaBrandInfo] = []
            for item in raw["ua_brands"]:
                if isinstance(item, dict) and isinstance(item.get("brand"), str):
                    entry: UaBrandInfo = {"brand": item["brand"]}
                    if isinstance(item.get("version"), str):
                        entry["version"] = item["version"]
                    brands.append(entry)
            creds["ua_brands"] = brands
        return creds

    def file_credentials(self) -> CredentialData:
        """Return credentials loaded from disk without environment token override."""
        with self._lock:
            try:
                st = self.path.stat()
                stamp: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
            except OSError:
                stamp = None
            if stamp != self._stamp:
                self._cache = self._read() if stamp else {}
                self._stamp = stamp
            return self._cache.copy()

    def _read(self) -> CredentialData:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return self._coerce(data) if isinstance(data, dict) else {}
        except (OSError, ValueError) as exc:
            logger.log(f"Could not read {self.path}: {exc}", "WARN")
            return {}

    def get(self) -> CredentialData:
        """Return the effective credential dictionary, applying env_token if set."""
        creds = self.file_credentials()
        if self.env_token:
            creds["token"] = self.env_token
        return creds

    def save(self, creds: CredentialData) -> None:
        """Atomically persist credentials to disk with restricted permissions."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            data = json.dumps(creds, indent=2, ensure_ascii=False)
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
            for attempt in range(5):
                try:
                    os.replace(str(tmp), str(self.path))
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.2)
            self._cache = creds.copy()
            try:
                st = self.path.stat()
                self._stamp = (st.st_mtime_ns, st.st_size)
            except OSError:
                self._stamp = None

    def update(self, **fields: Any) -> None:
        """Merge fields into existing file credentials and save."""
        merged: dict[str, Any] = dict(self.file_credentials())
        merged.update(fields)
        self.save(self._coerce(merged))

    def delete(self) -> bool:
        """Delete the stored credential file, returning True if it existed."""
        with self._lock:
            self._cache = {}
            self._stamp = None
            try:
                self.path.unlink()
                return True
            except FileNotFoundError:
                return False


app_dir = AppPaths.app_dir
credentials_path = AppPaths.credentials_path
browser_profile_dir = AppPaths.browser_profile_dir
extract_user_token = TokenExtractor.extract
mask_secret = TokenExtractor.mask
