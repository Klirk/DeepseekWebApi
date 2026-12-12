"""Interactive Chromium window launcher and DeepSeek login capture."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..core.constants import DEEPSEEK_BASE
from ..core.credentials import CredentialData, TokenExtractor
from ..core.errors import LoginError
from ..core.logging import logger
from .profiles import BrowserProfileDiscovery
from .storage import ChromiumStorageReader
from .token import TokenAuthenticator

LOGIN_PATH = "/sign_in"


class BrowserLocator:
    """Locates installed Chromium-based browser executables."""

    @staticmethod
    def _windows_app_path(exe_name: str) -> str | None:
        if sys.platform != "win32":
            return None
        import winreg

        subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    value, _ = winreg.QueryValueEx(key, "")
            except OSError:
                continue
            value = str(value).strip().strip('"')
            if value and os.path.isfile(value):
                return value
        return None

    @staticmethod
    def _add_candidate(found: list[tuple[str, str]], kind: str, path: str | None) -> None:
        if (
            path
            and os.path.isfile(path)
            and all(os.path.normcase(p) != os.path.normcase(path) for _, p in found)
        ):
            found.append((kind, path))

    @classmethod
    def _windows_candidates(cls, found: list[tuple[str, str]]) -> tuple[str, list[str]]:
        program_files = os.environ.get("PROGRAMFILES") or r"C:\Program Files"
        program_files_x86 = os.environ.get("PROGRAMFILES(X86)") or r"C:\Program Files (x86)"
        local = os.environ.get("LOCALAPPDATA") or ""
        bases = [b for b in (local, program_files, program_files_x86) if b]
        cls._add_candidate(found, "chrome", cls._windows_app_path("chrome.exe"))
        for base in bases:
            cls._add_candidate(
                found, "chrome", os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
            )
        cls._add_candidate(found, "edge", cls._windows_app_path("msedge.exe"))
        for base in bases:
            cls._add_candidate(
                found, "edge", os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
            )
        for base in bases:
            cls._add_candidate(
                found,
                "brave",
                os.path.join(base, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            )
        for base in bases:
            cls._add_candidate(
                found, "chromium", os.path.join(base, "Chromium", "Application", "chrome.exe")
            )
        playwright_root = os.path.join(local, "ms-playwright") if local else ""
        return playwright_root, ["chromium-*/*/chrome.exe"]

    @classmethod
    def _darwin_candidates(cls, found: list[tuple[str, str]]) -> tuple[str, list[str]]:
        apps = (
            ("chrome", "Google Chrome.app/Contents/MacOS/Google Chrome"),
            ("edge", "Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            ("brave", "Brave Browser.app/Contents/MacOS/Brave Browser"),
            ("chromium", "Chromium.app/Contents/MacOS/Chromium"),
        )
        for kind, rel in apps:
            for root in ("/Applications", os.path.expanduser("~/Applications")):
                cls._add_candidate(found, kind, os.path.join(root, rel))
        return os.path.expanduser("~/Library/Caches/ms-playwright"), [
            "chromium-*/*/*.app/Contents/MacOS/*"
        ]

    @classmethod
    def _linux_candidates(cls, found: list[tuple[str, str]]) -> tuple[str, list[str]]:
        names = (
            ("chrome", ("google-chrome", "google-chrome-stable")),
            ("edge", ("microsoft-edge", "microsoft-edge-stable")),
            ("brave", ("brave-browser", "brave")),
            ("chromium", ("chromium", "chromium-browser")),
        )
        for kind, executables in names:
            for name in executables:
                cls._add_candidate(found, kind, shutil.which(name))
        return os.path.expanduser("~/.cache/ms-playwright"), ["chromium-*/*/chrome"]

    @classmethod
    def candidates(cls) -> list[tuple[str, str]]:
        """Return installed Chromium-based browsers as (kind, executable) tuples."""
        found: list[tuple[str, str]] = []
        if os.name == "nt":
            playwright_root, playwright_globs = cls._windows_candidates(found)
        elif sys.platform == "darwin":
            playwright_root, playwright_globs = cls._darwin_candidates(found)
        else:
            playwright_root, playwright_globs = cls._linux_candidates(found)
        playwright_root = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or playwright_root
        if playwright_root:
            for pattern in playwright_globs:
                for path in sorted(glob.glob(os.path.join(playwright_root, pattern)), reverse=True):
                    cls._add_candidate(found, "chromium", path)
        return found

    @classmethod
    def pick(cls, choice: str | None) -> tuple[str, str] | None:
        """Select a browser matching choice (name or path), or the preferred installed browser."""
        if choice:
            if os.path.isfile(choice):
                return ("custom", choice)
            wanted = {
                "google-chrome": "chrome",
                "msedge": "edge",
                "microsoft-edge": "edge",
            }.get(choice.lower(), choice.lower())
            for kind, path in cls.candidates():
                if kind == wanted:
                    return kind, path
            return None
        candidates = cls.candidates()
        return candidates[0] if candidates else None

    @staticmethod
    def browser_name(exe: str) -> str:
        """Return a display browser name inferred from an executable path."""
        lowered = os.path.basename(exe).lower()
        if "msedge" in lowered or "microsoft edge" in lowered:
            return "Microsoft Edge"
        if "brave" in lowered:
            return "Brave"
        if "chromium" in lowered or "ms-playwright" in exe.lower():
            return "Chromium"
        return "Google Chrome" if "chrome" in lowered else "Chromium"


class BrowserWindowSession:
    """Manages an interactive browser window session for capturing a DeepSeek login."""

    def __init__(self, exe: str, profile: Path) -> None:
        self.exe = exe
        self.profile = profile
        self.storage = profile / "Default"
        self._checked_tokens: set[str] = set()

    @staticmethod
    def _profile_in_use(profile: Path) -> bool:
        if os.name == "nt":
            lock = profile / "lockfile"
            if not lock.exists():
                return False
            try:
                lock.unlink()
                return False
            except OSError:
                return True
        lock = profile / "SingletonLock"
        try:
            target = os.readlink(str(lock))
        except OSError:
            return False
        pid = target.rsplit("-", 1)[-1]
        if not pid.isdigit():
            return True
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return True

    @staticmethod
    def launch(
        exe: str,
        profile: Path,
        url: str,
        headless: bool = False,
        extra_args: tuple[str, ...] = (),
    ) -> subprocess.Popen[bytes]:
        """Launch a browser process without automation flags."""
        args = [
            exe,
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            *extra_args,
        ]
        if headless:
            args.append("--headless=new")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            args.append("--no-sandbox")
        args.append(url)
        try:
            if os.name == "nt":
                return subprocess.Popen(  # noqa: S603  # Validated browser executable with list args
                    args,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
            return subprocess.Popen(  # noqa: S603  # Validated browser executable with list args
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            raise LoginError(f"Could not start the browser ({exe}): {exc}") from None

    @staticmethod
    def close(proc: subprocess.Popen[Any], timeout: float = 10.0, force: bool = False) -> bool:
        """Gracefully close a launched browser window so profile storage flushes cleanly."""
        if proc.poll() is not None:
            return True
        try:
            if os.name == "nt":
                taskkill = shutil.which("taskkill") or os.path.join(
                    os.environ.get("SYSTEMROOT", r"C:\Windows"),
                    "System32",
                    "taskkill.exe",
                )
                subprocess.run(  # noqa: S603  # Resolved system taskkill executable
                    [taskkill, "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                proc.terminate()
            proc.wait(timeout=timeout)
            return True
        except OSError, subprocess.SubprocessError:
            if force:
                proc.kill()
                return True
            return proc.poll() is not None

    def _try_capture(self) -> CredentialData | None:
        values = ChromiumStorageReader.read_profile(self.storage)
        token = TokenExtractor.extract(values.get(ChromiumStorageReader.TOKEN_KEY))
        if not token or token in self._checked_tokens:
            return None
        verdict = TokenAuthenticator.probe_token(token)
        if verdict is not None:
            self._checked_tokens.add(token)
        if not verdict:
            return None
        device_id = ChromiumStorageReader.plain_value(values.get(ChromiumStorageReader.DEVICE_KEY))
        user_agent = BrowserProfileDiscovery.user_agent_for(
            BrowserLocator.browser_name(self.exe), self.profile
        )
        creds: CredentialData = {
            "token": token,
            "device_id": device_id or str(uuid.uuid4()),
            "user_agent": user_agent,
            "source": {"type": "window", "browser": self.exe, "profile": str(self.storage)},
            "saved_at": int(time.time()),
        }
        lang = BrowserProfileDiscovery.profile_languages(self.storage)
        if "accept_language" in lang:
            creds["accept_language"] = lang["accept_language"]
        if "locale" in lang:
            creds["locale"] = lang["locale"]
        return creds

    def wait_for_login(
        self,
        timeout: float = 300.0,
        *,
        headless: bool = False,
        extra_args: tuple[str, ...] = (),
        cancel: threading.Event | None = None,
    ) -> CredentialData:
        """Open DeepSeek's sign-in page and wait until a valid token lands in profile storage."""
        self.profile.mkdir(parents=True, exist_ok=True)
        already_open = self._profile_in_use(self.profile)
        proc = self.launch(
            self.exe,
            self.profile,
            DEEPSEEK_BASE + LOGIN_PATH,
            headless=headless,
            extra_args=extra_args,
        )
        deadline = time.monotonic() + timeout
        creds: CredentialData | None = None
        try:
            while True:
                if cancel is not None and cancel.wait(2):
                    raise LoginError("Cancelled.")
                if cancel is None:
                    time.sleep(2)
                creds = self._try_capture()
                if creds:
                    return creds
                if proc.poll() is not None and not self._profile_in_use(self.profile):
                    creds = self._try_capture()
                    if creds:
                        return creds
                    raise LoginError("The browser window was closed before the sign-in finished.")
                if time.monotonic() > deadline:
                    raise LoginError("Timed out waiting for the DeepSeek sign-in.")
        finally:
            closed = self.close(proc, force=headless)
            if creds and (already_open or not closed):
                logger.say("Signed in. You can close the browser window now.")

    @classmethod
    def login(
        cls,
        exe: str,
        profile: Path,
        timeout: float = 300.0,
        *,
        headless: bool = False,
        extra_args: tuple[str, ...] = (),
        cancel: threading.Event | None = None,
    ) -> CredentialData:
        """Convenience wrapper that creates a session and waits for login completion."""
        return cls(exe, profile).wait_for_login(
            timeout=timeout, headless=headless, extra_args=extra_args, cancel=cancel
        )


browser_candidates = BrowserLocator.candidates
pick_browser = BrowserLocator.pick
browser_name = BrowserLocator.browser_name
launch_browser = BrowserWindowSession.launch
close_browser = BrowserWindowSession.close
window_login = BrowserWindowSession.login
