"""DeepSeek login discovery and async token validation."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path

from ..core.credentials import AppPaths, CredentialData, CredentialStore, TokenExtractor
from ..core.errors import AuthError, UpstreamError
from ..core.logging import logger
from ..upstream.client import DeepSeekClient
from .profiles import BrowserProfileDiscovery
from .storage import ChromiumStorageReader


class MemoryCredentialSource:
    """In-memory CredentialSource used when probing a token before persistence."""

    env_token: str | None = None

    def __init__(self, creds: CredentialData) -> None:
        self._creds = creds

    def get(self) -> CredentialData:
        """Return a shallow copy of the held credential dictionary."""
        return self._creds.copy()


class TokenAuthenticator:
    """Discovers, validates, and refreshes DeepSeek tokens from browser profiles."""

    @staticmethod
    async def probe_token_async(token: str, creds: CredentialData | None = None) -> bool | None:
        """Return True if accepted, False if rejected, or None on transient upstream error."""
        merged: CredentialData = creds.copy() if creds else {}
        merged["token"] = token
        source = MemoryCredentialSource(merged)
        async with DeepSeekClient(source) as client:
            try:
                await client.access_token(force=True)
                return True
            except AuthError:
                return False
            except UpstreamError as exc:
                logger.debug(f"Could not check a token: {exc}")
                return None

    @classmethod
    def probe_token(cls, token: str, creds: CredentialData | None = None) -> bool | None:
        """Synchronous wrapper for probing a token from a non-async thread."""
        return asyncio.run(cls.probe_token_async(token, creds))

    @staticmethod
    def find_browser_logins() -> list[CredentialData]:
        """Collect candidate DeepSeek logins from installed browsers' localStorage."""
        found: list[CredentialData] = []
        seen: set[str] = set()
        for browser, user_data_dir in BrowserProfileDiscovery.user_data_dirs():
            for profile in BrowserProfileDiscovery.profiles(user_data_dir):
                try:
                    values = ChromiumStorageReader.read_profile(profile)
                except (OSError, ValueError, LookupError, IndexError) as exc:
                    logger.debug(f"Could not read {profile}: {exc!r}")
                    continue
                token = TokenExtractor.extract(values.get(ChromiumStorageReader.TOKEN_KEY))
                if not token or token in seen:
                    continue
                seen.add(token)
                device_val = ChromiumStorageReader.plain_value(
                    values.get(ChromiumStorageReader.DEVICE_KEY)
                )
                creds: CredentialData = {
                    "token": token,
                    "device_id": device_val or str(uuid.uuid4()),
                    "user_agent": BrowserProfileDiscovery.user_agent_for(browser, user_data_dir),
                    "source": {"type": "browser", "browser": browser, "profile": str(profile)},
                    "saved_at": int(time.time()),
                }
                lang = BrowserProfileDiscovery.profile_languages(profile)
                if "accept_language" in lang:
                    creds["accept_language"] = lang["accept_language"]
                if "locale" in lang:
                    creds["locale"] = lang["locale"]
                found.append(creds)
        return found

    @classmethod
    async def import_browser_login_async(cls) -> CredentialData | None:
        """Find and return the first working browser DeepSeek login asynchronously."""
        candidates = await asyncio.to_thread(cls.find_browser_logins)
        for creds in candidates:
            source = creds.get("source") or {}
            browser_name = source.get("browser", "browser")
            profile_name = Path(source.get("profile", "")).name
            label = f'{browser_name} (profile "{profile_name}")'
            token = creds.get("token", "")
            verdict = await cls.probe_token_async(token, creds)
            if verdict:
                logger.say(f"Found a working DeepSeek login in {label}.")
                return creds
            if verdict is False:
                logger.say(f"Skipping the expired DeepSeek login in {label}.")
            else:
                logger.say(
                    f"Could not check the DeepSeek login in {label} (network problem); skipping it."
                )
        return None

    @classmethod
    def import_browser_login(cls) -> CredentialData | None:
        """Synchronous wrapper for importing a browser DeepSeek login."""
        return asyncio.run(cls.import_browser_login_async())

    @staticmethod
    def describe_source(creds: CredentialData) -> str:
        """Format a human-readable description of where credentials came from."""
        source = creds.get("source") or {}
        if source.get("type") == "browser":
            return f'{source.get("browser")} (profile "{Path(str(source.get("profile"))).name}")'
        if source.get("type") == "window":
            return "the sign-in window"
        return "a pasted token" if TokenExtractor.extract(creds.get("token")) else "-"

    @classmethod
    async def refresh_from_browser_profile_async(cls, store: CredentialStore) -> bool:
        """Check the originating browser profile for a newer working token."""
        if store.env_token:
            return False
        creds = await asyncio.to_thread(store.get)
        source = creds.get("source") or {}
        profile_name = source.get("profile")
        profile = (
            Path(profile_name)
            if isinstance(profile_name, str) and profile_name
            else AppPaths.browser_profile_dir() / "Default"
        )
        try:
            values = await asyncio.to_thread(ChromiumStorageReader.read_profile, profile)
        except (OSError, ValueError, LookupError, IndexError) as exc:
            logger.debug(f"Could not read {profile}: {exc!r}")
            return False
        token = TokenExtractor.extract(values.get(ChromiumStorageReader.TOKEN_KEY))
        if not token or token == TokenExtractor.extract(creds.get("token")):
            return False
        if not await cls.probe_token_async(token, creds):
            return False
        await asyncio.to_thread(store.update, token=token, saved_at=int(time.time()))
        logger.log("Picked up a newer DeepSeek login from the browser profile.")
        return True

    @classmethod
    def refresh_from_browser_profile(cls, store: CredentialStore) -> bool:
        """Synchronous wrapper for refreshing credentials from the browser profile."""
        return asyncio.run(cls.refresh_from_browser_profile_async(store))


probe_token = TokenAuthenticator.probe_token
probe_token_async = TokenAuthenticator.probe_token_async
find_browser_logins = TokenAuthenticator.find_browser_logins
import_browser_login = TokenAuthenticator.import_browser_login
import_browser_login_async = TokenAuthenticator.import_browser_login_async
describe_login_source = TokenAuthenticator.describe_source
refresh_from_browser_profile = TokenAuthenticator.refresh_from_browser_profile
refresh_from_browser_profile_async = TokenAuthenticator.refresh_from_browser_profile_async
