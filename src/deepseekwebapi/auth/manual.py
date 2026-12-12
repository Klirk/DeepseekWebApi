"""Manual token parsing and async credential persistence flow."""

from __future__ import annotations

import asyncio
import re
import time
import uuid

from ..core.credentials import CredentialData, CredentialStore, TokenExtractor
from ..core.errors import AuthError, UpstreamError
from ..core.logging import logger
from ..upstream.client import DeepSeekClient
from .token import MemoryCredentialSource


class ManualLoginParser:
    """Parses tokens and browser header hints from pasted tokens or cURL commands."""

    _HEADER_PATTERNS = (
        ("user_agent", re.compile(r"(?im)user-agent:\s*([^\"'\r\n]+)")),
        ("client_version", re.compile(r"(?im)x-client-version:\s*([0-9.]+)")),
        ("locale", re.compile(r"(?im)x-client-locale:\s*([A-Za-z_-]+)")),
    )

    @classmethod
    def parse(cls, text: str) -> tuple[str | None, dict[str, str]]:
        """Extract a DeepSeek token and optional browser hints from pasted text."""
        if '^"' in text:
            text = re.sub(r"\^(.)", r"\1", re.sub(r"\^\r?\n", "\n", text))
        extra: dict[str, str] = {}
        for key, pattern in cls._HEADER_PATTERNS:
            match = pattern.search(text)
            if match:
                extra[key] = match.group(1).strip()
        return TokenExtractor.extract(text), extra


class LoginFlowService:
    """Validates and persists DeepSeek login credentials."""

    @classmethod
    async def save_manual_async(cls, store: CredentialStore, text: str) -> int:
        """Validate and persist a manually pasted token or cURL command asynchronously."""
        parsed, extra = ManualLoginParser.parse(text)
        if not parsed:
            logger.say("That doesn't look like a DeepSeek token.")
            return 1
        previous = await asyncio.to_thread(store.get) if not store.env_token else {}
        creds: CredentialData = {
            "token": parsed,
            "device_id": previous.get("device_id") or str(uuid.uuid4()),
            "saved_at": int(time.time()),
        }
        if "user_agent" in extra:
            creds["user_agent"] = extra["user_agent"]
        if "client_version" in extra:
            creds["client_version"] = extra["client_version"]
        if "locale" in extra:
            creds["locale"] = extra["locale"]
        return await cls.finish_async(store, creds)

    @classmethod
    def save_manual(cls, store: CredentialStore, text: str) -> int:
        """Synchronous wrapper for save_manual_async."""
        return asyncio.run(cls.save_manual_async(store, text))

    @staticmethod
    async def finish_async(store: CredentialStore, creds: CredentialData) -> int:
        """Verify credentials against DeepSeek and keep them, restoring prior state on AuthError."""
        previous = await asyncio.to_thread(store.file_credentials)
        await asyncio.to_thread(store.save, creds)
        async with DeepSeekClient(MemoryCredentialSource(creds)) as client:
            try:
                access = await client.access_token(force=True)
                types = await client.enabled_model_types(access)
            except AuthError as exc:
                if previous:
                    await asyncio.to_thread(store.save, previous)
                else:
                    await asyncio.to_thread(store.delete)
                logger.say(f"DeepSeek rejected that token, so it was not saved: {exc}")
                return 1
            except UpstreamError as exc:
                logger.say(f"The token was saved, but checking it with DeepSeek failed: {exc}")
                return 0
            email = client.account.get("email")
            if email:
                await asyncio.to_thread(store.update, email=email)
            logger.say(f"Logged in{' as ' + email if email else ''}. Saved to {store.path}")
            logger.say(f"Model types enabled for this account: {', '.join(sorted(types))}")
            return 0

    @classmethod
    def finish(cls, store: CredentialStore, creds: CredentialData) -> int:
        """Synchronous wrapper for finish_async."""
        return asyncio.run(cls.finish_async(store, creds))


parse_pasted_login = ManualLoginParser.parse
save_manual_login = LoginFlowService.save_manual
save_manual_login_async = LoginFlowService.save_manual_async
finish_login = LoginFlowService.finish
finish_login_async = LoginFlowService.finish_async
