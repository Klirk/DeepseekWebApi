"""Application state shared across FastAPI server, CLI, and desktop GUI."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypedDict

from ..auth import TokenAuthenticator
from ..core.credentials import CredentialStore
from ..core.errors import AuthError, UpstreamError
from ..core.logging import logger
from ..upstream.client import DeepSeekClient


class LastRequestDict(TypedDict):
    """Serialized metadata for the most recently completed request."""

    model: str
    status: int
    seconds: float
    at: float


class StatsSnapshot(TypedDict):
    """Thread-safe snapshot of runtime request metrics."""

    requests: int
    errors: int
    last: LastRequestDict | None


@dataclass(slots=True)
class _LastRequestRecord:
    model: str
    status: int
    seconds: float
    at: float

    def to_dict(self) -> LastRequestDict:
        return {
            "model": self.model,
            "status": self.status,
            "seconds": self.seconds,
            "at": self.at,
        }


class App:
    """Central runtime state, async concurrency limiter, credential refresh, and metrics."""

    def __init__(
        self,
        store: CredentialStore,
        *,
        keep_sessions: bool = False,
        history_window: int = 0,
        auto_continue: bool = True,
        auto_refresh: bool = True,
        api_key: str | None = None,
        cors: bool = False,
        check_host: bool = True,
        max_concurrency: int = 4,
        proxy: str | None = None,
    ) -> None:
        self.store = store
        self.client = DeepSeekClient(store, keep_sessions=keep_sessions, proxy=proxy)
        self.history_window = max(0, history_window)
        self.auto_continue = auto_continue
        self.auto_refresh = auto_refresh
        self.api_key = api_key or None
        self.cors = cors
        self.check_host = check_host
        self._max_concurrency = max(1, max_concurrency)
        self.slots = asyncio.Semaphore(self._max_concurrency)
        self._refresh_lock = asyncio.Lock()
        self._refresh_ok_at = -1e9
        self._refresh_failed_at = -1e9
        self._fallbacks_noted: set[str] = set()
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._errors = 0
        self._last_request: _LastRequestRecord | None = None

    async def __aenter__(self) -> App:
        await self.startup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def startup(self) -> None:
        """Initialize async runtime resources on the active event loop."""
        await self.client.startup()

    async def aclose(self) -> None:
        """Drain background cleanup tasks and close the upstream HTTP client."""
        await self.client.aclose()
        self.slots = asyncio.Semaphore(self._max_concurrency)
        self._refresh_lock = asyncio.Lock()

    def record_request(self, model: str, status: int, seconds: float) -> None:
        """Record completion statistics for one handled API request."""
        with self._stats_lock:
            self._requests += 1
            if status >= 400:
                self._errors += 1
            self._last_request = _LastRequestRecord(
                model=model,
                status=status,
                seconds=round(seconds, 1),
                at=time.time(),
            )

    def stats_snapshot(self) -> StatsSnapshot:
        """Return a thread-safe shallow snapshot of request metrics."""
        with self._stats_lock:
            last = self._last_request.to_dict() if self._last_request is not None else None
            return {
                "requests": self._requests,
                "errors": self._errors,
                "last": last,
            }

    def note_fallback(self, model_type: str) -> None:
        """Log a one-time warning when an account lacks a requested model tier."""
        if model_type not in self._fallbacks_noted:
            self._fallbacks_noted.add(model_type)
            logger.log(
                f"The '{model_type}' model type is not enabled for this DeepSeek account; "
                "using 'default' (Instant) instead.",
                "WARN",
            )

    async def with_auth_retry[T](self, fn: Callable[[], Awaitable[T]]) -> T:
        """Execute async fn, refreshing browser credentials once if DeepSeek rejects the token."""
        try:
            return await fn()
        except AuthError:
            self.client.invalidate()
            if not self.auto_refresh or not await self.refresh_credentials():
                raise
            logger.log("Retrying with the refreshed login")
            return await fn()

    async def refresh_credentials(self) -> bool:
        """Attempt to pick up a newer login from the originating browser profile."""
        async with self._refresh_lock:
            now = time.monotonic()
            if now - self._refresh_ok_at < 30:
                return True
            if now - self._refresh_failed_at < 30:
                return False
            try:
                ok = await TokenAuthenticator.refresh_from_browser_profile_async(self.store)
            except (OSError, ValueError, UpstreamError) as exc:
                logger.debug(f"Login refresh failed: {exc!r}")
                ok = False
            except Exception as exc:
                logger.debug(f"Unexpected login refresh error: {exc!r}")
                ok = False
            if ok:
                self._refresh_ok_at = time.monotonic()
                self.client.invalidate()
            else:
                self._refresh_failed_at = time.monotonic()
            return ok
