"""Async HTTP client for chat.deepseek.com."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import string
import time
import urllib.parse
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypedDict

import httpx

from ..core.constants import (
    ACCESS_TOKEN_TTL,
    COMPLETION_PATH,
    DEEPSEEK_BASE,
    DEFAULT_CLIENT_VERSION,
    DEFAULT_USER_AGENT,
    FETCH_FILES_PATH,
    UPLOAD_PATH,
)
from ..core.credentials import CredentialData, CredentialSource, TokenExtractor
from ..core.errors import AuthError, ImageError, PowError, RateLimitError, UpstreamError
from ..core.logging import logger
from ..crypto import POW_ALGORITHM, DeepSeekPowSolver
from .http import AsyncHttpTransport, BrowserHeaders, DeepSeekEnvelope, http_transport

UPLOAD_CACHE_TTL = 30 * 60


class AccountInfo(TypedDict, total=False):
    """Cached upstream DeepSeek account metadata."""

    email: str
    id: str


@dataclass(slots=True, frozen=True)
class _AccessCache:
    user_token: str
    access_token: str
    expires_at: float


@dataclass(slots=True, frozen=True)
class _ModelTypesCache:
    expires_at: float
    types: frozenset[str]


@dataclass(slots=True, frozen=True)
class _UploadCache:
    file_id: str
    expires_at: float


class DeepSeekClient:
    """Async-first client for chat.deepseek.com web API endpoints."""

    _FILE_FAILED = frozenset(
        {"FAILED", "CONTENT_FILTER", "CONTENT_TOO_LONG", "CANCELLED", "CONTENT_EMPTY"}
    )
    _FILE_FAIL_RE = re.compile(r"FAIL|ERROR|REJECT|INVALID|UNSUPPORT")

    def __init__(
        self,
        store: CredentialSource,
        keep_sessions: bool = False,
        transport: AsyncHttpTransport | None = None,
        pow_solver: DeepSeekPowSolver | None = None,
        proxy: str | None = None,
    ) -> None:
        self.store = store
        self.keep_sessions = keep_sessions
        if transport is None:
            resolved_proxy = proxy if proxy is not None else http_transport.proxy
            self._transport = AsyncHttpTransport(proxy=resolved_proxy)
            self._owns_transport = True
        else:
            self._transport = transport
            self._owns_transport = False
        self._pow_solver = pow_solver or DeepSeekPowSolver()
        self.account: AccountInfo = {}
        self._lock = asyncio.Lock()
        self._auth_lock = asyncio.Lock()
        self._access: _AccessCache | None = None
        self._models: _ModelTypesCache | None = None
        self._uploads: dict[str, _UploadCache] = {}
        self._cleanups: set[asyncio.Task[None]] = set()
        self._fallback_device_id = str(uuid.uuid4())

    async def __aenter__(self) -> DeepSeekClient:
        await self.startup()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def startup(self) -> None:
        """Initialize the underlying async HTTP transport."""
        await self._transport.startup()

    async def aclose(self) -> None:
        """Drain background session cleanups and close owned HTTP transport."""
        try:
            await self.wait_for_cleanup()
        finally:
            if self._owns_transport:
                await self._transport.aclose()
            self._lock = asyncio.Lock()
            self._auth_lock = asyncio.Lock()

    async def _get_creds(self) -> CredentialData:
        return await asyncio.to_thread(self.store.get)

    @staticmethod
    def _headers_from_creds(
        creds: CredentialData,
        *,
        bearer: str | None = None,
        content_type: str | None = "application/json",
        accept_encoding: str = "gzip, deflate",
    ) -> dict[str, str]:
        user_agent = creds.get("user_agent") or DEFAULT_USER_AGENT
        headers = {
            "Accept": "*/*",
            "Accept-Encoding": accept_encoding,
            "Accept-Language": creds.get("accept_language") or "en-US,en;q=0.9",
            "Origin": DEEPSEEK_BASE,
            "Referer": DEEPSEEK_BASE + "/",
            "User-Agent": user_agent,
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "x-client-bundle-id": "com.deepseek.chat",
            "x-client-locale": creds.get("locale") or "en_US",
            "x-client-platform": "web",
            "x-client-timezone-offset": str(BrowserHeaders.utc_offset_seconds()),
            "x-client-version": creds.get("client_version") or DEFAULT_CLIENT_VERSION,
        }
        headers.update(BrowserHeaders.client_hints(creds, user_agent))
        device_id = creds.get("device_id")
        if isinstance(device_id, str) and device_id:
            headers["x-device-id"] = device_id
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def headers(
        self,
        bearer: str | None = None,
        content_type: str | None = "application/json",
        accept_encoding: str = "gzip, deflate",
    ) -> dict[str, str]:
        """Build browser-matching request headers for DeepSeek web endpoints."""
        return self._headers_from_creds(
            self.store.get(),
            bearer=bearer,
            content_type=content_type,
            accept_encoding=accept_encoding,
        )

    async def _headers_async(
        self,
        bearer: str | None = None,
        content_type: str | None = "application/json",
        accept_encoding: str = "gzip, deflate",
    ) -> dict[str, str]:
        creds = await self._get_creds()
        return self._headers_from_creds(
            creds,
            bearer=bearer,
            content_type=content_type,
            accept_encoding=accept_encoding,
        )

    async def api(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        bearer: str | None = None,
        query: dict[str, Any] | None = None,
        timeout_seconds: float = 30.0,
    ) -> Any:
        """Perform an async JSON API call against chat.deepseek.com and unwrap biz_data."""
        url = DEEPSEEK_BASE + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = None
        if body is not None:
            data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = await self._headers_async(
            bearer=bearer,
            content_type="application/json" if data is not None else None,
        )
        async with self._transport.stream(
            method, url, headers, data, timeout_seconds=timeout_seconds
        ) as resp:
            status = resp.status_code
            resp_headers = resp.headers
            raw = await self._transport.read_body(resp)
        DeepSeekEnvelope.check_waf(status, resp_headers, path)
        payload = self._decode_json_payload(raw, path, status)
        return DeepSeekEnvelope.unwrap(path, status, payload)

    @staticmethod
    def _decode_json_payload(raw: bytes, path: str, status: int) -> Any:
        try:
            return json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError, ValueError:
            if status == 429:
                raise RateLimitError("DeepSeek rate limited the request. Wait and retry.") from None
            if status in (401, 403):
                raise AuthError(
                    "DeepSeek rejected the login token. Run the 'login' command again."
                ) from None
            raise UpstreamError(
                f"DeepSeek returned an unexpected response for {path} (HTTP {status})",
                502 if status < 500 else status,
            ) from None

    def user_token(self) -> str:
        """Return the stored user token or raise AuthError."""
        token = TokenExtractor.extract(self.store.get().get("token"))
        if not token:
            raise AuthError("Not logged in. Run: deepseekwebapi login")
        return token

    async def _user_token_async(self) -> str:
        creds = await self._get_creds()
        token = TokenExtractor.extract(creds.get("token"))
        if not token:
            raise AuthError("Not logged in. Run: deepseekwebapi login")
        return token

    async def access_token(self, force: bool = False) -> str:
        """Exchange the user token for a cached short-lived bearer access token."""
        user_token = await self._user_token_async()
        now = time.time()
        async with self._lock:
            cached = self._access
            if not force and cached and cached.user_token == user_token and cached.expires_at > now:
                return cached.access_token
        async with self._auth_lock:
            user_token = await self._user_token_async()
            now = time.time()
            async with self._lock:
                cached = self._access
                if (
                    not force
                    and cached
                    and cached.user_token == user_token
                    and cached.expires_at > now
                ):
                    return cached.access_token
            logger.debug("Fetching the access token from /users/current")
            biz = await self.api(
                "GET", "/api/v0/users/current", bearer=user_token, timeout_seconds=20.0
            )
            token = biz.get("token") if isinstance(biz, dict) else None
            if not isinstance(token, str) or not token:
                raise AuthError(
                    "DeepSeek did not return an access token. Run the 'login' command again."
                )
            async with self._lock:
                self._access = _AccessCache(
                    user_token=user_token,
                    access_token=token,
                    expires_at=now + ACCESS_TOKEN_TTL,
                )
                self.account = {
                    "email": str(biz.get("email") or biz.get("mobile_number") or ""),
                    "id": str(biz.get("id") or ""),
                }
            return token

    def invalidate(self) -> None:
        """Clear cached access tokens and model settings."""
        self._access = None
        self._models = None

    async def enabled_model_types(self, access: str) -> frozenset[str]:
        """Fetch and cache the enabled model types for the current account."""
        now = time.time()
        async with self._lock:
            if self._models and self._models.expires_at > now:
                return self._models.types
        types: set[str] = set()
        ttl = 1800
        try:
            creds = await self._get_creds()
            device_id = creds.get("device_id") or self._fallback_device_id
            biz = await self.api(
                "GET",
                "/api/v0/client/settings",
                bearer=access,
                query={"did": device_id, "scope": "model"},
                timeout_seconds=15.0,
            )
            for item in DeepSeekEnvelope.walk_dicts(biz):
                model_type = item.get("model_type")
                if isinstance(model_type, str) and model_type and item.get("enabled") is True:
                    types.add(model_type)
        except AuthError:
            raise
        except UpstreamError as exc:
            logger.debug(f"Model settings unavailable: {exc}")
            ttl = 120
        result = frozenset(types or {"default"})
        async with self._lock:
            self._models = _ModelTypesCache(expires_at=now + ttl, types=result)
        return result

    async def pow_header(self, access: str, target_path: str) -> str:
        """Request and solve a DeepSeek proof-of-work challenge off the event loop."""
        biz = await self.api(
            "POST",
            "/api/v0/chat/create_pow_challenge",
            {"target_path": target_path},
            bearer=access,
            timeout_seconds=20.0,
        )
        challenge = biz.get("challenge") if isinstance(biz, dict) else None
        if not isinstance(challenge, dict):
            raise PowError("DeepSeek did not return a proof-of-work challenge")
        if challenge.get("algorithm") != POW_ALGORITHM:
            raise PowError(f"Unsupported DeepSeek PoW algorithm: {challenge.get('algorithm')!r}")
        if not all(
            isinstance(challenge.get(key), str) for key in ("challenge", "salt", "signature")
        ):
            raise PowError("Invalid DeepSeek proof-of-work challenge")
        started = time.perf_counter()
        answer = await asyncio.to_thread(
            self._pow_solver.solve,
            challenge.get("challenge"),
            challenge.get("salt"),
            challenge.get("expire_at"),
            challenge.get("difficulty"),
        )
        if answer < 0:
            raise PowError("DeepSeek proof-of-work solver found no answer")
        logger.debug(
            f"PoW solved: difficulty={challenge.get('difficulty')} answer={answer} "
            f"in {time.perf_counter() - started:.2f}s"
        )
        return self._pow_solver.build_response_header(challenge, answer, target_path)

    async def create_session(self, access: str) -> str:
        """Create a new upstream chat session and return its ID."""
        biz = await self.api(
            "POST", "/api/v0/chat_session/create", {}, bearer=access, timeout_seconds=20.0
        )
        session = biz.get("chat_session") if isinstance(biz, dict) else None
        sid = session.get("id") if isinstance(session, dict) else None
        if not sid and isinstance(biz, dict):
            sid = biz.get("id")
        if not isinstance(sid, str) or not sid:
            raise UpstreamError("DeepSeek did not return a chat session id")
        return sid

    async def delete_session(self, access: str, sid: str) -> None:
        """Delete a temporary upstream chat session."""
        try:
            await self.api(
                "POST",
                "/api/v0/chat_session/delete",
                {"chat_session_id": sid},
                bearer=access,
                timeout_seconds=15.0,
            )
        except Exception as exc:
            logger.debug(f"Could not delete chat session {sid}: {exc}")

    def _on_cleanup_done(self, task: asyncio.Task[None]) -> None:
        self._cleanups.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.debug(f"Background session cleanup failed: {exc!r}")

    def delete_session_async(self, access: str, sid: str | None) -> None:
        """Schedule tracked async deletion of a chat session unless keep_sessions is enabled."""
        if self.keep_sessions or not sid:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.delete_session(access, sid), name="ds-cleanup")
        self._cleanups.add(task)
        task.add_done_callback(self._on_cleanup_done)

    async def wait_for_cleanup(self, wait_seconds: float = 5.0) -> None:
        """Wait up to wait_seconds for background session deletion tasks."""
        tasks = [t for t in self._cleanups if not t.done()]
        if not tasks:
            self._cleanups.clear()
            return
        try:
            async with asyncio.timeout(wait_seconds):
                await asyncio.gather(*tasks, return_exceptions=True)
        except TimeoutError:
            pending = [t for t in tasks if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            raise

    @asynccontextmanager
    async def open_stream(
        self,
        access: str,
        path: str,
        payload: dict[str, Any],
        timeout_seconds: float = 180.0,
    ) -> AsyncGenerator[httpx.Response]:
        """Open an SSE completion or continue stream against chat.deepseek.com."""
        headers = await self._headers_async(bearer=access, accept_encoding="identity")
        headers["Referer"] = f"{DEEPSEEK_BASE}/a/chat/s/{payload.get('chat_session_id')}"
        headers["priority"] = "u=1, i"
        headers["x-ds-pow-response"] = await self.pow_header(access, COMPLETION_PATH)
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        async with self._transport.stream(
            "POST", DEEPSEEK_BASE + path, headers, body, timeout_seconds=timeout_seconds
        ) as resp:
            status = resp.status_code
            ctype = (resp.headers.get("content-type") or "").lower()
            if status == 200 and "text/event-stream" in ctype:
                yield resp
                return
            resp_headers = resp.headers
            raw = await self._transport.read_body(resp)
        DeepSeekEnvelope.check_waf(status, resp_headers, path)
        try:
            data = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError, ValueError:
            if status == 429:
                raise RateLimitError("DeepSeek rate limited the request. Wait and retry.") from None
            raise UpstreamError(
                f"DeepSeek returned an unexpected response (HTTP {status})", 502
            ) from None
        DeepSeekEnvelope.unwrap(path, status, data)
        raise UpstreamError("DeepSeek answered without a stream; try again", 502)

    async def upload_images(
        self,
        access: str,
        images: list[tuple[bytes, str]],
        model_type: str,
        thinking: bool,
    ) -> list[str]:
        """Upload images and wait for processing, caching resulting file IDs."""
        ids: list[str] = []
        deadline = time.monotonic() + 120.0
        for index, (data, fmt) in enumerate(images, 1):
            key = hashlib.sha256(access.encode("utf-8") + b"\0" + data).hexdigest()
            now = time.time()
            async with self._lock:
                cached = self._uploads.get(key)
                if cached and cached.expires_at > now:
                    ids.append(cached.file_id)
                    continue
                self._uploads.pop(key, None)
            file_id = await self._upload_image(
                access, data, fmt, index, model_type, thinking, deadline
            )
            async with self._lock:
                if len(self._uploads) >= 256:
                    self._uploads.pop(next(iter(self._uploads)))
                self._uploads[key] = _UploadCache(
                    file_id=file_id, expires_at=now + UPLOAD_CACHE_TTL
                )
            ids.append(file_id)
        return ids

    async def _upload_image(
        self,
        access: str,
        data: bytes,
        fmt: str,
        index: int,
        model_type: str,
        thinking: bool,
        deadline: float,
    ) -> str:
        ext = "jpg" if fmt == "jpeg" else fmt
        boundary = "----WebKitFormBoundary" + "".join(
            secrets.choice(string.ascii_letters + string.digits) for _ in range(16)
        )
        body = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="image-{index}.{ext}"\r\n'
                f"Content-Type: image/{fmt}\r\n\r\n"
            ).encode("ascii")
            + data
            + f"\r\n--{boundary}--\r\n".encode("ascii")
        )
        headers = await self._headers_async(
            bearer=access, content_type=f"multipart/form-data; boundary={boundary}"
        )
        headers["x-ds-pow-response"] = await self.pow_header(access, UPLOAD_PATH)
        headers["x-file-size"] = str(len(data))
        headers["x-model-type"] = model_type
        headers["x-thinking-enabled"] = "1" if thinking else "0"
        async with self._transport.stream(
            "POST", DEEPSEEK_BASE + UPLOAD_PATH, headers, body, timeout_seconds=120.0
        ) as resp:
            status = resp.status_code
            resp_headers = resp.headers
            raw = await self._transport.read_body(resp)
        DeepSeekEnvelope.check_waf(status, resp_headers, UPLOAD_PATH)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError, ValueError:
            raise ImageError(f"DeepSeek image upload failed (HTTP {status})", 502) from None
        try:
            info = DeepSeekEnvelope.unwrap(UPLOAD_PATH, status, payload)
        except AuthError, RateLimitError:
            raise
        except UpstreamError as exc:
            raise ImageError(f"DeepSeek rejected the image: {exc}", 502) from None
        file_id = info.get("id") if isinstance(info, dict) else None
        file_status = info.get("status") if isinstance(info, dict) else None
        if not isinstance(file_id, str) or not file_id:
            raise ImageError("DeepSeek image response has no file id", 502)
        return await self._poll_file_ready(access, file_id, file_status, deadline)

    async def _poll_file_ready(
        self, access: str, file_id: str, file_status: Any, deadline: float
    ) -> str:
        while file_status != "SUCCESS":
            if isinstance(file_status, str) and (
                file_status in self._FILE_FAILED or self._FILE_FAIL_RE.search(file_status)
            ):
                raise ImageError(f"DeepSeek could not process the image ({file_status})", 502)
            if time.monotonic() > deadline:
                raise ImageError("DeepSeek image processing timed out", 504)
            await asyncio.sleep(1.0)
            polled = await self.api(
                "GET",
                FETCH_FILES_PATH,
                bearer=access,
                query={"file_ids": file_id},
                timeout_seconds=20.0,
            )
            files = polled.get("files") if isinstance(polled, dict) else None
            found = next(
                (f for f in files or [] if isinstance(f, dict) and f.get("id") == file_id),
                None,
            )
            if found is None:
                raise ImageError("DeepSeek's file status response omitted the image", 502)
            file_status = found.get("status")
        return file_id
