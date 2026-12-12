"""Async HTTP transport, DeepSeek envelope parsing, and browser header helpers."""

from __future__ import annotations

import datetime as _dt
import re
import urllib.parse
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx

from ..core.constants import AUTH_ERROR_CODES
from ..core.credentials import CredentialData
from ..core.errors import AuthError, RateLimitError, UpstreamError, WafError


class AsyncHttpTransport:
    """Async httpx transport with configurable proxy support and connection pooling."""

    def __init__(self, proxy: str | None = None, *, trust_env: bool = True) -> None:
        self._proxy: str | None = proxy or None
        self._trust_env = trust_env
        self._client: httpx.AsyncClient | None = None

    @property
    def proxy(self) -> str | None:
        """Return the configured proxy URL, if any."""
        return self._proxy

    def configure_proxy(self, url: str | None) -> None:
        """Configure an HTTP/HTTPS proxy URL for subsequent client creation."""
        self._proxy = url or None

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            proxy=self._proxy,
            timeout=httpx.Timeout(60.0, connect=30.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
            follow_redirects=False,
            trust_env=self._trust_env,
            http2=False,
        )

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = self._build_client()
        return self._client

    async def startup(self) -> None:
        """Initialize the underlying httpx.AsyncClient on the active event loop."""
        self._ensure_client()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient and release pooled connections."""
        client = self._client
        self._client = None
        if client is not None and not client.is_closed:
            await client.aclose()

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None = None,
        timeout_seconds: float = 60.0,
    ) -> AsyncGenerator[httpx.Response]:
        """Open a streaming HTTP request and translate transport errors to UpstreamError."""
        host = urllib.parse.urlsplit(url).hostname or url
        client = self._ensure_client()
        req_timeout = httpx.Timeout(timeout_seconds, connect=min(30.0, timeout_seconds))
        try:
            async with client.stream(
                method,
                url,
                headers=headers,
                content=body,
                timeout=req_timeout,
            ) as resp:
                yield resp
        except httpx.TimeoutException as exc:
            raise UpstreamError(f"Timed out waiting for {host}", 504) from exc
        except httpx.RequestError as exc:
            raise UpstreamError(f"Could not reach {host}: {exc}", 502) from exc

    @staticmethod
    async def read_body(resp: httpx.Response, limit: int = 64 * 1024 * 1024) -> bytes:
        """Read a streaming response body up to the configured byte limit."""
        chunks: list[bytes] = []
        total = 0
        try:
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > limit:
                    raise UpstreamError("DeepSeek response too large", 502)
                chunks.append(chunk)
        except UpstreamError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            raise UpstreamError(f"Network error reading the DeepSeek response: {exc}", 502) from exc
        return b"".join(chunks)


class DeepSeekEnvelope:
    """Validation and unwrapping for DeepSeek JSON response envelopes."""

    @staticmethod
    def check_waf(status: int, headers: Mapping[str, str] | None, what: str) -> None:
        """Raise WafError when AWS WAF challenge or HTML error pages are detected."""
        action = (headers.get("x-amzn-waf-action") or "").lower() if headers else ""
        ctype = (headers.get("content-type") or "").lower() if headers else ""
        if action or (status in (202, 403, 405) and "text/html" in ctype):
            detail = f"WAF action '{action}'" if action else f"HTTP {status}"
            raise WafError(
                f"DeepSeek's firewall blocked the request to {what} ({detail}). Wait a few "
                "minutes and retry; if you use a VPN or proxy, try without it."
            )

    @staticmethod
    def unwrap(path: str, status: int, payload: Any) -> Any:
        """Validate envelope status/business codes and return biz_data."""
        if not isinstance(payload, dict):
            raise UpstreamError(f"DeepSeek returned an unexpected response for {path}")
        code = payload.get("code")
        msg = payload.get("msg") if isinstance(payload.get("msg"), str) else ""
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        if code in AUTH_ERROR_CODES or (status in (401, 403) and code in (None, 0)):
            raise AuthError(
                f"DeepSeek rejected the login token ({msg or code or status}). "
                "Run the 'login' command again.",
                code=code,
            )
        if status == 429:
            raise RateLimitError(
                f"DeepSeek rate limited the request{': ' + msg if msg else ''}. Wait and retry.",
                code=code,
            )
        if code not in (None, 0):
            detail = msg or data.get("biz_msg") or "unknown error"
            raise UpstreamError(
                f"DeepSeek error {code}: {detail}",
                status if 400 <= status < 600 else 502,
                code,
            )
        biz_code = data.get("biz_code")
        if biz_code not in (None, 0):
            detail = data.get("biz_msg") or f"error {biz_code}"
            raise UpstreamError(f"DeepSeek {path} failed: {detail}", 502, biz_code)
        if status >= 400:
            raise UpstreamError(
                f"DeepSeek {path} failed (HTTP {status})",
                status if status < 600 else 502,
            )
        if "biz_data" in data:
            return data.get("biz_data")
        return payload.get("biz_data", data)

    @classmethod
    def walk_dicts(cls, value: Any, depth: int = 0) -> Iterator[dict[str, Any]]:
        """Yield nested dictionaries up to a bounded recursion depth."""
        if depth > 12:
            return
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from cls.walk_dicts(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                yield from cls.walk_dicts(child, depth + 1)


class BrowserHeaders:
    """Helpers for client-hint and timezone headers matching browser sessions."""

    _CHROME_RE = re.compile(r"Chrome/(\d+)")
    _EDGE_RE = re.compile(r"Edg/(\d+)")

    @staticmethod
    def utc_offset_seconds() -> int:
        """Return the local UTC offset in seconds."""
        offset = _dt.datetime.now().astimezone().utcoffset()
        return int(offset.total_seconds()) if offset else 0

    @classmethod
    def client_hints(cls, creds: CredentialData, user_agent: str) -> dict[str, str]:
        """Build sec-ch-ua headers from stored browser brands or the user agent."""
        brands = creds.get("ua_brands")
        if isinstance(brands, list) and brands:
            parts = [
                f'"{b.get("brand")}";v="{b.get("version", "")}"'
                for b in brands
                if isinstance(b, dict) and b.get("brand")
            ]
            sec_ua = ", ".join(parts)
        else:
            chrome = cls._CHROME_RE.search(user_agent)
            if not chrome:
                return {}
            edge = cls._EDGE_RE.search(user_agent)
            major = chrome.group(1)
            lead = (
                f'"Microsoft Edge";v="{edge.group(1)}"' if edge else f'"Google Chrome";v="{major}"'
            )
            sec_ua = f'{lead}, "Chromium";v="{major}", "Not(A:Brand";v="24"'
        platform = creds.get("ua_platform")
        if not isinstance(platform, str) or not platform:
            if "Windows" in user_agent:
                platform = "Windows"
            elif "Mac OS X" in user_agent:
                platform = "macOS"
            elif "Linux" in user_agent:
                platform = "Linux"
            else:
                platform = ""
        headers = {"sec-ch-ua": sec_ua, "sec-ch-ua-mobile": "?0"}
        if platform:
            headers["sec-ch-ua-platform"] = f'"{platform}"'
        return headers


HttpTransport = AsyncHttpTransport
http_transport = AsyncHttpTransport()

configure_proxy = http_transport.configure_proxy
check_waf = DeepSeekEnvelope.check_waf
unwrap_envelope = DeepSeekEnvelope.unwrap
utc_offset_seconds = BrowserHeaders.utc_offset_seconds
client_hint_headers = BrowserHeaders.client_hints
walk_dicts = DeepSeekEnvelope.walk_dicts
