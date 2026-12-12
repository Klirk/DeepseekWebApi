"""Image reference extraction, validation, and SSRF-safe async downloading."""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import re
import socket
import urllib.parse
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from ..core.constants import DEFAULT_USER_AGENT
from ..core.errors import ImageError

MAX_IMAGES = 10
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_REDIRECTS = 5
MAX_IMAGE_FETCH_CONCURRENCY = 4


@dataclass(slots=True)
class _TotalByteBudget:
    """Shared cumulative byte-limit tracker across concurrent image loads."""

    limit: int
    used: int = 0

    def consume(self, count: int) -> None:
        self.used += count
        if self.used > self.limit:
            raise ImageError("Images exceed the 50 MiB request limit", 400)


class ImageLoader:
    """Extractor, validator, and async downloader for chat image attachments."""

    MAX_COUNT = MAX_IMAGES
    MAX_BYTES = MAX_IMAGE_BYTES
    MAX_TOTAL_BYTES = MAX_TOTAL_IMAGE_BYTES
    _DATA_URI_HEADER_RE = re.compile(r"^data:image/(?:png|jpe?g|gif|webp);base64$", re.I)

    @classmethod
    def find_refs(cls, messages: list[Any]) -> list[str]:
        """Collect unique image URLs and data URIs from OpenAI or Anthropic message blocks."""
        refs: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                cls._visit_content(message.get("content"), 0, refs)
        return list(dict.fromkeys(refs))

    @classmethod
    def _visit_content(cls, node: Any, depth: int, refs: list[str]) -> None:
        if depth > 8:
            return
        if isinstance(node, list):
            for child in node:
                cls._visit_content(child, depth + 1, refs)
            return
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        if kind in ("image_url", "input_image"):
            raw = node.get("image_url")
            url = raw if isinstance(raw, str) else raw.get("url") if isinstance(raw, dict) else None
            if isinstance(url, str) and url:
                refs.append(url)
                return
        if kind == "image":
            source = node.get("source")
            if isinstance(source, dict):
                if source.get("type") == "base64" and isinstance(source.get("data"), str):
                    media = source.get("media_type")
                    media_type = media if isinstance(media, str) else "image/png"
                    refs.append(f"data:{media_type};base64,{source['data']}")
                    return
                if (
                    source.get("type") == "url"
                    and isinstance(source.get("url"), str)
                    and source["url"]
                ):
                    refs.append(source["url"])
                    return
        for child in node.values():
            if isinstance(child, (list, dict)):
                cls._visit_content(child, depth + 1, refs)

    @staticmethod
    def sniff_format(data: bytes) -> str | None:
        """Identify image format from file magic bytes."""
        if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
            return "png"
        if len(data) >= 6 and data[:4] == b"GIF8":
            return "gif"
        if len(data) >= 4 and data[:2] == b"\xff\xd8":
            return "jpeg"
        if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "webp"
        return None

    @staticmethod
    def _is_public_address(raw_address: str) -> bool:
        ip = ipaddress.ip_address(raw_address.split("%")[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return (
            ip.is_global
            and not ip.is_multicast
            and not ip.is_private
            and not ip.is_loopback
            and not ip.is_link_local
            and not ip.is_reserved
            and not ip.is_unspecified
        )

    @classmethod
    async def _resolve_public_ips(cls, url: str) -> tuple[urllib.parse.SplitResult, list[str]]:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ImageError("Image URLs must use HTTPS", 400)
        try:
            port = parts.port or 443
        except ValueError as exc:
            raise ImageError("Invalid image URL port", 400) from exc
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(
                parts.hostname,
                port,
                proto=socket.IPPROTO_TCP,
            )
        except (socket.gaierror, UnicodeError) as exc:
            raise ImageError("Could not resolve the image host", 400) from exc
        if not infos:
            raise ImageError("Could not resolve the image host", 400)
        resolved: list[str] = []
        for info in infos:
            address = str(info[4][0]).split("%")[0]
            if not cls._is_public_address(address):
                raise ImageError("Image URLs must point to a public host", 400)
            if address not in resolved:
                resolved.append(address)
        return parts, resolved

    @classmethod
    async def check_public_https(cls, url: str) -> None:
        """Ensure URL uses HTTPS without userinfo and resolves exclusively to public IPs."""
        await cls._resolve_public_ips(url)

    @staticmethod
    def _pin_url_to_ip(parts: urllib.parse.SplitResult, ip_addr: str) -> str:
        host_literal = f"[{ip_addr}]" if ":" in ip_addr else ip_addr
        try:
            port = parts.port
        except ValueError:
            port = None
        netloc = f"{host_literal}:{port}" if port is not None else host_literal
        return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))

    @staticmethod
    @asynccontextmanager
    async def _client_scope(
        client: httpx.AsyncClient | None,
        request_timeout: float,
    ) -> AsyncGenerator[httpx.AsyncClient]:
        if client is not None:
            yield client
            return
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(request_timeout, connect=min(15.0, request_timeout)),
            trust_env=False,
            http2=False,
        ) as owned_client:
            yield owned_client

    @classmethod
    async def fetch_public_image(
        cls,
        url: str,
        *,
        client: httpx.AsyncClient | None = None,
        request_timeout: float = 30.0,
    ) -> bytes:
        """Download an image from a verified public HTTPS URL with SSRF-safe redirects."""
        async with cls._client_scope(client, request_timeout) as active_client:
            return await cls._fetch_with_client(
                active_client, url, request_timeout, pin_ip=(client is None)
            )

    @classmethod
    async def _fetch_with_client(
        cls,
        client: httpx.AsyncClient,
        url: str,
        request_timeout: float,
        *,
        pin_ip: bool = False,
        budget: _TotalByteBudget | None = None,
    ) -> bytes:
        current_url = url
        timeout = httpx.Timeout(request_timeout, connect=min(15.0, request_timeout))
        for _ in range(MAX_IMAGE_REDIRECTS + 1):
            headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "image/*"}
            extensions: dict[str, Any] = {}
            if pin_ip:
                parts, ips = await cls._resolve_public_ips(current_url)
                target_url = cls._pin_url_to_ip(parts, ips[0])
                headers["Host"] = parts.netloc
                if parts.hostname:
                    extensions["sni_hostname"] = parts.hostname
            else:
                await cls.check_public_https(current_url)
                target_url = current_url
            try:
                async with client.stream(
                    "GET",
                    target_url,
                    headers=headers,
                    timeout=timeout,
                    extensions=extensions or None,
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise ImageError("Image redirect missing Location header", 400)
                        current_url = urllib.parse.urljoin(current_url, location)
                        continue
                    if resp.status_code >= 400:
                        raise ImageError(
                            f"Could not fetch the image (HTTP {resp.status_code})", 400
                        )
                    return await cls._read_bounded(resp, budget=budget)
            except ImageError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                raise ImageError("Could not fetch the image from a public HTTPS URL", 400) from exc
        raise ImageError("Too many redirects while fetching image", 400)

    @classmethod
    async def _read_bounded(
        cls,
        resp: httpx.Response,
        *,
        budget: _TotalByteBudget | None = None,
    ) -> bytes:
        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            size = len(chunk)
            total += size
            if total > cls.MAX_BYTES:
                raise ImageError("Images must be 20 MiB or smaller", 400)
            if budget is not None:
                budget.consume(size)
            chunks.append(chunk)
        return b"".join(chunks)

    @classmethod
    def _decode_data_uri(cls, ref: str) -> bytes:
        header, sep, payload = ref.partition(",")
        payload = re.sub(r"\s+", "", payload)
        if (
            not sep
            or not cls._DATA_URI_HEADER_RE.match(header)
            or not payload
            or len(payload) > (cls.MAX_BYTES + 2) // 3 * 4
        ):
            raise ImageError("Expected a base64 PNG, JPEG, GIF or WebP image (maximum 20 MiB)", 400)
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ImageError("Invalid base64 image", 400) from exc

    @classmethod
    async def load_one(
        cls,
        ref: str,
        *,
        client: httpx.AsyncClient | None = None,
        pin_ip: bool | None = None,
        budget: _TotalByteBudget | None = None,
    ) -> tuple[bytes, str]:
        """Decode a data URI or download a remote image and verify its format."""
        if ref.startswith("data:"):
            data = await asyncio.to_thread(cls._decode_data_uri, ref)
            if budget is not None:
                budget.consume(len(data))
        else:
            effective_pin = (client is None) if pin_ip is None else pin_ip
            async with cls._client_scope(client, 30.0) as active_client:
                data = await cls._fetch_with_client(
                    active_client,
                    ref,
                    30.0,
                    pin_ip=effective_pin,
                    budget=budget,
                )
        fmt = cls.sniff_format(data)
        if not fmt or not data or len(data) > cls.MAX_BYTES:
            raise ImageError("Invalid image or image exceeds 20 MiB", 400)
        return data, fmt

    @classmethod
    async def load_all(
        cls,
        messages: list[Any],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> list[tuple[bytes, str]]:
        """Load and validate all images referenced in a request's messages."""
        refs = cls.find_refs(messages)
        if not refs:
            return []
        if len(refs) > cls.MAX_COUNT:
            raise ImageError("DeepSeek supports at most 10 images per request", 400)

        results: list[tuple[bytes, str] | None] = [None] * len(refs)
        sem = asyncio.Semaphore(MAX_IMAGE_FETCH_CONCURRENCY)
        budget = _TotalByteBudget(limit=cls.MAX_TOTAL_BYTES)
        pin_ip = client is None

        async def fetch_idx(idx: int, ref: str, shared_client: httpx.AsyncClient) -> None:
            async with sem:
                results[idx] = await cls.load_one(
                    ref,
                    client=shared_client,
                    pin_ip=pin_ip,
                    budget=budget,
                )

        async with cls._client_scope(client, 30.0) as shared_client:
            try:
                async with asyncio.TaskGroup() as tg:
                    for idx, ref in enumerate(refs):
                        tg.create_task(fetch_idx(idx, ref, shared_client))
            except* ImageError as eg:
                raise eg.exceptions[0] from None

        return [item for item in results if item is not None]


find_image_refs = ImageLoader.find_refs
sniff_image_format = ImageLoader.sniff_format
fetch_public_image = ImageLoader.fetch_public_image
load_image = ImageLoader.load_one
load_images = ImageLoader.load_all
