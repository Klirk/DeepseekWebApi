"""Application error hierarchy."""

from __future__ import annotations


class UpstreamError(Exception):
    """Failure talking to chat.deepseek.com, carrying HTTP status and optional code."""

    status: int = 502
    error_type: str = "upstream_error"

    def __init__(
        self,
        message: str,
        status: int | None = None,
        code: int | str | None = None,
    ) -> None:
        super().__init__(message)
        if status is not None:
            self.status = status
        self.code = code


class AuthError(UpstreamError):
    """Authentication failure reported by DeepSeek."""

    status = 401
    error_type = "authentication_error"


class RateLimitError(UpstreamError):
    """Rate limit exceeded upstream."""

    status = 429
    error_type = "rate_limit_error"


class WafError(UpstreamError):
    """Request blocked by upstream firewall or challenge page."""

    status = 503
    error_type = "upstream_blocked"


class BadRequest(Exception):
    """Client request validation error."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class PowError(UpstreamError):
    """Proof-of-work challenge validation or solving failure."""


class ImageError(UpstreamError):
    """Image reference, download, or upload error."""

    error_type = "invalid_request_error"


class LoginError(Exception):
    """Interactive or browser-based login failure."""
