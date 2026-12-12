"""Shared configuration, errors, credentials, and logging primitives."""

from __future__ import annotations

from .constants import APP_NAME, DEFAULT_HOST, DEFAULT_PORT, MODEL_IDS
from .credentials import (
    AppPaths,
    CredentialData,
    CredentialSource,
    CredentialSourceInfo,
    CredentialStore,
    TokenExtractor,
    UaBrandInfo,
    extract_user_token,
)
from .errors import (
    AuthError,
    BadRequest,
    ImageError,
    LoginError,
    PowError,
    RateLimitError,
    UpstreamError,
)
from .jsonutils import JsCodec
from .logging import LogManager, debug, log, logger, say, set_verbose

__all__ = [
    "APP_NAME",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MODEL_IDS",
    "AppPaths",
    "AuthError",
    "BadRequest",
    "CredentialData",
    "CredentialSource",
    "CredentialSourceInfo",
    "CredentialStore",
    "ImageError",
    "JsCodec",
    "LogManager",
    "LoginError",
    "PowError",
    "RateLimitError",
    "TokenExtractor",
    "UaBrandInfo",
    "UpstreamError",
    "debug",
    "extract_user_token",
    "log",
    "logger",
    "say",
    "set_verbose",
]
