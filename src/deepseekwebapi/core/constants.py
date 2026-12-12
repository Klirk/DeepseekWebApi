"""Constants and model definitions for DeepSeek Web API."""

from __future__ import annotations

from typing import Final

DEEPSEEK_BASE: Final = "https://chat.deepseek.com"
COMPLETION_PATH: Final = "/api/v0/chat/completion"
CONTINUE_PATH: Final = "/api/v0/chat/continue"
UPLOAD_PATH: Final = "/api/v0/file/upload_file"
FETCH_FILES_PATH: Final = "/api/v0/file/fetch_files"

DEFAULT_CLIENT_VERSION: Final = "2.7.0"
DEFAULT_USER_AGENT: Final = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/155.0.0.0 Safari/537.36"
)

DEFAULT_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 20129
APP_NAME: Final = "DeepSeekWebAPI"
LEGACY_APP_NAMES: Final[tuple[str, ...]] = ("DeepSeekFreeAPI", "deepseek-web-api")

APP_HOME_ENV: Final = "DEEPSEEK_WEB_API_HOME"
LEGACY_APP_HOME_ENV: Final = "DEEPSEEK_FREE_API_HOME"
API_KEY_ENV: Final = "DEEPSEEK_WEB_API_KEY"
LEGACY_API_KEY_ENV: Final = "DEEPSEEK_FREE_API_KEY"
USER_TOKEN_ENV: Final = "DEEPSEEK_USER_TOKEN"  # noqa: S105  # Env var name, not a secret

ACCESS_TOKEN_TTL: Final = 3600
AUTH_ERROR_CODES: Final[frozenset[int]] = frozenset({40001, 40002, 40003})
MAX_CONTINUES: Final = 4
SETUP_RETRIES: Final = 2
SETUP_RETRY_DELAY: Final = 1.0
DEFAULT_AUTO_HISTORY_WINDOW: Final = 20
MAX_REQUEST_BYTES: Final = 100 * 1024 * 1024

MODEL_IDS: Final[tuple[str, ...]] = (
    "deepseek-v4-flash",
    "deepseek-v4-flash-think",
    "deepseek-v4-flash-search",
    "deepseek-v4-flash-think-search",
    "deepseek-v4-pro",
    "deepseek-v4-pro-think",
    "deepseek-v4-pro-search",
    "deepseek-v4-pro-think-search",
    "deepseek-chat",
    "deepseek-reasoner",
    "DeepSeek-R1",
    "DeepSeek-R1-Search",
    "DeepSeek-V3.2",
    "DeepSeek-Search",
)
