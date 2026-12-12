"""DeepSeek Web as an OpenAI-compatible async API.

The package exposes chat.deepseek.com through an OpenAI-compatible FastAPI/Uvicorn
HTTP server, a command-line client, and an optional Tkinter desktop application.
"""

from ._version import __version__
from .api import ApiServer, create_fastapi_app
from .core import CredentialStore
from .service import App
from .upstream import DeepSeekClient

__all__ = [
    "ApiServer",
    "App",
    "CredentialStore",
    "DeepSeekClient",
    "__version__",
    "create_fastapi_app",
]
