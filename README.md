# DeepSeekWebAPI

An OpenAI-compatible HTTP server for the [chat.deepseek.com](https://chat.deepseek.com) web app.
It wraps DeepSeek's web interface in the familiar API (`/v1/chat/completions`, `/v1/models`), so
the OpenAI SDK, LangChain, Continue, Cursor, Open WebUI, and any other OpenAI-compatible client
can talk to it.

What you get:

- a CLI (`deepseekwebapi`) — sign in, run the server, check status, send a one-off chat;
- a Tkinter desktop app (`deepseekwebapi-gui`) — sign in, run the server, and test requests
  in a single window;
- streaming responses (SSE), reasoning (DeepThink), web search, tool calling, JSON mode, and
  image upload.

> **Important.** This project is unofficial and not affiliated with DeepSeek. It uses your
> personal web session and is intended for local use. Automating the web interface may violate
> the service's terms of use, and your account may be restricted. Use it at your own risk and
> never expose the server to the public internet.

## Requirements

- Python **3.15+**;
- a browser with an active DeepSeek session — optional, since a token can be pasted manually;
- Tkinter — only for the GUI (bundled with Python on Windows and macOS).

Runtime dependencies are limited to FastAPI, Uvicorn, Pydantic, and httpx.

## Installation

```bash
git clone <repo-url> DeepseekWebApi
cd DeepseekWebApi

# uv (recommended)
uv sync

# or plain pip
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
pip install -e .
```

Once installed, the following commands are available:

```bash
deepseekwebapi --help
deepseekwebapi --version
```

You can also run the package straight from the sources without installing it:

```bash
set PYTHONPATH=src          # Windows
python -m deepseekwebapi --help
```

## Quick start

1. **Sign in to DeepSeek.** The `login` command first tries to reuse the session from an
   installed browser; if that fails, it opens a sign-in window:

   ```bash
   deepseekwebapi login
   ```

   Other options:

   ```bash
   deepseekwebapi login --browser chrome   # a specific browser
   deepseekwebapi login --manual           # paste a userToken or "Copy as cURL"
   deepseekwebapi login --token "..."      # save a token in one command
   ```

   The token and device data are stored in `credentials.json` inside your user data folder
   (see [Environment variables](#environment-variables)).

2. **Start the server:**

   ```bash
   deepseekwebapi
   # or explicitly
   deepseekwebapi serve
   ```

   Default address: `http://127.0.0.1:20129/v1`. If you are not signed in, the server tries to
   open a browser for authorization (disable this with `--no-auto-login`).

3. **Check it:**

   ```bash
   curl http://127.0.0.1:20129/health
   curl http://127.0.0.1:20129/v1/models
   ```

## Using the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:20129/v1",
    api_key="not-needed",  # or the key passed via --api-key
)

response = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[{"role": "user", "content": "Hello! Who are you?"}],
)
print(response.choices[0].message.content)
```

Streaming:

```python
stream = client.chat.completions.create(
    model="deepseek-v4-flash-think",
    messages=[{"role": "user", "content": "Explain why the sky is blue"}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="")
```

`curl`:

```bash
curl http://127.0.0.1:20129/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Hello"}]}'
```

## Models and flags

The list returned by `/v1/models` contains convenience aliases; any name is accepted. Behavior is
derived from substrings in the model name:

| Substring | What it enables |
| --- | --- |
| `pro`, `expert` | the `expert` model (Pro), otherwise `default` (Instant) |
| `think`, `r1`, `reason` | DeepThink / reasoning |
| `search` | web search |

For example:

- `deepseek-v4-flash` — a fast answer without reasoning;
- `deepseek-v4-flash-think` — reasoning;
- `deepseek-v4-pro-search` — Pro + search;
- `deepseek-v4-pro-think-search` — everything at once.

Flags can also be set in the request body: `thinking_enabled`, `search_enabled`,
`reasoning_effort`, `thinking: {"type": "enabled"}`, `web_search_options`, and so on.

## API features

- `GET /health` (also `/`, `/v1/health`) — status and sign-in state;
- `GET /v1/models`, `GET /v1/models/{id}` — model list;
- `POST /v1/chat/completions` — chat; `stream: true` enables SSE;
- `POST /chat/completions` — the same without the `/v1` prefix;
- `GET /v1/models` and chat are also available without `/v1` (`/models`, `/chat/completions`).

Additional support:

- **Tools / function calling.** Pass `tools` in the OpenAI format; the server emulates the
  tool-calling contract on top of DeepSeek's text protocol and returns regular `tool_calls`.
- **JSON mode.** `response_format: {"type": "json_object"}` or `{"type": "json_schema", ...}`.
- **Images.** `image_url` (OpenAI) and `image`/`source` (Anthropic-like format), including
  `data:` URIs and HTTPS links.
- **History.** `history_window` in the CLI/`App` controls how many turns are replayed; by default
  it is enabled automatically (up to 20).
- **Auto-continue.** If DeepSeek cuts off a long answer, the server asks it to continue up to
  4 times (disable with `--no-auto-continue`).
- **Login auto-refresh.** When the token expires, the server tries to re-read it from the browser
  profile it originally came from (disable with `--no-auto-refresh`).

## CLI

```text
deepseekwebapi [--version] {serve,login,logout,status,gui,chat} ...
```

| Command | Purpose |
| --- | --- |
| `serve` | run the API server (the default when no command is given) |
| `login` | reuse the browser session or open a sign-in window |
| `logout [--all]` | delete the saved token (and the browser profile with `--all`) |
| `status` | show the data folder, token state, and validate the token |
| `chat "..."` | send a single prompt from the terminal |
| `gui` | open the desktop app |

Useful `serve` flags:

```text
--host 127.0.0.1          interface to listen on
--port 20129              port
--api-key SECRET          require a key (Bearer or X-Api-Key)
--token TOKEN             use this token instead of the saved login
--browser chrome          browser for the initial sign-in
--no-auto-login           don't open a browser when not signed in
--no-auto-refresh         don't refresh the token from the browser profile
--no-auto-continue        don't continue answers that were cut off
--history-window N        how many turns to replay (0 — auto)
--keep-sessions           keep temporary chats in DeepSeek history
--cors                    allow cross-origin browser requests
--max-concurrency 4       number of parallel requests to DeepSeek
--verbose, -v             debug logging
--proxy URL               HTTP(S) proxy
```

Examples:

```bash
deepseekwebapi serve --port 8080 --api-key secret
deepseekwebapi serve --host 0.0.0.0 --port 8080   # trusted networks only!
deepseekwebapi chat "Explain PoW in brief" --think --search
deepseekwebapi status
deepseekwebapi logout --all
```

## Desktop app

```bash
deepseekwebapi gui
deepseekwebapi-gui
deepseekwebapi gui --start-server --minimized
```

The window lets you sign in, start and stop the server, view logs, copy the base URL and API
key, and send a test request. The GUI uses Tkinter and requires no extra packages.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `DEEPSEEK_USER_TOKEN` | a ready-made userToken; takes precedence over the file |
| `DEEPSEEK_WEB_API_KEY` | default API key for `serve` (the old `DEEPSEEK_FREE_API_KEY` is also read) |
| `DEEPSEEK_WEB_API_HOME` | data folder (the old `DEEPSEEK_FREE_API_HOME` is also read) |

Default data folder:

- Windows: `%LOCALAPPDATA%\DeepSeekWebAPI`
- macOS: `~/Library/Application Support/DeepSeekWebAPI`
- Linux: `$XDG_CONFIG_HOME/DeepSeekWebAPI` or `~/.config/DeepSeekWebAPI`

It contains `credentials.json` (mode `0600` on POSIX) and the browser profile created during a
windowed sign-in. If a folder from a previous version (`DeepSeekFreeAPI`) already exists, it is
used automatically so that your saved login is not lost.

## Security

- By default the server listens on `127.0.0.1` only and validates the `Host` header, protecting
  against DNS rebinding. Do not change `--host` unless you have to.
- Enable `--api-key` if other processes or users can reach the server.
- The token grants full access to your DeepSeek account. Do not commit `credentials.json`, do
  not share it with third parties, and do not publish logs containing the token.
- The server is not an authentication proxy: it uses **your** session for every request. It is
  not designed for multi-user scenarios.
- HTTPS is not implemented. For remote access, use a reverse proxy with TLS and
  authentication.

## Architecture

```
src/deepseekwebapi/
├── core/               # shared foundation with no dependencies on other layers
│   ├── constants.py    # models, endpoints, limits
│   ├── credentials.py  # token storage and masking
│   ├── errors.py       # error types with HTTP statuses
│   ├── jsonutils.py    # JS-compatible JSON/string helpers
│   └── logging.py      # say/log/debug and GUI sinks
├── crypto/             # proof-of-work
│   ├── keccak.py       # Keccak/SHA3 and DeepSeekHashV1
│   └── pow.py          # nonce search and the X-Ds-Pow-Response header
├── protocol/           # DeepSeek Web wire format
│   ├── prompt.py       # messages[] -> a single prompt
│   ├── stream.py       # SSE parsing, citations, token estimation
│   └── tools/          # tool contract and JSON Schema
│       ├── context.py  # tool names and fuzzy matching
│       ├── jsonish.py  # tolerant JSON parsing of model output
│       ├── parse.py    # response text -> OpenAI tool_calls
│       ├── schema.py   # argument validation against JSON Schema
│       └── markup/     # DSML, native tokens, and <tool> markup
├── upstream/           # transport to chat.deepseek.com
│   ├── http.py         # response envelope, WAF, browser hints
│   ├── client.py       # sessions, tokens, PoW, file uploads
│   └── images.py       # images, data URIs, SSRF checks
├── auth/               # DeepSeek sign-in
│   ├── leveldb.py      # read LevelDB/Snappy without third-party libraries
│   ├── storage.py      # Chromium profile localStorage (SQLite and LevelDB)
│   ├── profiles.py     # browser profile discovery, locale, User-Agent
│   ├── token.py        # find and validate saved tokens
│   ├── browser.py      # launch the sign-in window and wait for a token
│   └── manual.py       # save a manually pasted token
├── service/            # application business logic
│   ├── app.py          # shared state, limits, statistics
│   └── chat.py         # request execution: sessions, streaming, tools
├── api/
│   └── server.py       # FastAPI app and OpenAI-compatible routes
├── cli/                # argparse interface and commands
│   ├── parser.py       # argument definitions
│   ├── commands.py     # login/logout/status/chat/serve/gui
│   └── main.py         # entry point and console setup
├── gui/                # Tkinter application
│   ├── app.py          # window: sign-in, server, test chat
│   ├── panels.py       # tab and widget construction
│   ├── settings.py     # window settings, connection snippets, autostart
│   └── main.py         # window launch and fatal error handling
└── _version.py         # version from package metadata
```

Request flow:

1. `api/server.py` accepts JSON, validates `Host`/the API key, and creates a `ChatJob`.
2. `service/chat.py` validates messages, builds the prompt, opens a DeepSeek session, uploads
   images if needed, and solves the PoW.
3. `protocol/stream.py` parses DeepSeek SSE and turns it into OpenAI deltas.
4. `api/server.py` returns plain JSON or chunked SSE.

## Limitations

- DeepSeek Web is not a public API: request and SSE formats may change without notice. The
  project tries to be resilient to changes but cannot guarantee it.
- Token counts in `usage` are estimated rather than taken from billing.
- Tool-calling emulation relies on a text protocol and may fail; when a call is clearly broken,
  the server retries the request once in a new session.
- There are no accounts, quotas, billing, TLS, or horizontal scaling — this is a local,
  single-user gateway.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src tests
```

Coverage:

```bash
uv run pytest --cov=deepseekwebapi --cov-report=term-missing
```

Run these checks locally before opening a pull request.

## Status

The project is provided as is, without warranties. By using it, you agree to DeepSeek's terms of
use and take responsibility for complying with them.
