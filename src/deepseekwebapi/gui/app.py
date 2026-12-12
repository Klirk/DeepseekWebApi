"""Desktop application window for managing DeepSeek login, server, and test chat."""

from __future__ import annotations

import contextlib
import os
import queue
import secrets
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

from ..api import ApiServer
from ..core.constants import DEFAULT_PORT, USER_TOKEN_ENV
from ..core.credentials import AppPaths, CredentialStore
from ..core.logging import logger
from ..service import App
from .controllers import AccountController, ChatController, ServerController
from .panels import PanelBuilder
from .settings import (
    GUI_COLORS,
    GUI_DEFAULTS,
    ConnectionSnippetBuilder,
    GuiSettingsStore,
    WindowsStartupManager,
)


class DesktopApp:
    """Tkinter desktop coordinator for login management, local API server, and chat testing."""

    _icon: Any
    account_detail: Any
    account_detail_var: Any
    account_dot: Any
    account_var: Any
    at_login_var: Any
    autostart_var: Any
    btn_cancel: Any
    btn_import: Any
    btn_paste: Any
    btn_signout: Any
    btn_window: Any
    chat_out: Any
    concurrency_entry: Any
    concurrency_var: Any
    connect_key_var: Any
    connect_url_var: Any
    copy_url_btn: Any
    cors_var: Any
    curl_text: Any
    font_bold: Any
    font_italic: Any
    font_text_bold: Any
    keep_sessions_var: Any
    key_var: Any
    lan_check: Any
    lan_var: Any
    log_out: Any
    model_var: Any
    notebook: Any
    paste_dialog: tuple[Any, Any, Callable[[], None]]
    port_entry: Any
    port_var: Any
    prompt: Any
    python_text: Any
    scale: Any
    search_var: Any
    send_btn: Any
    server_btn: Any
    server_dot: Any
    server_var: Any
    stats_var: Any
    stop_btn: Any
    think_var: Any
    url_var: Any
    verbose_var: Any

    def __init__(self, root: Any, start_server: bool = False) -> None:
        import tkinter as tk
        from tkinter import font as tkfont
        from tkinter import messagebox, scrolledtext, ttk

        self.tk, self.ttk, self.tkfont = tk, ttk, tkfont
        self.messagebox, self.scrolledtext = messagebox, scrolledtext
        self.root = root
        self.settings = GuiSettingsStore.load()
        if self.settings["verbose"]:
            logger.set_verbose(True)
        self.store = CredentialStore(
            AppPaths.credentials_path(), env_token=os.environ.get(USER_TOKEN_ENV)
        )
        self.chat_app = App(self.store, keep_sessions=bool(self.settings["keep_sessions"]))
        self.server: ApiServer | None = None
        self.server_app: App | None = None
        self.closed = False
        self._save_job: str | None = None
        self._jobs: dict[str, str] = {}
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._sink = lambda level, line: self._calls.put(lambda: self._append_log(level, line))
        logger.add_sink(self._sink)

        self._account = AccountController(self)
        self._server_ctrl = ServerController(self)
        self._chat_ctrl = ChatController(self)

        PanelBuilder(self).build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._callback_error
        self._jobs["pump"] = root.after(50, self._pump)
        self._jobs["tick"] = root.after(1000, self._tick)
        self._server_ctrl.update_state()
        self.refresh_account(check=True)
        if start_server or self.settings["autostart"]:
            root.after(200, self.start_server)

    @property
    def history(self) -> list[dict[str, str]]:
        """Expose interactive chat history for compatibility."""
        return self._chat_ctrl.history

    @history.setter
    def history(self, value: list[dict[str, str]]) -> None:
        self._chat_ctrl.history = value

    def call(self, fn: Callable[..., Any], *args: Any) -> None:
        """Schedule fn(*args) onto the Tk main thread."""
        self._calls.put(lambda: fn(*args))

    def _pump(self) -> None:
        if self.closed:
            return
        for _ in range(500):
            try:
                fn = self._calls.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception as exc:
                logger.debug(traceback.format_exc())
                self._append_log("ERROR", f"Window update failed: {exc!r}")
            if self.closed:
                return
        self._jobs["pump"] = self.root.after(50, self._pump)

    def _callback_error(self, exc_type: Any, exc: BaseException, tb: Any) -> None:
        logger.log(f"Unexpected error in the window: {exc!r}", "ERROR")
        logger.debug("".join(traceback.format_exception(exc_type, exc, tb)))
        self.messagebox.showerror("DeepSeek Web API", f"Unexpected error: {exc}", parent=self.root)

    def _dot(self, parent: Any) -> Any:
        size = max(10, round(12 * self.root.winfo_fpixels("1i") / 96))
        background = self.ttk.Style(self.root).lookup("TFrame", "background") or self.root.cget(
            "background"
        )
        canvas = self.tk.Canvas(
            parent,
            width=size,
            height=size,
            highlightthickness=0,
            borderwidth=0,
            background=background,
        )
        canvas.create_oval(
            1, 1, size - 1, size - 1, fill=GUI_COLORS["muted"], outline="", tags="dot"
        )
        return canvas

    @staticmethod
    def paint_dot(dot: Any, color: str) -> None:
        """Update the fill color of a status indicator dot."""
        dot.itemconfigure("dot", fill=GUI_COLORS[color])

    @staticmethod
    def set_enabled(widget: Any, enabled: bool) -> None:
        """Enable or disable a ttk widget."""
        widget.state(["!disabled"] if enabled else ["disabled"])

    def _copy(self, text: str, button: Any = None) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        if button is not None:
            label = button.cget("text")
            button.configure(text="Copied")
            self.root.after(1200, lambda: button.configure(text=label))

    def _append_log(self, level: str, line: str) -> None:
        if self.closed or (level == "SAY" and not line.strip()):
            return
        if level == "SAY":
            line = f"[{time.strftime('%H:%M:%S')}]       {line}"
        widget = self.log_out
        widget.configure(state="normal")
        widget.insert("end", line + "\n", level)
        if int(widget.index("end-1c").split(".")[0]) > 3000:
            widget.delete("1.0", "500.0")
        widget.see("end")
        widget.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_out.configure(state="normal")
        self.log_out.delete("1.0", "end")
        self.log_out.configure(state="disabled")

    def _toggle_verbose(self) -> None:
        logger.set_verbose(bool(self.verbose_var.get()))
        self._settings_changed()

    @staticmethod
    def _set_text(widget: Any, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def parse_port(self) -> int | None:
        """Parse and validate the configured TCP port."""
        try:
            port = int(self.port_var.get().strip())
        except ValueError:
            return None
        return port if 1 <= port <= 65535 else None

    def parse_concurrency(self) -> int | None:
        """Parse and validate the configured max concurrency."""
        try:
            value = int(self.concurrency_var.get().strip())
        except ValueError:
            return None
        return value if 1 <= value <= 32 else None

    def base_url(self) -> str:
        """Return the active or configured local /v1 base URL."""
        port = self.server.server_address[1] if self.server else (self.parse_port() or DEFAULT_PORT)
        return f"http://127.0.0.1:{port}/v1"

    def _snippets(self) -> dict[str, str]:
        model = self.model_var.get().strip() or "deepseek-v4-flash"
        return ConnectionSnippetBuilder.build(self.base_url(), self.key_var.get().strip(), model)

    def update_connect(self) -> None:
        """Refresh the Connect an app tab fields and code snippets."""
        self.connect_url_var.set(self.base_url())
        self.connect_key_var.set(self.key_var.get().strip() or "anything (no key required)")
        snippets = self._snippets()
        self._set_text(self.python_text, snippets["python"])
        self._set_text(self.curl_text, snippets["curl"])

    def _collect_settings(self) -> dict[str, Any]:
        return {
            "port": self.parse_port() or self.settings["port"],
            "api_key": self.key_var.get().strip(),
            "lan": bool(self.lan_var.get()),
            "cors": bool(self.cors_var.get()),
            "autostart": bool(self.autostart_var.get()),
            "keep_sessions": bool(self.keep_sessions_var.get()),
            "max_concurrency": self.parse_concurrency() or self.settings["max_concurrency"],
            "verbose": bool(self.verbose_var.get()),
            "model": self.model_var.get().strip() or GUI_DEFAULTS["model"],
            "think": bool(self.think_var.get()),
            "search": bool(self.search_var.get()),
        }

    def save_settings(self) -> None:
        """Persist current GUI settings immediately."""
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
            self._save_job = None
        self.settings = self._collect_settings()
        GuiSettingsStore.save(self.settings)

    def _settings_changed(self) -> None:
        if not hasattr(self, "python_text"):
            return
        keep_sessions = bool(self.keep_sessions_var.get())
        self.chat_app.client.keep_sessions = keep_sessions
        app = self.server_app
        if app is not None:
            app.api_key = self.key_var.get().strip() or None
            app.cors = bool(self.cors_var.get())
            app.client.keep_sessions = keep_sessions
        if not self.server:
            self.url_var.set(self.base_url())
        self.update_connect()
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(600, self.save_settings)

    def _toggle_open_at_login(self) -> None:
        wanted = bool(self.at_login_var.get())
        try:
            WindowsStartupManager.set_enabled(wanted)
        except OSError as exc:
            self.at_login_var.set(not wanted)
            self.messagebox.showerror(
                "Open at Windows sign-in", f"Could not change it: {exc}", parent=self.root
            )
            return
        if wanted:
            logger.log("The window will open (and start the server) when you sign in to Windows")
        else:
            logger.log("The window will no longer open at Windows sign-in")

    def generate_key(self) -> None:
        """Populate a newly generated random API key."""
        self.key_var.set("sk-" + secrets.token_urlsafe(24))

    def open_data_folder(self) -> None:
        """Open the application data directory in the OS file manager."""
        folder = AppPaths.app_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            startfile = getattr(os, "startfile", None)
            if os.name == "nt" and startfile is not None:
                startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])  # noqa: S603, S607
            else:
                subprocess.Popen(["xdg-open", str(folder)])  # noqa: S603, S607
        except OSError as exc:
            self.messagebox.showerror("Open data folder", f"{folder}\n\n{exc}", parent=self.root)

    def _tick(self) -> None:
        if self.closed:
            return
        self.stats_var.set(self._server_ctrl.format_stats())
        self._jobs["tick"] = self.root.after(1000, self._tick)

    def refresh_account(self, check: bool = False) -> None:
        """Refresh the account status label and optionally verify with DeepSeek."""
        self._account.refresh(check=check)

    def login_from_browser(self) -> None:
        """Import an active DeepSeek session from an installed Chromium browser."""
        self._account.login_from_browser()

    def login_in_window(self) -> None:
        """Launch a dedicated browser window for signing in to DeepSeek."""
        self._account.login_in_window()

    def cancel_login(self) -> None:
        """Signal any in-progress browser window login to cancel."""
        self._account.cancel_login()

    def login_paste(self) -> None:
        """Open a modal dialog to paste a userToken or Copy as cURL snippet."""
        self._account.login_paste()

    def sign_out(self) -> None:
        """Remove saved credentials from disk and invalidate cached clients."""
        self._account.sign_out()

    def toggle_server(self) -> None:
        """Start or stop the local HTTP API server."""
        self._server_ctrl.toggle()

    def start_server(self) -> None:
        """Start the OpenAI-compatible Uvicorn server on a background daemon thread."""
        self._server_ctrl.start()

    def stop_server(self, then: Callable[[], None] | None = None) -> None:
        """Shut down the running Uvicorn HTTP server asynchronously."""
        self._server_ctrl.stop(then=then)

    def send_chat(self) -> None:
        """Send the prompt text to DeepSeek and stream the reply in the Try it tab."""
        self._chat_ctrl.send()

    def stop_chat(self) -> None:
        """Abort the active chat stream immediately."""
        self._chat_ctrl.stop()

    def new_chat(self) -> None:
        """Stop any running chat and clear conversation history."""
        self._chat_ctrl.new_chat()

    def close(self) -> None:
        """Confirm server shutdown if running, save settings, and destroy the window."""
        if self.server and not self.messagebox.askokcancel(
            "Quit", "The API server is running. Stop it and quit?", parent=self.root
        ):
            return
        self.save_settings()
        self.cancel_login()
        self.stop_chat()
        self.root.withdraw()
        self.stop_server(then=self._destroy)

    def _destroy(self) -> None:
        self.closed = True
        logger.remove_sink(self._sink)
        for job in list(self._jobs.values()) + ([self._save_job] if self._save_job else []):
            with contextlib.suppress(self.tk.TclError):
                self.root.after_cancel(job)
        self.root.destroy()
