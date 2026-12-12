"""Tkinter widget layout builders for the desktop application window."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

from ..core.constants import MODEL_IDS
from ..core.logging import logger
from .settings import GUI_COLORS, WindowsStartupManager

if TYPE_CHECKING:
    from .app import DesktopApp


class PanelBuilder:
    """Constructs the Tkinter panels, fonts, and controls for DesktopApp."""

    def __init__(self, app: DesktopApp) -> None:
        self.app = app

    @staticmethod
    def create_icon(tk: Any, root: Any) -> Any:
        """Draw the 32x32 application icon directly with PhotoImage."""
        size = 32
        image = tk.PhotoImage(master=root, width=size, height=size)
        rows: list[str] = []
        outside: list[tuple[int, int]] = []
        for y in range(size):
            row: list[str] = []
            for x in range(size):
                distance = ((x - 15.5) ** 2 + (y - 15.5) ** 2) ** 0.5
                if distance > 15.5:
                    row.append("#ffffff")
                    outside.append((x, y))
                elif 6.0 <= distance <= 9.5:
                    row.append("#ffffff")
                else:
                    row.append(GUI_COLORS["accent"])
            rows.append("{" + " ".join(row) + "}")
        image.put(" ".join(rows))
        for x, y in outside:
            root.tk.call(str(image), "transparency", "set", x, y, 1)
        return image

    def build(self) -> None:
        """Populate the root window with all frames, tabs, and bindings."""
        app = self.app
        tk, ttk = app.tk, app.ttk
        root = app.root
        root.title("DeepSeek Web API")
        app.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        root.minsize(round(720 * app.scale), round(640 * app.scale))
        try:
            app._icon = self.create_icon(tk, root)
            root.iconphoto(True, app._icon)
        except tk.TclError:
            pass
        style = ttk.Style(root)
        if os.name != "nt" and sys.platform != "darwin" and "clam" in style.theme_names():
            style.theme_use("clam")
        base = app.tkfont.nametofont("TkDefaultFont")
        app.font_bold = base.copy()
        app.font_bold.configure(weight="bold")
        text_font = app.tkfont.nametofont("TkTextFont")
        app.font_italic = text_font.copy()
        app.font_italic.configure(slant="italic")
        app.font_text_bold = text_font.copy()
        app.font_text_bold.configure(weight="bold")
        style.configure("Status.TLabel", font=app.font_bold)
        style.configure("Muted.TLabel", foreground=GUI_COLORS["muted"])

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)
        self.build_account(outer).grid(row=0, column=0, sticky="ew")
        self.build_server(outer).grid(row=1, column=0, sticky="ew", pady=(10, 0))
        notebook = ttk.Notebook(outer)
        notebook.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        notebook.add(self.build_chat(notebook), text="  Try it  ")
        notebook.add(self.build_connect(notebook), text="  Connect an app  ")
        notebook.add(self.build_log(notebook), text="  Log  ")
        app.notebook = notebook
        app.stats_var = tk.StringVar()
        ttk.Label(outer, textvariable=app.stats_var, style="Muted.TLabel").grid(
            row=3, column=0, sticky="w", pady=(6, 0)
        )

    def build_account(self, parent: Any) -> Any:
        """Build the DeepSeek account status and sign-in control panel."""
        app = self.app
        tk, ttk = app.tk, app.ttk
        frame = ttk.LabelFrame(parent, text=" DeepSeek account ", padding=(12, 6, 12, 10))
        frame.columnconfigure(1, weight=1)
        app.account_dot = app._dot(frame)
        app.account_dot.grid(row=0, column=0, sticky="w", padx=(0, 8))
        app.account_var = tk.StringVar(value="Checking the saved login...")
        ttk.Label(frame, textvariable=app.account_var, style="Status.TLabel").grid(
            row=0, column=1, sticky="w"
        )
        app.account_detail_var = tk.StringVar()
        app.account_detail = ttk.Label(
            frame,
            textvariable=app.account_detail_var,
            style="Muted.TLabel",
            wraplength=round(660 * app.scale),
            justify="left",
        )
        app.account_detail.grid(row=1, column=1, sticky="w", pady=(2, 8))
        buttons = ttk.Frame(frame)
        buttons.grid(row=2, column=0, columnspan=2, sticky="w")
        app.btn_import = ttk.Button(
            buttons, text="Use my browser's login", command=app.login_from_browser
        )
        app.btn_window = ttk.Button(
            buttons, text="Open sign-in window", command=app.login_in_window
        )
        app.btn_paste = ttk.Button(buttons, text="Paste a token...", command=app.login_paste)
        app.btn_signout = ttk.Button(buttons, text="Sign out", command=app.sign_out)
        app.btn_cancel = ttk.Button(buttons, text="Cancel", command=app.cancel_login)
        for column, button in enumerate(
            (app.btn_import, app.btn_window, app.btn_paste, app.btn_signout, app.btn_cancel)
        ):
            button.grid(row=0, column=column, padx=(0, 6))
        app.btn_cancel.grid_remove()
        return frame

    def build_server(self, parent: Any) -> Any:
        """Build the API server configuration and start/stop control panel."""
        app = self.app
        tk, ttk = app.tk, app.ttk
        frame = ttk.LabelFrame(parent, text=" API server ", padding=(12, 6, 12, 10))
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Label(row, text="Port").pack(side="left")
        app.port_var = tk.StringVar(value=str(app.settings["port"]))
        app.port_entry = ttk.Spinbox(row, from_=1, to=65535, textvariable=app.port_var, width=7)
        app.port_entry.pack(side="left", padx=(6, 18))
        ttk.Label(row, text="API key").pack(side="left")
        app.key_var = tk.StringVar(value=app.settings["api_key"])
        ttk.Entry(row, textvariable=app.key_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Generate", command=app.generate_key).pack(side="left")
        ttk.Label(
            frame,
            text="Apps must send this as their API key. Leave it empty to accept any key.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(4, 6))
        options = ttk.Frame(frame)
        options.pack(fill="x")
        app.lan_var = tk.BooleanVar(value=app.settings["lan"])
        app.cors_var = tk.BooleanVar(value=app.settings["cors"])
        app.autostart_var = tk.BooleanVar(value=app.settings["autostart"])
        app.keep_sessions_var = tk.BooleanVar(value=app.settings["keep_sessions"])
        app.concurrency_var = tk.StringVar(value=str(app.settings["max_concurrency"]))
        entry = WindowsStartupManager.entry_path()
        app.at_login_var = tk.BooleanVar(value=bool(entry and entry.exists()))
        app.lan_check = ttk.Checkbutton(
            options,
            text="Allow other devices on my network",
            variable=app.lan_var,
            command=app._settings_changed,
        )
        app.lan_check.grid(row=0, column=0, sticky="w", padx=(0, 28))
        ttk.Checkbutton(
            options,
            text="Allow web apps on other sites (CORS)",
            variable=app.cors_var,
            command=app._settings_changed,
        ).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(
            options,
            text="Start the server when this window opens",
            variable=app.autostart_var,
            command=app._settings_changed,
        ).grid(row=1, column=0, sticky="w", padx=(0, 28), pady=(2, 0))
        if entry is not None:
            ttk.Checkbutton(
                options,
                text="Open at Windows sign-in",
                variable=app.at_login_var,
                command=app._toggle_open_at_login,
            ).grid(row=1, column=1, sticky="w", pady=(2, 0))
        ttk.Checkbutton(
            options,
            text="Keep temporary chats in DeepSeek history",
            variable=app.keep_sessions_var,
            command=app._settings_changed,
        ).grid(row=2, column=0, sticky="w", padx=(0, 28), pady=(2, 0))
        conc_row = ttk.Frame(options)
        conc_row.grid(row=2, column=1, sticky="w", pady=(2, 0))
        ttk.Label(conc_row, text="Max parallel requests").pack(side="left")
        app.concurrency_entry = ttk.Spinbox(
            conc_row, from_=1, to=32, textvariable=app.concurrency_var, width=4
        )
        app.concurrency_entry.pack(side="left", padx=(6, 0))
        ttk.Separator(frame).pack(fill="x", pady=8)
        control = ttk.Frame(frame)
        control.pack(fill="x")
        app.server_btn = ttk.Button(
            control, text="Start server", command=app.toggle_server, width=14
        )
        app.server_btn.pack(side="left")
        app.server_dot = app._dot(control)
        app.server_dot.pack(side="left", padx=(14, 6))
        app.server_var = tk.StringVar(value="Stopped")
        ttk.Label(control, textvariable=app.server_var).pack(side="left")
        app.copy_url_btn = ttk.Button(
            control, text="Copy URL", command=lambda: app._copy(app.base_url(), app.copy_url_btn)
        )
        app.copy_url_btn.pack(side="right")
        app.url_var = tk.StringVar()
        ttk.Entry(control, textvariable=app.url_var, state="readonly", width=32).pack(
            side="right", padx=6
        )
        app.key_var.trace_add("write", lambda *_: app._settings_changed())
        app.port_var.trace_add("write", lambda *_: app._settings_changed())
        app.concurrency_var.trace_add("write", lambda *_: app._settings_changed())
        return frame

    def build_chat(self, parent: Any) -> Any:
        """Build the interactive test-chat tab."""
        app = self.app
        tk, ttk = app.tk, app.ttk
        frame = ttk.Frame(parent, padding=10)
        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text="Model").pack(side="left")
        app.model_var = tk.StringVar(value=app.settings["model"])
        ttk.Combobox(top, textvariable=app.model_var, values=MODEL_IDS, width=30).pack(
            side="left", padx=(6, 12)
        )
        app.think_var = tk.BooleanVar(value=app.settings["think"])
        app.search_var = tk.BooleanVar(value=app.settings["search"])
        ttk.Checkbutton(top, text="DeepThink", variable=app.think_var).pack(side="left")
        ttk.Checkbutton(top, text="Web search", variable=app.search_var).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(top, text="New chat", command=app.new_chat).pack(side="right")
        app.chat_out = app.scrolledtext.ScrolledText(
            frame,
            wrap="word",
            height=8,
            state="disabled",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=6,
        )
        app.chat_out.pack(fill="both", expand=True, pady=8)
        app.chat_out.tag_configure("who", font=app.font_text_bold, spacing1=4)
        app.chat_out.tag_configure(
            "reasoning", foreground=GUI_COLORS["muted"], font=app.font_italic
        )
        app.chat_out.tag_configure("meta", foreground=GUI_COLORS["muted"])
        app.chat_out.tag_configure("error", foreground=GUI_COLORS["bad"])
        bottom = ttk.Frame(frame)
        bottom.pack(fill="x")
        app.prompt = tk.Text(
            bottom, height=3, wrap="word", relief="solid", borderwidth=1, padx=6, pady=4
        )
        app.prompt.pack(side="left", fill="x", expand=True)
        side = ttk.Frame(bottom)
        side.pack(side="left", fill="y", padx=(8, 0))
        app.send_btn = ttk.Button(side, text="Send", command=app.send_chat)
        app.send_btn.pack(fill="x")
        app.stop_btn = ttk.Button(side, text="Stop", command=app.stop_chat)
        app.stop_btn.pack(fill="x", pady=(4, 0))
        app.set_enabled(app.stop_btn, False)

        def on_return(event: Any) -> str | None:
            if event.state & 0x0001:
                return None
            app.send_chat()
            return "break"

        app.prompt.bind("<Return>", on_return)
        ttk.Label(
            frame,
            text=(
                "Enter sends, Shift+Enter starts a new line. This talks to DeepSeek directly, "
                "so it works with the server stopped."
            ),
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(4, 0))
        return frame

    def readonly_text(self, parent: Any, height: int) -> Any:
        """Create a read-only monospaced text box."""
        app = self.app
        text = app.tk.Text(
            parent, height=height, wrap="none", relief="solid", borderwidth=1, padx=6, pady=4
        )
        text.configure(font=app.tkfont.nametofont("TkFixedFont"), state="disabled")
        return text

    def build_connect(self, parent: Any) -> Any:
        """Build the connection examples tab."""
        app = self.app
        ttk = app.ttk
        frame = ttk.Frame(parent, padding=10)
        frame.columnconfigure(1, weight=1)
        ttk.Label(
            frame,
            text=(
                "Point any OpenAI-compatible app at this server. "
                "Model names are listed in the Try it tab."
            ),
            wraplength=round(660 * app.scale),
            justify="left",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        app.connect_url_var = app.tk.StringVar()
        app.connect_key_var = app.tk.StringVar()
        ttk.Label(frame, text="Base URL").grid(row=1, column=0, sticky="w")
        ttk.Entry(frame, textvariable=app.connect_url_var, state="readonly").grid(
            row=1, column=1, sticky="ew", padx=6
        )
        copy_url = ttk.Button(
            frame, text="Copy", command=lambda: app._copy(app.connect_url_var.get(), copy_url)
        )
        copy_url.grid(row=1, column=2)
        ttk.Label(frame, text="API key").grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(frame, textvariable=app.connect_key_var, state="readonly").grid(
            row=2, column=1, sticky="ew", padx=6, pady=(4, 0)
        )
        copy_key = ttk.Button(
            frame,
            text="Copy",
            command=lambda: app._copy(app.key_var.get().strip() or "anything", copy_key),
        )
        copy_key.grid(row=2, column=2, pady=(4, 0))
        ttk.Label(frame, text="Python (pip install openai)").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(12, 2)
        )
        app.python_text = self.readonly_text(frame, 8)
        app.python_text.grid(row=4, column=0, columnspan=2, sticky="nsew")
        copy_py = ttk.Button(
            frame, text="Copy", command=lambda: app._copy(app._snippets()["python"], copy_py)
        )
        copy_py.grid(row=4, column=2, sticky="n", padx=(6, 0))
        shell = "curl (Command Prompt)" if os.name == "nt" else "curl"
        ttk.Label(frame, text=shell).grid(row=5, column=0, columnspan=2, sticky="w", pady=(12, 2))
        app.curl_text = self.readonly_text(frame, 3)
        app.curl_text.configure(wrap="char")
        app.curl_text.grid(row=6, column=0, columnspan=2, sticky="nsew")
        copy_curl = ttk.Button(
            frame, text="Copy", command=lambda: app._copy(app._snippets()["curl"], copy_curl)
        )
        copy_curl.grid(row=6, column=2, sticky="n", padx=(6, 0))
        frame.rowconfigure(4, weight=1)
        return frame

    def build_log(self, parent: Any) -> Any:
        """Build the live application log viewer tab."""
        app = self.app
        tk, ttk = app.tk, app.ttk
        frame = ttk.Frame(parent, padding=10)
        app.log_out = app.scrolledtext.ScrolledText(
            frame, wrap="word", height=8, state="disabled", relief="solid", borderwidth=1
        )
        app.log_out.configure(font=app.tkfont.nametofont("TkFixedFont"))
        app.log_out.pack(fill="both", expand=True)
        app.log_out.tag_configure("WARN", foreground=GUI_COLORS["warn"])
        app.log_out.tag_configure("ERROR", foreground=GUI_COLORS["bad"])
        app.log_out.tag_configure("DEBUG", foreground=GUI_COLORS["muted"])
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Clear", command=app._clear_log).pack(side="left")
        app.verbose_var = tk.BooleanVar(value=logger.is_verbose())
        ttk.Checkbutton(
            row,
            text="Detailed logging",
            variable=app.verbose_var,
            command=app._toggle_verbose,
        ).pack(side="left", padx=12)
        ttk.Button(row, text="Open data folder", command=app.open_data_folder).pack(side="right")
        return frame
