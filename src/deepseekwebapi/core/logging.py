"""Thread-safe application logging and sink distribution."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Callable

LogSink = Callable[[str, str], None]


class LogManager:
    """Thread-safe console logger with optional debug verbosity and subscriber sinks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._verbose = False
        self._sinks: list[LogSink] = []

    def set_verbose(self, value: bool) -> None:
        """Enable or disable debug logging."""
        self._verbose = bool(value)

    def is_verbose(self) -> bool:
        """Return whether debug logging is enabled."""
        return self._verbose

    def add_sink(self, sink: LogSink) -> None:
        """Subscribe a callback receiving (level, formatted_line)."""
        with self._lock:
            self._sinks.append(sink)

    def remove_sink(self, sink: LogSink) -> None:
        """Unsubscribe a previously added log sink."""
        with self._lock, contextlib.suppress(ValueError):
            self._sinks.remove(sink)

    def _emit_to_sinks(self, level: str, line: str) -> None:
        with self._lock:
            sinks = list(self._sinks)
        for sink in sinks:
            with contextlib.suppress(Exception):
                sink(level, line)

    def log(self, message: str, level: str = "INFO") -> None:
        """Write a timestamped log line to stderr and registered sinks."""
        line = f"[{time.strftime('%H:%M:%S')}] {level:<5} {message}"
        with self._lock:
            try:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
            except OSError, ValueError, AttributeError:
                pass
        self._emit_to_sinks(level, line)

    def debug(self, message: str) -> None:
        """Emit a DEBUG log line when verbose mode is active."""
        if self._verbose:
            self.log(message, "DEBUG")

    def say(self, message: str = "") -> None:
        """Print user-facing CLI output and forward it to sinks."""
        with contextlib.suppress(OSError, ValueError, AttributeError):
            print(message, flush=True)
        self._emit_to_sinks("SAY", message)


logger = LogManager()

set_verbose = logger.set_verbose
is_verbose = logger.is_verbose
add_log_sink = logger.add_sink
remove_log_sink = logger.remove_sink
log = logger.log
debug = logger.debug
say = logger.say
