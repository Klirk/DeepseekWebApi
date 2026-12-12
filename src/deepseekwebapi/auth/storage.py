"""Chromium profile localStorage reader supporting SQLite and LevelDB."""

from __future__ import annotations

import contextlib
import importlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..core.constants import DEEPSEEK_BASE
from ..core.logging import logger
from .leveldb import LevelDbReader

LS_TOKEN_KEY = "userToken"  # noqa: S105  # LocalStorage key name, not a secret
LS_DEVICE_KEY = "deepseek-device-id:chat"


class ChromiumStorageReader:
    """Reads DeepSeek localStorage values from Chromium SQLite or LevelDB storage."""

    TOKEN_KEY = LS_TOKEN_KEY
    DEVICE_KEY = LS_DEVICE_KEY

    @staticmethod
    def _storage_key_names(names: tuple[str, ...]) -> dict[bytes, str]:
        wanted: dict[bytes, str] = {}
        for name in names:
            wanted[b"\x01" + name.encode("latin-1")] = name
            wanted[b"\x00" + name.encode("utf-16-le")] = name
        return wanted

    @staticmethod
    def _decode_value(raw: bytes | None, compression: int = 0) -> str | None:
        if raw is None:
            return None
        if compression == 1:
            try:
                zstd = importlib.import_module("compression.zstd")
                raw = zstd.decompress(raw)
            except ImportError, OSError, ValueError, RuntimeError:
                return None
        elif compression:
            return None
        if not raw:
            return ""
        try:
            if raw[0] == 1:
                return raw[1:].decode("latin-1")
            if raw[0] == 0:
                return raw[1:].decode("utf-16-le")
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None

    @classmethod
    def _read_leveldb(cls, directory: Path, origin: str, names: tuple[str, ...]) -> dict[str, str]:
        prefix = b"_" + origin.encode("utf-8")
        wanted = cls._storage_key_names(names)
        newest: dict[str, tuple[int, bytes | None]] = {}
        paths = (
            sorted(directory.glob("*.ldb"))
            + sorted(directory.glob("*.sst"))
            + sorted(directory.glob("*.log"))
        )
        for path in paths:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            entries = (
                LevelDbReader.read_log_entries(data)
                if path.suffix == ".log"
                else LevelDbReader.read_table_entries(data, prefix)
            )
            try:
                for sequence, key, value in entries:
                    if not key.startswith(prefix):
                        continue
                    rest = key[len(prefix) :]
                    if rest[:1] == b"/":
                        rest = rest[1:]
                    name = wanted.get(rest[1:]) if rest[:1] == b"\x00" else None
                    if name and (name not in newest or sequence >= newest[name][0]):
                        newest[name] = (sequence, value)
            except ValueError, IndexError:
                continue
        out: dict[str, str] = {}
        for name, (_, value) in newest.items():
            text = cls._decode_value(value)
            if text is not None:
                out[name] = text
        return out

    @classmethod
    def _read_sqlite(cls, path: Path, origin: str, names: tuple[str, ...]) -> dict[str, str]:
        import sqlite3

        out: dict[str, str] = {}
        try:
            with tempfile.TemporaryDirectory(
                prefix="dswebapi-", ignore_cleanup_errors=True
            ) as tmp_dir:
                tmp = Path(tmp_dir)
                for suffix in ("", "-wal", "-journal"):
                    source = Path(str(path) + suffix)
                    if source.is_file():
                        shutil.copyfile(str(source), str(tmp / ("LocalStorage" + suffix)))
                with contextlib.closing(sqlite3.connect(str(tmp / "LocalStorage"))) as con:
                    keys = [(origin + "/").encode("utf-8"), origin.encode("utf-8")]
                    row = con.execute(
                        "SELECT row_id FROM maps WHERE storage_key IN (?, ?)", keys
                    ).fetchone()
                    if row:
                        for encoded, name in cls._storage_key_names(names).items():
                            if name in out:
                                continue
                            found = con.execute(
                                "SELECT value_compression_type, value "
                                "FROM map_entries WHERE map_id = ? AND key = ?",
                                (row[0], encoded),
                            ).fetchone()
                            if found:
                                text = cls._decode_value(bytes(found[1]), int(found[0] or 0))
                                if text is not None:
                                    out[name] = text
        except (OSError, sqlite3.Error) as exc:
            logger.debug(f"Could not read {path}: {exc}")
        return out

    @classmethod
    def read_profile(cls, profile: Path, origin: str | None = None) -> dict[str, str]:
        """Read DeepSeek's userToken and device id from one Chromium profile folder."""
        target_origin = origin or DEEPSEEK_BASE
        names = (cls.TOKEN_KEY, cls.DEVICE_KEY)
        values: dict[str, str] = {}
        if (profile / "LocalStorage").is_file():
            values = cls._read_sqlite(profile / "LocalStorage", target_origin, names)
        leveldb = profile / "Local Storage" / "leveldb"
        if leveldb.is_dir() and cls.TOKEN_KEY not in values:
            for name, value in cls._read_leveldb(leveldb, target_origin, names).items():
                values.setdefault(name, value)
        return values

    @staticmethod
    def plain_value(raw: Any) -> str | None:
        """Unwrap a plain string or {"value": ...} localStorage value."""
        if not isinstance(raw, str) or not raw.strip():
            return None
        text = raw.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except ValueError:
                return None
            value = parsed.get("value") if isinstance(parsed, dict) else None
            return value.strip() if isinstance(value, str) and value.strip() else None
        return text.strip('"') or None


read_profile_storage = ChromiumStorageReader.read_profile
