"""Minimal read-only LevelDB and Snappy reader for Chromium localStorage."""

from __future__ import annotations

from collections.abc import Iterator


class SnappyDecoder:
    """Raw Snappy decompressor for LevelDB table blocks."""

    @staticmethod
    def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
        """Decode an unsigned base-128 varint starting at pos."""
        result = 0
        shift = 0
        while True:
            byte = buf[pos]
            pos += 1
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result, pos
            shift += 7
            if shift > 63:
                raise ValueError("varint too long")

    @classmethod
    def decompress(cls, data: bytes) -> bytes:
        """Decompress a raw Snappy-compressed byte block."""
        size, pos = cls.read_varint(data, 0)
        out = bytearray()
        end = len(data)
        while pos < end:
            tag = data[pos]
            pos += 1
            kind = tag & 3
            if kind == 0:
                length = tag >> 2
                if length >= 60:
                    extra = length - 59
                    length = int.from_bytes(data[pos : pos + extra], "little")
                    pos += extra
                length += 1
                if pos + length > end:
                    raise ValueError("truncated snappy literal")
                out += data[pos : pos + length]
                pos += length
                continue
            if kind == 1:
                length = ((tag >> 2) & 7) + 4
                offset = ((tag >> 5) << 8) | data[pos]
                pos += 1
            elif kind == 2:
                length = (tag >> 2) + 1
                offset = int.from_bytes(data[pos : pos + 2], "little")
                pos += 2
            else:
                length = (tag >> 2) + 1
                offset = int.from_bytes(data[pos : pos + 4], "little")
                pos += 4
            if not 0 < offset <= len(out):
                raise ValueError("bad snappy copy offset")
            start = len(out) - offset
            if offset >= length:
                out += out[start : start + length]
            else:
                for i in range(length):
                    out.append(out[start + i])
        if len(out) != size:
            raise ValueError("snappy length mismatch")
        return bytes(out)


class LevelDbReader:
    """Read-only LevelDB write-ahead log and SSTable entry reader."""

    TABLE_MAGIC = (0xDB4775248B80FB57).to_bytes(8, "little")
    LOG_BLOCK_SIZE = 32768

    @classmethod
    def _batch_entries(cls, record: bytes) -> Iterator[tuple[int, bytes, bytes | None]]:
        sequence = int.from_bytes(record[:8], "little")
        count = int.from_bytes(record[8:12], "little")
        pos = 12
        for i in range(count):
            tag = record[pos]
            pos += 1
            key_len, pos = SnappyDecoder.read_varint(record, pos)
            key = record[pos : pos + key_len]
            pos += key_len
            if tag == 1:
                value_len, pos = SnappyDecoder.read_varint(record, pos)
                yield sequence + i, key, record[pos : pos + value_len]
                pos += value_len
            elif tag == 0:
                yield sequence + i, key, None
            else:
                return

    @classmethod
    def read_log_entries(cls, data: bytes) -> Iterator[tuple[int, bytes, bytes | None]]:
        """Yield (sequence, key, value_or_none) entries from a LevelDB WAL file."""
        pos = 0
        pending: bytearray | None = None
        while pos + 7 <= len(data):
            left = cls.LOG_BLOCK_SIZE - pos % cls.LOG_BLOCK_SIZE
            if left < 7:
                pos += left
                continue
            length = data[pos + 4] | (data[pos + 5] << 8)
            kind = data[pos + 6]
            start = pos + 7
            end = start + length
            if end > len(data):
                return
            if kind == 0 or length > left - 7:
                pos += left
                continue
            fragment = data[start:end]
            pos = end
            if kind == 1:
                yield from cls._batch_entries(fragment)
            elif kind == 2:
                pending = bytearray(fragment)
            elif kind == 3 and pending is not None:
                pending += fragment
            elif kind == 4 and pending is not None:
                pending += fragment
                record = bytes(pending)
                pending = None
                yield from cls._batch_entries(record)

    @staticmethod
    def _read_block(data: bytes, handle: bytes) -> bytes:
        offset, pos = SnappyDecoder.read_varint(handle, 0)
        size, _ = SnappyDecoder.read_varint(handle, pos)
        raw = data[offset : offset + size]
        compression = data[offset + size]
        if compression == 1:
            return SnappyDecoder.decompress(raw)
        if compression == 0:
            return raw
        raise ValueError("unsupported LevelDB block compression")

    @staticmethod
    def _block_entries(block: bytes) -> Iterator[tuple[bytes, bytes]]:
        restarts = int.from_bytes(block[-4:], "little")
        limit = len(block) - 4 - 4 * restarts
        pos = 0
        key = b""
        while pos < limit:
            shared, pos = SnappyDecoder.read_varint(block, pos)
            unshared, pos = SnappyDecoder.read_varint(block, pos)
            value_len, pos = SnappyDecoder.read_varint(block, pos)
            key = key[:shared] + block[pos : pos + unshared]
            pos += unshared
            yield key, block[pos : pos + value_len]
            pos += value_len

    @classmethod
    def read_table_entries(
        cls, data: bytes, prefix: bytes
    ) -> Iterator[tuple[int, bytes, bytes | None]]:
        """Yield entries from a LevelDB table whose keys may start with prefix."""
        if len(data) < 48 or data[-8:] != cls.TABLE_MAGIC:
            return
        footer = data[-48:]
        _, pos = SnappyDecoder.read_varint(footer, 0)
        _, pos = SnappyDecoder.read_varint(footer, pos)
        index = cls._read_block(data, footer[pos:])
        upper_bound = prefix + b"0"
        previous = b""
        for separator, handle in cls._block_entries(index):
            block_max = separator[:-8]
            if block_max >= prefix and previous < upper_bound:
                for internal_key, value in cls._block_entries(cls._read_block(data, handle)):
                    if len(internal_key) < 8:
                        continue
                    tag = int.from_bytes(internal_key[-8:], "little")
                    yield tag >> 8, internal_key[:-8], value if tag & 0xFF == 1 else None
            previous = block_max


snappy_decompress = SnappyDecoder.decompress
