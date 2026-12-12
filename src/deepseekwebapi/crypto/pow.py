"""DeepSeekHashV1 proof-of-work solver."""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Mapping

from ..core.errors import PowError
from .keccak import KeccakHasher

POW_ALGORITHM = "DeepSeekHashV1"
POW_MAX_DIFFICULTY = 2_000_000


class DeepSeekPowSolver:
    """Bit-sliced solver for DeepSeekHashV1 proof-of-work challenges."""

    ALGORITHM = POW_ALGORITHM
    MAX_DIFFICULTY = POW_MAX_DIFFICULTY
    BATCH_SIZE = 1024
    _CHALLENGE_RE = re.compile(r"[0-9a-fA-F]{64}")

    def __init__(self, hasher: KeccakHasher | None = None) -> None:
        self._hasher = hasher or KeccakHasher()

    def solve(
        self,
        challenge: object,
        salt: object,
        expire_at: object,
        difficulty: object,
        time_budget: float = 30.0,
    ) -> int:
        """Find nonce n in [0, difficulty) matching DeepSeekHashV1(f'{salt}_{expire_at}_{n}')."""
        ch_str, salt_str, diff_int = self._validate_inputs(challenge, salt, expire_at, difficulty)
        target = bytes.fromhex(ch_str)
        target0 = int.from_bytes(target[:8], "little")
        prefix = f"{salt_str}_{expire_at}_".encode()
        deadline = time.monotonic() + time_budget

        rate = self._hasher.RATE
        base = [0] * 25
        full = len(prefix) - len(prefix) % rate
        for offset in range(0, full, rate):
            base = self._hasher.absorb_block(base, prefix[offset : offset + rate])
        tail = prefix[full:]
        tail_len = len(tail)

        digits = 1
        while True:
            lo = 0 if digits == 1 else 10 ** (digits - 1)
            hi = min(10**digits, diff_int)
            if lo >= hi:
                return -1
            if tail_len + digits + 1 > rate:
                nonce = self._solve_scalar(prefix, target, lo, hi, deadline)
                if nonce >= 0:
                    return nonce
                digits += 1
                continue
            nonce = self._solve_sliced_digit_range(
                prefix, target, target0, base, tail, digits, lo, hi, deadline
            )
            if nonce >= 0:
                return nonce
            digits += 1

    def _validate_inputs(
        self,
        challenge: object,
        salt: object,
        expire_at: object,
        difficulty: object,
    ) -> tuple[str, str, int]:
        if not isinstance(challenge, str) or not self._CHALLENGE_RE.fullmatch(challenge):
            raise PowError("DeepSeek PoW challenge must be a 64-character hex digest")
        if not isinstance(salt, str) or not 0 < len(salt) <= 1024:
            raise PowError("DeepSeek PoW salt must contain 1-1024 characters")
        if isinstance(expire_at, bool) or not isinstance(expire_at, int) or expire_at < 0:
            raise PowError("DeepSeek PoW expiry must be a non-negative integer")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int):
            raise PowError("DeepSeek PoW difficulty must be an integer")
        if not 1 <= difficulty <= self.MAX_DIFFICULTY:
            raise PowError(f"DeepSeek PoW difficulty must be between 1 and {self.MAX_DIFFICULTY}")
        return challenge, salt, difficulty

    def _solve_scalar(self, prefix: bytes, target: bytes, lo: int, hi: int, deadline: float) -> int:
        for nonce in range(lo, hi):
            if nonce % 4096 == 0 and time.monotonic() > deadline:
                raise PowError("DeepSeek PoW took too long")
            if self._hasher.sha3_256(prefix + str(nonce).encode("ascii")) == target:
                return nonce
        return -1

    def _solve_sliced_digit_range(
        self,
        prefix: bytes,
        target: bytes,
        target0: int,
        base: list[int],
        tail: bytes,
        digits: int,
        lo: int,
        hi: int,
        deadline: float,
    ) -> int:
        rate = self._hasher.RATE
        tail_len = len(tail)
        block = bytearray(rate)
        block[:tail_len] = tail
        block[tail_len + digits] ^= 0x06
        block[rate - 1] ^= 0x80
        lanes = [
            base[i] ^ int.from_bytes(block[8 * i : 8 * i + 8], "little")
            if i < rate // 8
            else base[i]
            for i in range(25)
        ]
        digit_lanes = sorted({(tail_len + j) // 8 for j in range(digits)})

        for start in range(lo, hi, self.BATCH_SIZE):
            if time.monotonic() > deadline:
                raise PowError("DeepSeek PoW took too long")
            n = min(self.BATCH_SIZE, hi - start)
            consts = self._hasher.slice_consts(n)
            state = [v * consts.rep for v in lanes]
            text = "".join(map(str, range(start, start + n))).encode("ascii")
            for lane in digit_lanes:
                buf = bytearray(8 * n)
                for j in range(digits):
                    pos = tail_len + j
                    if pos // 8 == lane:
                        buf[pos % 8 :: 8] = text[j::digits]
                state[lane] ^= int.from_bytes(buf, "little")
            first_lane = self._hasher.permute_sliced(state, consts)[0] ^ (target0 * consts.rep)
            words = memoryview(first_lane.to_bytes(8 * n, "little")).cast("Q").tolist()
            idx = -1
            while True:
                try:
                    idx = words.index(0, idx + 1)
                except ValueError:
                    break
                nonce = start + idx
                if self._hasher.sha3_256(prefix + str(nonce).encode("ascii")) == target:
                    return nonce
        return -1

    @staticmethod
    def build_response_header(
        challenge: Mapping[str, object],
        answer: int,
        target_path: str,
    ) -> str:
        """Encode the X-Ds-Pow-Response header payload as base64 JSON."""
        payload = {
            "algorithm": challenge.get("algorithm"),
            "challenge": challenge.get("challenge"),
            "salt": challenge.get("salt"),
            "answer": answer,
            "signature": challenge.get("signature"),
            "target_path": challenge.get("target_path") or target_path,
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return base64.b64encode(raw).decode("ascii")


_default_solver = DeepSeekPowSolver()
solve_deepseek_pow = _default_solver.solve
pow_response_header = DeepSeekPowSolver.build_response_header
