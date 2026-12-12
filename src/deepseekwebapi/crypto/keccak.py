"""Keccak hashing for DeepSeekHashV1."""

from __future__ import annotations

_M64 = (1 << 64) - 1

_KECCAK_RC = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)


class SliceConstants:
    """Masks and round constants replicated into every 64-bit slot of an n-slot int."""

    __slots__ = ("lmask", "n", "rcs", "rep", "rmask")

    def __init__(self, n: int) -> None:
        self.n = n
        self.rep = int.from_bytes(b"\x01\x00\x00\x00\x00\x00\x00\x00" * n, "little")
        self.lmask = [0] + [((_M64 << k) & _M64) * self.rep for k in range(1, 64)]
        self.rmask = [0] + [((1 << k) - 1) * self.rep for k in range(1, 64)]
        self.rcs = [rc * self.rep for rc in _KECCAK_RC[1:]]


class KeccakHasher:
    """Scalar and bit-sliced Keccak-p[1600] SHA3-256 / DeepSeekHashV1 implementation."""

    RATE = 136
    ROT = (
        0,
        1,
        62,
        28,
        27,
        36,
        44,
        6,
        55,
        20,
        3,
        10,
        43,
        25,
        39,
        41,
        45,
        15,
        21,
        8,
        18,
        2,
        61,
        56,
        14,
    )
    PI = tuple((i // 5) + 5 * ((2 * (i % 5) + 3 * (i // 5)) % 5) for i in range(25))

    def __init__(self) -> None:
        self._slice_cache: dict[int, SliceConstants] = {}

    def slice_consts(self, n: int) -> SliceConstants:
        """Return cached bit-slice constants for n parallel 64-bit lanes."""
        consts = self._slice_cache.get(n)
        if consts is None:
            consts = SliceConstants(n)
            self._slice_cache[n] = consts
        return consts

    @classmethod
    def permute_scalar(cls, lanes: list[int], rounds: int = 23) -> list[int]:
        """Run scalar KECCAK-p[1600, rounds] over 25 64-bit lanes."""
        a = list(lanes)
        for rnd in range(24 - rounds, 24):
            c = [a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20] for x in range(5)]
            d = [
                c[(x + 4) % 5] ^ (((c[(x + 1) % 5] << 1) | (c[(x + 1) % 5] >> 63)) & _M64)
                for x in range(5)
            ]
            b = [0] * 25
            for i in range(25):
                v = a[i] ^ d[i % 5]
                n = cls.ROT[i]
                b[cls.PI[i]] = (((v << n) | (v >> (64 - n))) & _M64) if n else v
            a = [
                b[i] ^ (~b[5 * (i // 5) + (i + 1) % 5] & b[5 * (i // 5) + (i + 2) % 5])
                for i in range(25)
            ]
            a[0] ^= _KECCAK_RC[rnd]
        return a

    @classmethod
    def absorb_block(cls, lanes: list[int], block: bytes, rounds: int = 23) -> list[int]:
        """Absorb one rate-sized block into state lanes and permute."""
        state = list(lanes)
        for i in range(cls.RATE // 8):
            state[i] ^= int.from_bytes(block[8 * i : 8 * i + 8], "little")
        return cls.permute_scalar(state, rounds)

    @classmethod
    def sha3_256(cls, data: bytes, rounds: int = 23) -> bytes:
        """Compute SHA3-256 digest with configurable Keccak round count."""
        padded = bytearray(data)
        padded.append(0x06)
        padded.extend(b"\x00" * ((-len(padded)) % cls.RATE))
        padded[-1] ^= 0x80
        lanes = [0] * 25
        for offset in range(0, len(padded), cls.RATE):
            lanes = cls.absorb_block(lanes, bytes(padded[offset : offset + cls.RATE]), rounds)
        return b"".join(lane.to_bytes(8, "little") for lane in lanes[:4])

    @classmethod
    def deepseek_hash_v1(cls, data: bytes) -> str:
        """Return the 64-character hex digest for DeepSeekHashV1 (23 rounds)."""
        return cls.sha3_256(data, 23).hex()

    @staticmethod
    def permute_sliced(st: list[int], k: SliceConstants) -> list[int]:
        """Run bit-sliced KECCAK-p[1600, 23] across n parallel lanes."""
        (
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
            a12,
            a13,
            a14,
            a15,
            a16,
            a17,
            a18,
            a19,
            a20,
            a21,
            a22,
            a23,
            a24,
        ) = st
        lmask = k.lmask
        rmask = k.rmask
        l1 = lmask[1]
        r1 = rmask[1]
        for rc in k.rcs:
            c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20
            c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21
            c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22
            c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23
            c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24
            d0 = c4 ^ (((c1 << 1) & l1) | ((c1 >> 63) & r1))
            d1 = c0 ^ (((c2 << 1) & l1) | ((c2 >> 63) & r1))
            d2 = c1 ^ (((c3 << 1) & l1) | ((c3 >> 63) & r1))
            d3 = c2 ^ (((c4 << 1) & l1) | ((c4 >> 63) & r1))
            d4 = c3 ^ (((c0 << 1) & l1) | ((c0 >> 63) & r1))
            b0 = a0 ^ d0
            v = a1 ^ d1
            b10 = ((v << 1) & lmask[1]) | ((v >> 63) & rmask[1])
            v = a2 ^ d2
            b20 = ((v << 62) & lmask[62]) | ((v >> 2) & rmask[62])
            v = a3 ^ d3
            b5 = ((v << 28) & lmask[28]) | ((v >> 36) & rmask[28])
            v = a4 ^ d4
            b15 = ((v << 27) & lmask[27]) | ((v >> 37) & rmask[27])
            v = a5 ^ d0
            b16 = ((v << 36) & lmask[36]) | ((v >> 28) & rmask[36])
            v = a6 ^ d1
            b1 = ((v << 44) & lmask[44]) | ((v >> 20) & rmask[44])
            v = a7 ^ d2
            b11 = ((v << 6) & lmask[6]) | ((v >> 58) & rmask[6])
            v = a8 ^ d3
            b21 = ((v << 55) & lmask[55]) | ((v >> 9) & rmask[55])
            v = a9 ^ d4
            b6 = ((v << 20) & lmask[20]) | ((v >> 44) & rmask[20])
            v = a10 ^ d0
            b7 = ((v << 3) & lmask[3]) | ((v >> 61) & rmask[3])
            v = a11 ^ d1
            b17 = ((v << 10) & lmask[10]) | ((v >> 54) & rmask[10])
            v = a12 ^ d2
            b2 = ((v << 43) & lmask[43]) | ((v >> 21) & rmask[43])
            v = a13 ^ d3
            b12 = ((v << 25) & lmask[25]) | ((v >> 39) & rmask[25])
            v = a14 ^ d4
            b22 = ((v << 39) & lmask[39]) | ((v >> 25) & rmask[39])
            v = a15 ^ d0
            b23 = ((v << 41) & lmask[41]) | ((v >> 23) & rmask[41])
            v = a16 ^ d1
            b8 = ((v << 45) & lmask[45]) | ((v >> 19) & rmask[45])
            v = a17 ^ d2
            b18 = ((v << 15) & lmask[15]) | ((v >> 49) & rmask[15])
            v = a18 ^ d3
            b3 = ((v << 21) & lmask[21]) | ((v >> 43) & rmask[21])
            v = a19 ^ d4
            b13 = ((v << 8) & lmask[8]) | ((v >> 56) & rmask[8])
            v = a20 ^ d0
            b14 = ((v << 18) & lmask[18]) | ((v >> 46) & rmask[18])
            v = a21 ^ d1
            b24 = ((v << 2) & lmask[2]) | ((v >> 62) & rmask[2])
            v = a22 ^ d2
            b9 = ((v << 61) & lmask[61]) | ((v >> 3) & rmask[61])
            v = a23 ^ d3
            b19 = ((v << 56) & lmask[56]) | ((v >> 8) & rmask[56])
            v = a24 ^ d4
            b4 = ((v << 14) & lmask[14]) | ((v >> 50) & rmask[14])
            a0 = b0 ^ ((b1 | b2) ^ b1)
            a1 = b1 ^ ((b2 | b3) ^ b2)
            a2 = b2 ^ ((b3 | b4) ^ b3)
            a3 = b3 ^ ((b4 | b0) ^ b4)
            a4 = b4 ^ ((b0 | b1) ^ b0)
            a5 = b5 ^ ((b6 | b7) ^ b6)
            a6 = b6 ^ ((b7 | b8) ^ b7)
            a7 = b7 ^ ((b8 | b9) ^ b8)
            a8 = b8 ^ ((b9 | b5) ^ b9)
            a9 = b9 ^ ((b5 | b6) ^ b5)
            a10 = b10 ^ ((b11 | b12) ^ b11)
            a11 = b11 ^ ((b12 | b13) ^ b12)
            a12 = b12 ^ ((b13 | b14) ^ b13)
            a13 = b13 ^ ((b14 | b10) ^ b14)
            a14 = b14 ^ ((b10 | b11) ^ b10)
            a15 = b15 ^ ((b16 | b17) ^ b16)
            a16 = b16 ^ ((b17 | b18) ^ b17)
            a17 = b17 ^ ((b18 | b19) ^ b18)
            a18 = b18 ^ ((b19 | b15) ^ b19)
            a19 = b19 ^ ((b15 | b16) ^ b15)
            a20 = b20 ^ ((b21 | b22) ^ b21)
            a21 = b21 ^ ((b22 | b23) ^ b22)
            a22 = b22 ^ ((b23 | b24) ^ b23)
            a23 = b23 ^ ((b24 | b20) ^ b24)
            a24 = b24 ^ ((b20 | b21) ^ b20)
            a0 ^= rc
        return [
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
            a12,
            a13,
            a14,
            a15,
            a16,
            a17,
            a18,
            a19,
            a20,
            a21,
            a22,
            a23,
            a24,
        ]


keccak_sha3_256 = KeccakHasher.sha3_256
deepseek_hash_v1 = KeccakHasher.deepseek_hash_v1
