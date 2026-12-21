"""`Q4PLES1` auxiliary container descriptor, safe path check, and fail-closed binary verifier."""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from erallm_format._trellis_w15_table import (
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_SHA256,
    CODEBOOK_DIGEST_U32,
    CODEC_ID,
    RATE_N_LO,
    TRELLIS_W15_TABLE,
    WINDOW_BITS,
)

CONTAINER_Q4PLES1 = "Q4PLES1"
Q4PLES1_MAGIC = b"Q4PLES1\0"
Q4PLES1_VERSION = 1
Q4PLES1_HEADER_FMT = "<8sHHHHHHHHQQQIIII"
Q4PLES1_HEADER_BYTES = struct.calcsize(Q4PLES1_HEADER_FMT)
Q4PLES1_N_HEADS = 16
Q4PLES1_HEAD_DIM = 128
Q4PLES1_SCALE_BITS = 8

Q4PLES1_FLAG_MEAN_FP8 = 1
Q4PLES1_FLAG_VALIN_UNIT_NORM = 2
Q4PLES1_FLAG_UNIFORM_F = 4

_U16_MAX = (1 << 16) - 1
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_VALID_TRELLIS_PAIRS = frozenset(TRELLIS_W15_TABLE)


def _verify_builtin_trellis_w15_digest() -> str:
    buf = "".join(
        f"{RATE_N_LO + 2 * i},{mult:08x},{mask:08x}\n"
        for i, (mult, mask) in enumerate(TRELLIS_W15_TABLE)
    )
    got = hashlib.sha256(buf.encode("ascii")).hexdigest()
    if got != CODEBOOK_DIGEST_SHA256 or not got.startswith(CODEBOOK_DIGEST_PREFIX):
        raise ValueError(f"trellis-w15 digest mismatch: {got} != {CODEBOOK_DIGEST_SHA256}")
    return got


def _check_uint(val: object, label: str, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    if val < 0 or val > max_val:
        raise ValueError(f"{label} out of unsigned range 0..={max_val}: {val}")
    return val


@dataclass(frozen=True)
class AuxContainerSpec:
    """Descriptor for an auxiliary binary container (such as a `Q4PLES1` PLE table)."""

    container: str
    version: int
    file: str
    codec: str
    codebook_digest: str
    code_bits: int
    scale_bits: int
    total_rows: int
    n_heads: int
    head_dim: int
    sha256: str | None = None


@dataclass(frozen=True)
class Q4Ples1Header:
    """Parsed 64-byte binary header of a validated `Q4PLES1` container."""

    version: int
    n_heads: int
    head_dim: int
    window_l: int
    code_bits: int
    code_bytes: int
    scale_bits: int
    flags: int
    total_rows: int
    codes_offset: int
    scales_offset: int
    digest_u32: int
    meta_crc32: int


def is_valid_sha256_hex(value: str) -> bool:
    """Return True if `value` is a 64-character lowercase hexadecimal SHA-256 string."""
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using constant-memory streaming reads."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def validate_safe_relative_file(directory: Path, rel: str, label: str) -> Path:
    """Validate that `rel` is a safe, symlink-free relative file inside `directory`."""
    if not isinstance(rel, str) or not rel or "\0" in rel or "\\" in rel:
        raise ValueError(f"{label}: {rel!r} must be a safe relative filename")
    if Path(rel).is_absolute() or PurePosixPath(rel).is_absolute():
        raise ValueError(f"{label}: {rel!r} must be a safe relative filename")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"{label}: {rel!r} must be a safe relative filename")

    cur = directory
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"{label}: symlink forbidden in relative path {rel!r}")
        if not cur.exists():
            raise ValueError(f"{label}: missing file {rel!r}")

    if not cur.is_file():
        raise ValueError(f"{label}: {rel!r} must refer to an existing regular file")

    base_real = directory.resolve(strict=True)
    target_real = cur.resolve(strict=True)
    if not target_real.is_relative_to(base_real):
        raise ValueError(f"{label}: {rel!r} escapes checkpoint directory")
    return cur


def parse_q4ples1_header(raw: bytes) -> Q4Ples1Header:
    """Parse the 64-byte header of a `Q4PLES1` container and verify magic, version, reserved words, and `code_bits`."""
    if len(raw) < Q4PLES1_HEADER_BYTES:
        raise ValueError(f"truncated Q4PLES1 header: {len(raw)} < {Q4PLES1_HEADER_BYTES} bytes")
    (
        magic,
        version,
        n_heads,
        head_dim,
        window_l,
        code_bits,
        code_bytes,
        scale_bits,
        flags,
        total_rows,
        codes_offset,
        scales_offset,
        digest_u32,
        res1,
        meta_crc32,
        res2,
    ) = struct.unpack(Q4PLES1_HEADER_FMT, raw[:Q4PLES1_HEADER_BYTES])
    if magic != Q4PLES1_MAGIC:
        raise ValueError(f"invalid Q4PLES1 magic: expected {Q4PLES1_MAGIC!r}, got {magic!r}")
    if res1 != 0 or res2 != 0:
        raise ValueError(
            f"Q4PLES1 reserved header words must be 0, got reserved1=0x{res1:08x} reserved2=0x{res2:08x}"
        )
    if version != Q4PLES1_VERSION:
        raise ValueError(f"Q4PLES1 header version {version} != {Q4PLES1_VERSION}")
    if code_bits == 0 or code_bits % 8 != 0:
        raise ValueError(f"Q4PLES1 header code_bits {code_bits} must be a positive multiple of 8")
    return Q4Ples1Header(
        version=int(version),
        n_heads=int(n_heads),
        head_dim=int(head_dim),
        window_l=int(window_l),
        code_bits=int(code_bits),
        code_bytes=int(code_bytes),
        scale_bits=int(scale_bits),
        flags=int(flags),
        total_rows=int(total_rows),
        codes_offset=int(codes_offset),
        scales_offset=int(scales_offset),
        digest_u32=int(digest_u32),
        meta_crc32=int(meta_crc32),
    )


def _validate_q4ples1_spec(expected: AuxContainerSpec) -> None:
    if expected.container != CONTAINER_Q4PLES1:
        raise ValueError(
            f"unsupported aux container {expected.container!r} (expected {CONTAINER_Q4PLES1!r})"
        )
    if expected.codec != CODEC_ID:
        raise ValueError(f"unsupported Q4PLES1 codec {expected.codec!r} (expected {CODEC_ID!r})")
    builtin = _verify_builtin_trellis_w15_digest()
    if expected.codebook_digest != builtin:
        raise ValueError(
            f"Q4PLES1 codebook_digest mismatch: {expected.codebook_digest} != {builtin}"
        )
    version = _check_uint(expected.version, "Q4PLES1.version", _U32_MAX)
    if version != Q4PLES1_VERSION:
        raise ValueError(f"unsupported Q4PLES1 version {version} (expected {Q4PLES1_VERSION})")
    n_heads = _check_uint(expected.n_heads, "Q4PLES1.n_heads", _U16_MAX)
    head_dim = _check_uint(expected.head_dim, "Q4PLES1.head_dim", _U16_MAX)
    if n_heads != Q4PLES1_N_HEADS or head_dim != Q4PLES1_HEAD_DIM:
        raise ValueError(
            f"Q4PLES1 geometry {n_heads}x{head_dim} must be {Q4PLES1_N_HEADS}x{Q4PLES1_HEAD_DIM}"
        )
    scale_bits = _check_uint(expected.scale_bits, "Q4PLES1.scale_bits", _U16_MAX)
    if scale_bits != Q4PLES1_SCALE_BITS:
        raise ValueError(f"Q4PLES1 scale_bits {scale_bits} must equal {Q4PLES1_SCALE_BITS}")
    code_bits = _check_uint(expected.code_bits, "Q4PLES1.code_bits", _U16_MAX)
    if code_bits <= 0 or code_bits % 8 != 0:
        raise ValueError(f"Q4PLES1 code_bits {code_bits} must be a positive multiple of 8")
    total_rows = _check_uint(expected.total_rows, "Q4PLES1.total_rows", _U64_MAX)
    if total_rows <= 0:
        raise ValueError("Q4PLES1 total_rows must be positive")
    if expected.sha256 is not None and not is_valid_sha256_hex(expected.sha256):
        raise ValueError(f"Q4PLES1 sha256 {expected.sha256!r} must be 64 lowercase hex characters")


def _validate_q4ples1_metadata(meta: bytes, n_heads: int, head_dim: int) -> None:
    pairs_len = n_heads * 8
    mu_fp8_len = n_heads * head_dim
    mu_scale_off = pairs_len + mu_fp8_len
    lo_step_off = mu_scale_off + n_heads * 4

    for h in range(n_heads):
        mult, mask = struct.unpack_from("<II", meta, h * 8)
        if (mult, mask) not in _VALID_TRELLIS_PAIRS:
            raise ValueError(
                f"Q4PLES1 head {h} codebook pair (0x{mult:08x}, 0x{mask:08x}) is not in trellis-w15"
            )
        (mu_scale,) = struct.unpack_from("<f", meta, mu_scale_off + h * 4)
        if not math.isfinite(mu_scale) or mu_scale < 0.0:
            raise ValueError(f"Q4PLES1 head {h} mu_scale invalid ({mu_scale})")
        lo, step = struct.unpack_from("<ff", meta, lo_step_off + h * 8)
        if not math.isfinite(lo) or not math.isfinite(step) or step <= 0.0:
            raise ValueError(f"Q4PLES1 head {h} scale parameters invalid (lo={lo}, step={step})")


def validate_q4ples1_file(path: Path, expected: AuxContainerSpec) -> Q4Ples1Header:
    """Open and fail-closed validate an on-disk `Q4PLES1` binary against its manifest descriptor."""
    _validate_q4ples1_spec(expected)
    file_len = path.stat().st_size
    if file_len < Q4PLES1_HEADER_BYTES:
        raise ValueError(
            f"truncated Q4PLES1 file {expected.file!r}: {file_len} < {Q4PLES1_HEADER_BYTES} bytes"
        )
    with path.open("rb") as fh:
        hdr_raw = fh.read(Q4PLES1_HEADER_BYTES)
        hdr = parse_q4ples1_header(hdr_raw)

        if hdr.version != Q4PLES1_VERSION:
            raise ValueError(f"Q4PLES1 header version {hdr.version} != {Q4PLES1_VERSION}")
        if hdr.n_heads != expected.n_heads or hdr.head_dim != expected.head_dim:
            raise ValueError(
                f"Q4PLES1 header geometry {hdr.n_heads}x{hdr.head_dim} "
                f"!= manifest {expected.n_heads}x{expected.head_dim}"
            )
        if hdr.window_l != WINDOW_BITS:
            raise ValueError(f"Q4PLES1 header window_l {hdr.window_l} != {WINDOW_BITS}")
        if hdr.code_bits != expected.code_bits or hdr.code_bytes != expected.code_bits // 8:
            raise ValueError(
                f"Q4PLES1 header code_bits/code_bytes ({hdr.code_bits}/{hdr.code_bytes}) "
                f"mismatch with manifest code_bits={expected.code_bits}"
            )
        if hdr.scale_bits != expected.scale_bits:
            raise ValueError(
                f"Q4PLES1 header scale_bits {hdr.scale_bits} != manifest {expected.scale_bits}"
            )
        if hdr.total_rows != expected.total_rows:
            raise ValueError(
                f"Q4PLES1 header total_rows {hdr.total_rows} != manifest {expected.total_rows}"
            )
        if hdr.digest_u32 != CODEBOOK_DIGEST_U32:
            raise ValueError(
                f"Q4PLES1 header digest 0x{hdr.digest_u32:08x} "
                f"!= 0x{CODEBOOK_DIGEST_U32:08x} ({CODEBOOK_DIGEST_PREFIX})"
            )

        shared_meta_bytes = hdr.n_heads * (8 + hdr.head_dim + 4 + 8)
        expect_codes_off = Q4PLES1_HEADER_BYTES + shared_meta_bytes
        expect_scales_off = expect_codes_off + hdr.total_rows * hdr.code_bytes
        expect_file_len = expect_scales_off + hdr.total_rows
        if hdr.codes_offset != expect_codes_off or hdr.scales_offset != expect_scales_off:
            raise ValueError(
                f"Q4PLES1 header offsets mismatch: got codes={hdr.codes_offset} "
                f"scales={hdr.scales_offset}, expected codes={expect_codes_off} "
                f"scales={expect_scales_off}"
            )
        if file_len != expect_file_len:
            raise ValueError(f"Q4PLES1 file size {file_len} != expected {expect_file_len}")

        meta_buf = fh.read(shared_meta_bytes)
        if len(meta_buf) != shared_meta_bytes:
            raise ValueError("truncated Q4PLES1 shared metadata region")

    got_crc = zlib.crc32(meta_buf) & 0xFFFFFFFF
    if got_crc != hdr.meta_crc32:
        raise ValueError(
            f"Q4PLES1 metadata CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{hdr.meta_crc32:08x}"
        )
    _validate_q4ples1_metadata(meta_buf, hdr.n_heads, hdr.head_dim)

    if expected.sha256 is not None:
        got_sha = sha256_file(path)
        if got_sha != expected.sha256:
            raise ValueError(
                f"Q4PLES1 sha256 mismatch for {expected.file!r}: "
                f"got {got_sha}, expected {expected.sha256}"
            )
    return hdr


def pack_q4ples1_bytes(
    *,
    code_bits: int,
    total_rows: int,
    pair: tuple[int, int] = TRELLIS_W15_TABLE[24],
    flags: int = Q4PLES1_FLAG_MEAN_FP8 | Q4PLES1_FLAG_VALIN_UNIT_NORM,
) -> bytes:
    """Build a deterministic valid `Q4PLES1` binary payload (for vectors and unit tests)."""
    if code_bits <= 0 or code_bits % 8 != 0 or total_rows <= 0:
        raise ValueError(
            f"invalid Q4PLES1 geometry: code_bits={code_bits}, total_rows={total_rows}"
        )
    if pair not in _VALID_TRELLIS_PAIRS:
        raise ValueError(f"codebook pair {pair!r} not in trellis-w15")

    n_heads = Q4PLES1_N_HEADS
    head_dim = Q4PLES1_HEAD_DIM
    code_bytes = code_bits // 8
    meta = bytearray()
    for _ in range(n_heads):
        meta += struct.pack("<II", pair[0], pair[1])
    for h in range(n_heads):
        meta += bytes((h + j) & 0x3F for j in range(head_dim))
    for h in range(n_heads):
        meta += struct.pack("<f", 0.05 * (h + 1))
    for h in range(n_heads):
        meta += struct.pack("<ff", -2.0 + 0.01 * h, 0.05)

    codes_offset = Q4PLES1_HEADER_BYTES + len(meta)
    scales_offset = codes_offset + total_rows * code_bytes
    meta_crc = zlib.crc32(meta) & 0xFFFFFFFF
    hdr = struct.pack(
        Q4PLES1_HEADER_FMT,
        Q4PLES1_MAGIC,
        Q4PLES1_VERSION,
        n_heads,
        head_dim,
        WINDOW_BITS,
        code_bits,
        code_bytes,
        Q4PLES1_SCALE_BITS,
        flags,
        total_rows,
        codes_offset,
        scales_offset,
        CODEBOOK_DIGEST_U32,
        0,
        meta_crc,
        0,
    )
    codes_plane = bytes((i * 31 + 7) & 0xFF for i in range(total_rows * code_bytes))
    scales_plane = bytes((r * 13 + 3) & 0xFF for r in range(total_rows))
    return hdr + bytes(meta) + codes_plane + scales_plane
