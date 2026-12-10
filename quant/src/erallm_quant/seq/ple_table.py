"""Q4PLES1 binary PLE table reader (`ple_table.bin`) and pure-numpy `trellis-w15` row decoder."""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import (
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_U32,
    Q4PLES1_HEADER_BYTES,
    Q4PLES1_HEADER_FMT,
    Q4PLES1_MAGIC,
    Q4PLES1_VERSION,
    RATE_N_HI,
    RATE_N_LO,
    WINDOW_BITS,
    Q4Ples1Header,
    parse_q4ples1_header,
)
from erallm_quant import capture, trellis
from erallm_quant.config import check_read_path

PLE_N_HEADS = capture.PLE_HEADS  # 16
PLE_HEAD_DIM = capture.PLE_ROW_DIM  # 128
PLE_BIN_MAGIC = Q4PLES1_MAGIC
PLE_BIN_VERSION = Q4PLES1_VERSION
PLE_BIN_HEADER_FMT = Q4PLES1_HEADER_FMT
PLE_BIN_HEADER_BYTES = Q4PLES1_HEADER_BYTES  # 64 B
PLE_SHARED_META_BYTES = (
    PLE_N_HEADS * 8 + PLE_N_HEADS * PLE_HEAD_DIM + PLE_N_HEADS * 4 + PLE_N_HEADS * 8
)  # 2,368 B
PLE_CODES_BASE_OFFSET = PLE_BIN_HEADER_BYTES + PLE_SHARED_META_BYTES  # 2,432 B

PLE_HEAD_VOCAB_SIZES: tuple[int, ...] = (
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
)
PLE_HEAD_OFFSETS: tuple[int, ...] = tuple(
    int(x) for x in np.cumsum((0, *PLE_HEAD_VOCAB_SIZES[:-1]))
)


def fp8_e4m3fn_u8_to_f32_np(u8: np.ndarray) -> np.ndarray:
    """Pure-NumPy exact OCP FP8 E4M3FN decode (0-torch)."""
    u = np.asarray(u8, dtype=np.uint32)
    sgn = (u & np.uint32(0x80)) << np.uint32(24)
    exp = (u >> np.uint32(3)) & np.uint32(0xF)
    man = u & np.uint32(7)
    is_sub = exp == 0
    is_nan = (exp == 15) & (man == 7)
    norm_bits = sgn | ((exp + np.uint32(120)) << np.uint32(23)) | (man << np.uint32(20))
    norm_val = norm_bits.view(np.float32)
    sub_val = man.astype(np.float32) * np.float32(1.0 / 512.0)
    sub_val = np.where((u & np.uint32(0x80)) != 0, -sub_val, sub_val)
    out = np.where(is_sub, sub_val, norm_val)
    return np.where(is_nan, np.float32(0.0), out)


def decode_fp8_mean_vec(
    u8: np.ndarray,
    scale_f32: float | np.float32,
    torch_mod: Any | None = None,
) -> np.ndarray:
    """Bit-exact decode of stored per-head FP8 E4M3FN mean vector -> float64 [D]."""
    sc = float(np.float32(scale_f32))
    arr = np.ascontiguousarray(u8, dtype=np.uint8)
    if sc == 0.0:
        return np.zeros(arr.size, dtype=np.float64)
    if torch_mod is not None:
        f32 = torch_mod.from_numpy(arr.copy()).view(torch_mod.float8_e4m3fn).float().numpy() * sc
    else:
        f32 = fp8_e4m3fn_u8_to_f32_np(arr) * np.float32(sc)
    return f32.astype(np.float64)


def dequant_log_uniform_scale_8b(
    scale_u8: np.ndarray,
    lo_f32: np.float32,
    step_f32: np.float32,
) -> np.ndarray:
    """Hardware-faithful 8-bit log-uniform scale decode via FP64 exp rounded to FP32 -> float64."""
    lo = np.float32(lo_f32)
    step = np.float32(step_f32)
    exps_f32 = lo + np.arange(256, dtype=np.float32) * step
    lut_f64 = np.exp(exps_f32.astype(np.float64)).astype(np.float32).astype(np.float64)
    return lut_f64[np.asarray(scale_u8, dtype=np.uint8)]


def make_fresh(total_bits: int, T: int = PLE_HEAD_DIM) -> np.ndarray:
    ends = np.array([((t + 1) * int(total_bits)) // int(T) for t in range(int(T))], dtype=np.int32)
    starts = np.concatenate([[0], ends[:-1]])
    fr = np.ascontiguousarray(ends - starts, dtype=np.int32)
    if int(fr.sum()) != int(total_bits):
        raise AssertionError(f"fresh bit sum {int(fr.sum())} != {total_bits}")
    return fr


def trellis_w15_pair_for_bpp(code_bpp: float) -> tuple[int, int, int]:
    nw = round(float(code_bpp) * 16.0)
    nw = max(RATE_N_LO, min(RATE_N_HI, (nw // 2) * 2))
    mult, mask = trellis.trellis_w15_pair_strict(nw)
    return nw, int(mult), int(mask)


def build_trellis_w15_lut_f32(code_bpp: float) -> tuple[np.ndarray, int, int, int]:
    """Unit-variance float32 [32768] `trellis-w15` LUT for the quantized PLE codec."""
    nw, mult, mask = trellis_w15_pair_for_bpp(code_bpp)
    vals = trellis.trellis_w15_lut_raw(nw)
    vals = vals / math.sqrt(float(np.mean(vals**2)))
    return vals.astype(np.float32), nw, mult, mask


def unpack_bytes_to_states(
    packed: np.ndarray, fresh: np.ndarray, L: int = WINDOW_BITS
) -> np.ndarray:
    """Unpack MSB-first bitstream [N, code_bytes] uint8 -> tail-biting states [N, T] int32."""
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    fr = np.asarray(fresh, dtype=np.int32)
    T = int(fr.size)
    code_bits = int(fr.sum())
    if p.ndim != 2 or p.shape[1] * 8 != code_bits:
        raise AssertionError(f"packed shape {p.shape} incompatible with code_bits={code_bits}")
    N = int(p.shape[0])
    if N == 0:
        return np.zeros((0, T), dtype=np.int32)
    bits = np.unpackbits(p, axis=1, bitorder="big")
    ends = np.cumsum(fr, dtype=np.int32)
    win_idx = (ends[:, None] - int(L) + np.arange(int(L), dtype=np.int32)[None, :]) % code_bits
    shifts = (int(L) - 1 - np.arange(int(L), dtype=np.int32))[None, None, :]
    win_bits = bits[:, win_idx].astype(np.int32)
    return np.asarray(np.sum(win_bits << shifts, axis=2, dtype=np.int32), dtype=np.int32)


def decode_q4ples1_rows(
    packed_codes: np.ndarray,
    scale_u8: np.ndarray,
    lut_f32: np.ndarray,
    fresh: np.ndarray,
    mu_f64: np.ndarray,
    lo_f32: np.float32,
    step_f32: np.float32,
    L: int = WINDOW_BITS,
) -> np.ndarray:
    """Deterministic bit-exact decode of packed `Q4PLES1` (`trellis-w15`) rows -> BF16 uint16 [N, D]."""
    N = int(packed_codes.shape[0])
    d_row = int(fresh.size)
    if N == 0:
        return np.zeros((0, d_row), dtype=np.uint16)
    states = unpack_bytes_to_states(packed_codes, fresh, L=L)
    q = lut_f32.astype(np.float64)[states]
    q_unit = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    alpha_q = dequant_log_uniform_scale_8b(scale_u8, lo_f32, step_f32)
    rec = mu_f64[None, :] + alpha_q[:, None] * q_unit
    return capture.f32_to_bf16_u16(rec.astype(np.float32))


def _validate_q4ples1_header64(raw_hdr: bytes) -> Q4Ples1Header:
    """Validate the 64-byte Q4PLES1 header before reading variable-sized metadata."""
    hdr = parse_q4ples1_header(raw_hdr)
    if (
        hdr.version != PLE_BIN_VERSION
        or hdr.n_heads <= 0
        or hdr.head_dim <= 0
        or hdr.window_l != WINDOW_BITS
        or hdr.scale_bits != 8
    ):
        raise ValueError(
            f"unsupported header params: v={hdr.version} H={hdr.n_heads} "
            f"D={hdr.head_dim} L={hdr.window_l} sb={hdr.scale_bits}"
        )
    if hdr.code_bits <= 0 or hdr.code_bits % 8 != 0 or hdr.code_bytes != hdr.code_bits // 8:
        raise ValueError(
            f"invalid code_bits/code_bytes: code_bits={hdr.code_bits} code_bytes={hdr.code_bytes}"
        )
    if hdr.digest_u32 != CODEBOOK_DIGEST_U32:
        raise ValueError(
            f"trellis-w15 digest mismatch: {hdr.digest_u32:08x} != {CODEBOOK_DIGEST_PREFIX}"
        )
    meta_bytes = hdr.n_heads * (8 + hdr.head_dim + 4 + 8)
    expect_codes_off = PLE_BIN_HEADER_BYTES + meta_bytes
    expect_scales_off = expect_codes_off + hdr.total_rows * hdr.code_bytes
    if hdr.codes_offset != expect_codes_off or hdr.scales_offset != expect_scales_off:
        raise ValueError(
            f"offset mismatch: codes={hdr.codes_offset} (expect {expect_codes_off}) "
            f"scales={hdr.scales_offset} (expect {expect_scales_off}) "
            f"rows={hdr.total_rows} cb={hdr.code_bytes}"
        )
    return hdr


def unpack_ple_bin_header(raw_prefix: bytes, torch_mod: Any | None = None) -> dict[str, Any]:
    """Parse and verify the header + shared metadata prefix of `ple_table.bin` (`Q4PLES1`)."""
    hdr = _validate_q4ples1_header64(raw_prefix)
    n_heads = hdr.n_heads
    head_dim = hdr.head_dim
    codes_offset = hdr.codes_offset
    if len(raw_prefix) < codes_offset:
        raise ValueError(f"truncated ple_table.bin metadata: {len(raw_prefix)} < {codes_offset}")

    meta = raw_prefix[PLE_BIN_HEADER_BYTES:codes_offset]
    crc_got = zlib.crc32(meta) & 0xFFFFFFFF
    if crc_got != hdr.meta_crc32:
        raise ValueError(
            f"metadata CRC32 mismatch: got={crc_got:08x} expected={hdr.meta_crc32:08x}"
        )

    off = 0
    trellis_pairs = (
        np.frombuffer(meta[off : off + n_heads * 8], dtype="<u4").reshape(n_heads, 2).copy()
    )
    off += n_heads * 8
    mu_fp8_u8 = (
        np.frombuffer(meta[off : off + n_heads * head_dim], dtype=np.uint8)
        .reshape(n_heads, head_dim)
        .copy()
    )
    off += n_heads * head_dim
    mu_scale_f32 = np.frombuffer(meta[off : off + n_heads * 4], dtype="<f4").reshape(n_heads).copy()
    off += n_heads * 4
    lo_st = np.frombuffer(meta[off : off + n_heads * 8], dtype="<f4").reshape(n_heads, 2).copy()
    scale_lo_f32 = lo_st[:, 0].copy()
    scale_step_f32 = lo_st[:, 1].copy()

    mu_f64 = np.stack(
        [decode_fp8_mean_vec(mu_fp8_u8[j], mu_scale_f32[j], torch_mod) for j in range(n_heads)],
        axis=0,
    )
    return {
        "version": hdr.version,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "L": hdr.window_l,
        "code_bits": hdr.code_bits,
        "code_bytes": hdr.code_bytes,
        "scale_bits": hdr.scale_bits,
        "flags": hdr.flags,
        "total_rows": hdr.total_rows,
        "codes_offset": codes_offset,
        "scales_offset": hdr.scales_offset,
        "trellis_digest": f"{hdr.digest_u32:08x}",
        "trellis_pairs": trellis_pairs,
        "mu_fp8_u8": mu_fp8_u8,
        "mu_scale_f32": mu_scale_f32,
        "mu_f64": mu_f64,
        "scale_lo_f32": scale_lo_f32,
        "scale_step_f32": scale_step_f32,
        "expected_file_bytes": int(hdr.scales_offset + hdr.total_rows),
    }


class Q4Ples1Table:
    """O(1) mmap reader for `ple_table.bin` (`Q4PLES1`) with read-root checks."""

    def __init__(
        self,
        bin_path: str | Path,
        json_path: str | Path | None = None,
        torch_mod: Any | None = None,
        *,
        head_sizes: Sequence[int] | None = None,
        head_offsets: Sequence[int] | None = None,
        allowed_read_roots: Iterable[str | Path] = (),
    ) -> None:
        roots = tuple(allowed_read_roots)
        self.bin_path = check_read_path(bin_path, roots, "ple_table.bin")
        fsize = int(self.bin_path.stat().st_size)
        with open(self.bin_path, "rb") as fh:
            hdr64 = fh.read(PLE_BIN_HEADER_BYTES)
            hdr_parsed = _validate_q4ples1_header64(hdr64)
            expected_bytes = int(hdr_parsed.scales_offset + hdr_parsed.total_rows)
            if fsize != expected_bytes:
                raise ValueError(f"file size mismatch: {fsize} != {expected_bytes}")
            rest = fh.read(hdr_parsed.codes_offset - PLE_BIN_HEADER_BYTES)
        self.hdr = unpack_ple_bin_header(hdr64 + rest, torch_mod=torch_mod)
        self.total_rows = int(self.hdr["total_rows"])
        self.head_dim = int(self.hdr["head_dim"])
        self.code_bits = int(self.hdr["code_bits"])
        self.code_bytes = int(self.hdr["code_bytes"])
        self.fresh = make_fresh(self.code_bits, self.head_dim)
        self.lut_f32, _, mult, mask = build_trellis_w15_lut_f32(
            self.code_bits / float(self.head_dim)
        )
        if (
            int(self.hdr["trellis_pairs"][0, 0]) != mult
            or int(self.hdr["trellis_pairs"][0, 1]) != mask
        ):
            raise AssertionError("ple_table.bin trellis-w15 pair mismatch")

        if head_sizes is not None and head_offsets is not None:
            self.head_sizes = tuple(int(x) for x in head_sizes)
            self.head_offsets = tuple(int(x) for x in head_offsets)
        elif json_path is not None and Path(json_path).exists():
            jp_real = check_read_path(json_path, roots, "ple_table.json")
            jm = json.loads(jp_real.read_text(encoding="utf-8"))
            self.head_sizes = tuple(int(x) for x in jm["head_vocab_sizes"])
            self.head_offsets = tuple(int(x) for x in jm["head_offsets"])
        else:
            self.head_sizes = PLE_HEAD_VOCAB_SIZES
            self.head_offsets = PLE_HEAD_OFFSETS

        self.codes_mm = np.memmap(
            self.bin_path,
            dtype=np.uint8,
            mode="r",
            offset=self.hdr["codes_offset"],
            shape=(self.total_rows, self.code_bytes),
        )
        self.scales_mm = np.memmap(
            self.bin_path,
            dtype=np.uint8,
            mode="r",
            offset=self.hdr["scales_offset"],
            shape=(self.total_rows,),
        )

    def lookup_head(self, head_j: int, local_indices: np.ndarray) -> np.ndarray:
        """O(1) decode for local row indices in head `head_j` -> BF16 uint16 [N, head_dim]."""
        loc = np.asarray(local_indices, dtype=np.int64).ravel()
        if loc.size == 0:
            return np.zeros((0, self.head_dim), dtype=np.uint16)
        if int(loc.min()) < 0 or int(loc.max()) >= self.head_sizes[head_j]:
            raise IndexError(f"head {head_j} local_idx out of range [0, {self.head_sizes[head_j]})")
        g_idx = self.head_offsets[head_j] + loc
        if int(g_idx.max()) >= self.total_rows:
            raise IndexError(
                f"global_idx {int(g_idx.max())} >= exported total_rows {self.total_rows}"
            )
        pk = np.array(self.codes_mm[g_idx], dtype=np.uint8, copy=True)
        sc = np.array(self.scales_mm[g_idx], dtype=np.uint8, copy=True)
        return decode_q4ples1_rows(
            pk,
            sc,
            self.lut_f32,
            self.fresh,
            self.hdr["mu_f64"][head_j],
            self.hdr["scale_lo_f32"][head_j],
            self.hdr["scale_step_f32"][head_j],
            L=WINDOW_BITS,
        )

    def close(self) -> None:
        if hasattr(self, "codes_mm"):
            del self.codes_mm
        if hasattr(self, "scales_mm"):
            del self.scales_mm
