"""Canonical `trellis-w15` codebook adapter (`erallm_format`), LUTs, tensor-core permutation, and NumPy Viterbi oracle."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from erallm_format import (
    CODEBOOK_DIGEST_PREFIX,
    CODEBOOK_DIGEST_SHA256,
    CODEBOOK_DIGEST_U32,
    CODEC_ID,
    RATE_N_HI,
    RATE_N_LO,
    TRELLIS_W15_TABLE,
    WINDOW_BITS,
    WINDOW_MASK,
    compute_trellis_w15_digest,
    trellis_w15_pair,
    verify_builtin_trellis_w15,
)
from erallm_quant import kernels
from erallm_quant._deps import require_torch

verify_builtin_trellis_w15()

TRELLIS_W15_WINDOW = WINDOW_BITS
TRELLIS_W15_MASK = WINDOW_MASK
TRELLIS_W15_N_LO = RATE_N_LO
TRELLIS_W15_N_HI = RATE_N_HI
TRELLIS_W15_N_STEP = 2
TRELLIS_W15_PAIRS: tuple[tuple[int, int], ...] = TRELLIS_W15_TABLE
TRELLIS_W15_DIGEST_SHA256 = CODEBOOK_DIGEST_SHA256
TRELLIS_W15_DIGEST = CODEBOOK_DIGEST_PREFIX
TRELLIS_W15_DIGEST_U32 = CODEBOOK_DIGEST_U32
TRELLIS_W15_CODEC_ID = CODEC_ID


def trellis_w15_table_digest_sha256(
    pairs: tuple[tuple[int, int], ...] = TRELLIS_W15_TABLE,
    n_lo: int = RATE_N_LO,
) -> str:
    return compute_trellis_w15_digest(pairs, n_lo)


RATES_ALL: tuple[int, ...] = (2, 3, 4, 5, 6)
NW_BY_K: dict[int, int] = {2: 32, 3: 48, 4: 64, 5: 80, 6: 96}


def trellis_w15_pair_strict(nw: int) -> tuple[int, int]:
    """Adapter around `erallm_format.trellis_w15_pair` that raises ValueError on invalid rates."""
    pair = trellis_w15_pair(int(nw))
    if pair is None:
        raise ValueError(
            f"trellis-w15 rate nw={nw} out of valid even range [{RATE_N_LO}, {RATE_N_HI}]"
        )
    return pair


TRELLIS_W15_ROWS: dict[int, tuple[int, int]] = {
    nw: trellis_w15_pair_strict(nw) for nw in NW_BY_K.values()
}

TILE = 16
TW = TILE * TILE  # 256
FP16_MIN_NORMAL = 2.0**-14
FP16_MAX_FINITE = 65504.0
VIT_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
VIT_BP_BYTES = 4.5e9
G_GRID: tuple[float, ...] = (0.62, 0.70, 0.78, 0.86, 0.94, 1.02, 1.10)
G_TILES = 16
POLISH_TIE_REL = 1e-4
POLISH_KAPPA_MULT = 0.2


def polish_refine_steps() -> int:
    return int(os.environ.get("W3_FAST_POLISH_REFINE", "1"))


def trellis_w15_lut_raw(nw: int) -> np.ndarray:
    """Exact FP64 decoded LUT `[32768]` for trellis-w15 (`L=15`, digest `37f72431`, FP16-exact x4096)."""
    mult, mask = trellis_w15_pair_strict(nw)
    cw = np.arange(1 << TRELLIS_W15_WINDOW, dtype=np.uint32)
    prod = (cw.astype(np.uint64) * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    masked = (prod & np.uint64(mask)).astype(np.uint32)
    lo = (masked & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (
        ((masked >> np.uint32(16)) & np.uint32(0xFFFF))
        .astype(np.uint16)
        .view(np.float16)
        .astype(np.float32)
    )
    s16 = (lo + hi).astype(np.float16).astype(np.float32) * np.float32(4096.0)
    return s16.astype(np.float16).astype(np.float64)


def tensor_core_perm() -> np.ndarray:
    """Tensor-core tile permutation: sequence position `t -> r * 16 + c` (`r = k row, c = n col`)."""
    out = np.zeros(TW, np.int64)
    for th in range(32):
        r0, c0, b = (th % 4) * 2, th // 4, th * 8
        for j, (r, c) in enumerate(
            [
                (r0, c0),
                (r0 + 1, c0),
                (r0 + 8, c0),
                (r0 + 9, c0),
                (r0, c0 + 8),
                (r0 + 1, c0 + 8),
                (r0 + 8, c0 + 8),
                (r0 + 9, c0 + 8),
            ]
        ):
            out[b + j] = r * 16 + c
    return out


PERM = tensor_core_perm()
PERM_I = np.argsort(PERM)


def _check_finite_np(arr: np.ndarray, name: str) -> None:
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values")


def _check_finite_torch(t: Any, name: str) -> None:
    torch = require_torch()
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values")


def viterbi_oracle_np(
    Y: np.ndarray,
    lut: np.ndarray,
    L: int,
    f: int,
    tb: str = "w9c",
    pin_pass: int = 128,
) -> np.ndarray:
    """Vectorized NumPy reference Viterbi (`Y [B, 256]` FP32, `lut [2^L]` FP32 -> `states [B, 256]` int64)."""
    Y = np.ascontiguousarray(Y, np.float32)
    lut = np.ascontiguousarray(lut, np.float32).reshape(-1)
    B = int(Y.shape[0])
    if (
        Y.shape != (B, TW)
        or lut.size != (1 << L)
        or not (1 <= pin_pass <= 128)
        or tb not in kernels.FV_TB_MODES
    ):
        raise ValueError(
            f"invalid viterbi_oracle_np args: Y={Y.shape}, lut={lut.shape}, L={L}, f={f}, tb={tb}, p={pin_pass}"
        )
    _check_finite_np(Y, "Y")
    _check_finite_np(lut, "lut")
    SH, NLOW, NHI, WB = L - f, 1 << (L - f), 1 << f, L - 2 * f
    lut3 = lut.reshape(NHI, 1 << WB, NHI)
    ar = np.arange(B)

    def step(M: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = (y[:, None, None, None] - lut3[None]).astype(np.float32)
        cand = M.reshape(B, NHI, 1 << WB)[:, :, :, None] + d * d
        idx = cand.argmin(axis=1)
        val = np.take_along_axis(cand, idx[:, None], axis=1)[:, 0]
        return val.reshape(B, NLOW), idx.reshape(B, NLOW).astype(np.int64)

    p, start = int(pin_pass), TW - int(pin_pass)
    bp = np.zeros((TW, B, NLOW), np.int64)
    M = np.zeros((B, NLOW), np.float32)
    nf = 2 * p - 1 if tb == "w9c" else 2 * p
    for i in range(nf):
        ri = (start + i) & 255
        M, bp[ri] = step(M, Y[:, ri])
    s0: Any = None
    if tb == "w9c":
        d = Y[:, (start + nf) & 255, None] - lut[None]
        cost = M[:, np.arange(1 << L) >> f] + d * d
        s = cost.argmin(axis=1).astype(np.int64)
        for i in range(2 * p - 1, p - 1, -1):
            lo = s >> f
            s = (bp[(start + i - 1) & 255][ar, lo] << SH) | lo
        s0, pin = s, s & (NLOW - 1)
    else:
        e = M.argmin(axis=1).astype(np.int64)
        for i in range(2 * p - 1, p - 1, -1):
            e = (bp[(start + i) & 255][ar, e] << WB) | (e >> f)
        pin = e
    M = np.full((B, NLOW), np.inf, np.float32)
    M[ar, pin] = 0.0
    for ri in range(255 if tb == "w9c" else 256):
        M, bp[ri] = step(M, Y[:, ri])
    s = s0 if tb == "w9c" else (bp[255][ar, pin] << SH) | pin
    st = np.empty((B, TW), np.int64)
    st[:, 255] = s
    for ri in range(255, 0, -1):
        lo = s >> f
        s = (bp[ri - 1][ar, lo] << SH) | lo
        st[:, ri - 1] = s
    return st


def assert_tailbiting(states: Any, L: int, f: int) -> None:
    s = np.asarray(states.detach().cpu().numpy() if hasattr(states, "detach") else states, np.int64)
    prev = np.roll(s, 1, axis=-1)
    mask = (1 << L) - 1
    ok = ((prev << f) & mask) == (s & (mask & ~((1 << f) - 1)))
    if not bool(ok.all()):
        raise AssertionError(f"tail-biting window chain broken in {int((~ok).sum())} steps")


def fma_norm_np(raw16: np.ndarray, r_hi: np.float32, r_lo: np.float32) -> np.ndarray:
    """Exact CPU emulation of `fmaf(raw, r_hi, RN32(raw * r_lo))` for FP16-register LUT planning."""
    raw = raw16.astype(np.float64)
    b = (raw * np.float64(r_lo)).astype(np.float32).astype(np.float64)
    return (raw * np.float64(r_hi) + b).astype(np.float32)


def _require_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be a positive int, got {val!r} ({type(val).__name__})")
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return iv


def _require_positive_finite_scale(c: Any, ctx: str = "LUT scale c") -> float:
    if isinstance(c, bool) or not isinstance(c, (int, float, np.number)):
        raise ValueError(f"{ctx} must be a finite number > 0, got {c!r}")
    cf = float(c)
    if not math.isfinite(cf) or cf <= 0.0:
        raise ValueError(f"{ctx} must be finite and > 0, got {c!r}")
    return cf


def plan_fp16_lut(
    lut_f32: np.ndarray,
    lut_raw: np.ndarray | None = None,
    c: float | None = None,
) -> dict[str, Any] | None:
    """Find `(raw16, r_hi, r_lo)` with `fma_norm(raw16) == lut_f32` for every state."""
    lut_f32 = np.asarray(lut_f32, np.float32).reshape(-1)
    cands: list[tuple[str, np.ndarray, np.float32, np.float32]] = []
    if lut_raw is not None and c is not None:
        cf = _require_positive_finite_scale(c, "plan_fp16_lut c")
        raw = np.asarray(lut_raw, np.float64).reshape(-1)
        r16 = raw.astype(np.float16)
        if np.array_equal(r16.astype(np.float64), raw):
            rc = 1.0 / cf
            r_hi = np.float32(rc)
            r_lo = np.float32(rc - float(r_hi))
            cands.append(("raw_over_c", r16, r_hi, r_lo))
    r16 = lut_f32.astype(np.float16)
    if np.array_equal(r16.astype(np.float32), lut_f32):
        cands.append(("identity", r16, np.float32(1.0), np.float32(0.0)))
    for name, cand_r16, r_hi, r_lo in cands:
        if np.array_equal(fma_norm_np(cand_r16, r_hi, r_lo), lut_f32):
            return {"kind": name, "raw16": cand_r16, "r_hi": float(r_hi), "r_lo": float(r_lo)}
    return None
