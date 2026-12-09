"""Stage C PLE `trellis-w15` head metadata fitting, `Viterbi128Engine`, row encoder, and header packer."""

from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, kernels, seq
from erallm_quant._deps import require_torch

from .io_atomic import (
    PLE_ARM_META,
    PLE_EXPECTED_OFFSETS,
    PLE_EXPECTED_VOCAB_SIZES,
    Q4PLES1_CODES_OFFSET,
    Q4PLES1_FLAG_MEAN_FP8,
    Q4PLES1_FLAG_UNIFORM_F,
    Q4PLES1_FLAG_VALIN_UNIT_NORM,
    Q4PLES1_HEADER_BYTES,
    Q4PLES1_MAGIC,
    Q4PLES1_SHARED_META_BYTES,
    Q4PLES1_VERSION,
    TRELLIS_W15_DIGEST_U32,
    TRELLIS_W15_WINDOW,
)

_G5_LO: tuple[float, ...] = (0.76, 0.88, 1.00, 1.12, 1.24)
_G5_HI: tuple[float, ...] = (0.82, 0.91, 1.00, 1.09, 1.18)

PLE_COMPRESS_ARM_SPECS: dict[str, dict[str, Any]] = {
    "ours_unif_2p10": {
        "kind": "trellis-w15",
        "code_bits": 256,
        "scale_bits": 8,
        "uniform_f": 2,
        "g_grid": _G5_LO,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 2.10,
    },
    "ours_unif_3p10": {
        "kind": "trellis-w15",
        "code_bits": 384,
        "scale_bits": 8,
        "uniform_f": 3,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 3.10,
    },
    "ours_unif_4p10": {
        "kind": "trellis-w15",
        "code_bits": 512,
        "scale_bits": 8,
        "uniform_f": 4,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 4.10,
    },
    "ours_unif_4p60": {
        "kind": "trellis-w15",
        "code_bits": 576,
        "scale_bits": 8,
        "uniform_f": None,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 4.60,
    },
    "ours_unif_5p60": {
        "kind": "trellis-w15",
        "code_bits": 704,
        "scale_bits": 8,
        "uniform_f": None,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 5.60,
    },
    "ours_unif_5p10": {
        "kind": "trellis-w15",
        "code_bits": 640,
        "scale_bits": 8,
        "uniform_f": 5,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 5.10,
    },
    "ours_unif_6p10": {
        "kind": "trellis-w15",
        "code_bits": 768,
        "scale_bits": 8,
        "uniform_f": 6,
        "g_grid": _G5_HI,
        "mean_fp8": True,
        "valin_root": True,
        "nom_bpp": 6.10,
    },
}

PLE_RATE_ALIASES: dict[str, str] = {
    "2.10": "ours_unif_2p10",
    "2p10": "ours_unif_2p10",
    "2.0625": "ours_unif_2p10",
    "3.10": "ours_unif_3p10",
    "3p10": "ours_unif_3p10",
    "3.0625": "ours_unif_3p10",
    "4.10": "ours_unif_4p10",
    "4p10": "ours_unif_4p10",
    "4.0625": "ours_unif_4p10",
    "4.60": "ours_unif_4p60",
    "4p60": "ours_unif_4p60",
    "4.5625": "ours_unif_4p60",
    "5.60": "ours_unif_5p60",
    "5p60": "ours_unif_5p60",
    "5.5625": "ours_unif_5p60",
    "5.10": "ours_unif_5p10",
    "5p10": "ours_unif_5p10",
    "5.0625": "ours_unif_5p10",
    "6.10": "ours_unif_6p10",
    "6p10": "ours_unif_6p10",
    "6.0625": "ours_unif_6p10",
}


def resolve_ple_arm_name(name: str) -> str:
    s = name.strip()
    if s in PLE_ARM_META:
        return PLE_ARM_META[s]["canon"]
    if s in PLE_COMPRESS_ARM_SPECS:
        return s
    if s in PLE_RATE_ALIASES:
        return PLE_RATE_ALIASES[s]
    raise ValueError(f"unknown PLE arm/rate {name!r}")


def encode_fp8_mean_vec(
    mu: np.ndarray, torch_mod: Any = None
) -> tuple[np.ndarray, np.float32, np.ndarray]:
    if torch_mod is None:
        torch_mod = require_torch()
    d_row = seq.PLE_HEAD_DIM
    m = np.ascontiguousarray(mu, dtype=np.float32)
    if m.shape != (d_row,) or not np.isfinite(m).all():
        raise ValueError(f"invalid mean vector shape={m.shape} finite={bool(np.isfinite(m).all())}")
    amax = float(np.max(np.abs(m)))
    if amax == 0.0:
        return np.zeros(d_row, dtype=np.uint8), np.float32(0.0), np.zeros(d_row, dtype=np.float64)
    sc = np.float32(amax / 448.0)
    t = torch_mod.from_numpy(m.copy())
    q_f8 = (t / float(sc)).clamp(-448.0, 448.0).to(torch_mod.float8_e4m3fn)
    u8 = q_f8.view(torch_mod.uint8).numpy().copy()
    dec = (q_f8.float().numpy() * float(sc)).astype(np.float64)
    return u8, sc, dec


def solve_energy_alpha(e: np.ndarray, mu: np.ndarray, q_unit: np.ndarray) -> np.ndarray:
    a = np.sum(q_unit**2, axis=1)
    b = 2.0 * (q_unit @ mu)
    c = float(np.sum(mu**2)) - np.sum(e**2, axis=1)
    disc = b * b - 4.0 * a * c
    r_norm = np.linalg.norm(e - mu[None, :], axis=1)
    q_norm = np.maximum(np.linalg.norm(q_unit, axis=1), 1e-12)
    fb = r_norm / q_norm
    ok = (disc >= 0.0) & (a > 1e-24)
    alpha = fb.copy()
    alpha[ok] = (-b[ok] + np.sqrt(np.maximum(disc[ok], 0.0))) / (2.0 * a[ok])
    return np.where(alpha > 0.0, alpha, fb)


def fit_log_uniform_scale_8b(xf: np.ndarray) -> tuple[np.float32, np.float32]:
    nf = np.linalg.norm(xf, axis=1)
    pos = nf[nf > 0.0]
    if pos.size == 0:
        return np.float32(-12.0), np.float32(12.0 / 255.0)
    lf = np.log(np.maximum(pos, 1e-12))
    lo_f32 = np.float32(float(np.quantile(lf, 0.001)) - 0.5)
    hi_f32 = np.float32(float(np.quantile(lf, 0.999)) + 1.6)
    step_f32 = np.float32(max((float(hi_f32) - float(lo_f32)) / 255.0, 1e-6))
    return lo_f32, step_f32


def quant_log_uniform_scale_8b_idx(
    alpha: np.ndarray, lo_f32: np.float32, step_f32: np.float32
) -> np.ndarray:
    lo = float(np.float32(lo_f32))
    step = float(np.float32(step_f32))
    la = np.log(np.maximum(np.asarray(alpha, dtype=np.float64), 1e-30))
    return np.clip(np.rint((la - lo) / step).astype(np.int64), 0, 255).astype(np.uint8)


def assert_tailbiting_chain(
    states: np.ndarray, fresh: np.ndarray, L: int = TRELLIS_W15_WINDOW
) -> None:
    s = np.asarray(states, dtype=np.int64)
    fr = np.asarray(fresh, dtype=np.int64)
    if s.ndim != 2 or s.shape[1] != fr.size:
        raise AssertionError(f"bad states/fresh shapes: {s.shape} vs {fr.shape}")
    mask_l = (1 << L) - 1
    prev = np.roll(s, 1, axis=1)
    lhs = (prev << fr[None, :]) & mask_l
    rhs = s & (mask_l & ~((1 << fr[None, :]) - 1))
    if not np.array_equal(lhs, rhs):
        raise AssertionError(f"tail-biting chain broken in {int((lhs != rhs).sum())} positions")


def pack_states_to_bytes(
    states: np.ndarray, fresh: np.ndarray, L: int = TRELLIS_W15_WINDOW, verify: bool = True
) -> np.ndarray:
    s = np.asarray(states, dtype=np.int64)
    fr = np.asarray(fresh, dtype=np.int32)
    N, T = s.shape
    code_bits = int(fr.sum())
    if code_bits % 8 != 0 or fr.size != T:
        raise ValueError(f"invalid pack geometry: T={T}, fresh={fr.shape}, code_bits={code_bits}")
    if verify and N > 0:
        assert_tailbiting_chain(s, fr, L=L)
    if N == 0:
        return np.zeros((0, code_bits // 8), dtype=np.uint8)
    f0 = int(fr[0])
    if bool(np.all(fr == f0)):
        c = (s & ((1 << f0) - 1)).astype(np.uint64)
        if f0 == 2 and T % 4 == 0:
            g = c.reshape(N, T // 4, 4)
            return ((g[:, :, 0] << 6) | (g[:, :, 1] << 4) | (g[:, :, 2] << 2) | g[:, :, 3]).astype(
                np.uint8
            )
        if f0 == 4 and T % 2 == 0:
            g = c.reshape(N, T // 2, 2)
            return ((g[:, :, 0] << 4) | g[:, :, 1]).astype(np.uint8)
        if f0 == 3 and T % 8 == 0:
            g = c.reshape(N, T // 8, 8)
            w = (
                (g[:, :, 0] << 21)
                | (g[:, :, 1] << 18)
                | (g[:, :, 2] << 15)
                | (g[:, :, 3] << 12)
                | (g[:, :, 4] << 9)
                | (g[:, :, 5] << 6)
                | (g[:, :, 6] << 3)
                | g[:, :, 7]
            )
            out = np.empty((N, T // 8, 3), dtype=np.uint8)
            out[:, :, 0] = (w >> 16) & 0xFF
            out[:, :, 1] = (w >> 8) & 0xFF
            out[:, :, 2] = w & 0xFF
            return out.reshape(N, code_bits // 8)
        if f0 == 5 and T % 8 == 0:
            g = c.reshape(N, T // 8, 8)
            w = (
                (g[:, :, 0] << 35)
                | (g[:, :, 1] << 30)
                | (g[:, :, 2] << 25)
                | (g[:, :, 3] << 20)
                | (g[:, :, 4] << 15)
                | (g[:, :, 5] << 10)
                | (g[:, :, 6] << 5)
                | g[:, :, 7]
            )
            out = np.empty((N, T // 8, 5), dtype=np.uint8)
            for k in range(5):
                out[:, :, k] = (w >> (8 * (4 - k))) & 0xFF
            return out.reshape(N, code_bits // 8)
        if f0 == 6 and T % 4 == 0:
            g = c.reshape(N, T // 4, 4)
            w = (g[:, :, 0] << 18) | (g[:, :, 1] << 12) | (g[:, :, 2] << 6) | g[:, :, 3]
            out = np.empty((N, T // 4, 3), dtype=np.uint8)
            out[:, :, 0] = (w >> 16) & 0xFF
            out[:, :, 1] = (w >> 8) & 0xFF
            out[:, :, 2] = w & 0xFF
            return out.reshape(N, code_bits // 8)
    bits = np.empty((N, code_bits), dtype=np.uint8)
    pos = 0
    for t in range(T):
        ft = int(fr[t])
        ct = s[:, t]
        for b in range(ft):
            bits[:, pos + b] = ((ct >> (ft - 1 - b)) & 1).astype(np.uint8)
        pos += ft
    return np.ascontiguousarray(np.packbits(bits, axis=1, bitorder="big"), dtype=np.uint8)


def assert_zero_leakage(
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    head_sizes: Sequence[int] = PLE_EXPECTED_VOCAB_SIZES,
    head_offsets: Sequence[int] = PLE_EXPECTED_OFFSETS,
) -> None:
    fi = np.asarray(fit_idx, dtype=np.int64)
    n_heads = seq.PLE_N_HEADS
    if fi.ndim != 2 or fi.shape[0] != n_heads:
        raise AssertionError(f"fit_idx must have shape [{n_heads}, M], got {fi.shape}")
    for j in range(n_heads):
        lo, hi = int(head_offsets[j]), int(head_offsets[j] + head_sizes[j])
        if fi[j].size == 0:
            raise AssertionError(f"fit_idx head {j} is empty")
        if int(fi[j].min()) < lo or int(fi[j].max()) >= hi:
            raise AssertionError(
                f"fit_idx head {j} range [{int(fi[j].min())}, {int(fi[j].max())}] outside [{lo}, {hi})"
            )
    ev = np.asarray(eval_idx, dtype=np.int64).ravel()
    if ev.size > 0:
        ov = np.intersect1d(fi.ravel(), ev)
        if ov.size != 0:
            raise AssertionError(
                f"ZERO-LEAKAGE VIOLATION: fit_idx overlaps eval_idx on {int(ov.size)} rows"
            )


def sample_disjoint_fit_indices(
    eval_unique_idx: np.ndarray | None = None,
    rows_per_head: int = 4000,
    seed: int = 2026,
    head_sizes: Sequence[int] = PLE_EXPECTED_VOCAB_SIZES,
    head_offsets: Sequence[int] = PLE_EXPECTED_OFFSETS,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ev_sorted = (
        np.unique(np.asarray(eval_unique_idx, dtype=np.int64).ravel())
        if eval_unique_idx is not None
        else np.empty(0, dtype=np.int64)
    )
    n_heads = seq.PLE_N_HEADS
    fit_idx = np.empty((n_heads, rows_per_head), dtype=np.int64)
    for j in range(n_heads):
        lo, sz = int(head_offsets[j]), int(head_sizes[j])
        if rows_per_head >= sz:
            raise ValueError(f"head {j}: rows_per_head={rows_per_head} >= head_size={sz}")
        if ev_sorted.size > 0:
            n_ev_head = int(np.searchsorted(ev_sorted, lo + sz) - np.searchsorted(ev_sorted, lo))
            if rows_per_head > sz - n_ev_head:
                raise ValueError(
                    f"head {j}: rows_per_head={rows_per_head} > available non-eval rows {sz - n_ev_head}"
                )
        chosen: list[np.ndarray] = []
        n_got = 0
        seen: set[int] = set()
        while n_got < rows_per_head:
            need = int((rows_per_head - n_got) * 1.25) + 64
            cand = lo + rng.integers(0, sz, size=need, dtype=np.int64)
            cand = np.unique(cand)
            if ev_sorted.size > 0:
                pos = np.searchsorted(ev_sorted, cand)
                in_ev = (pos < ev_sorted.size) & (
                    ev_sorted[np.minimum(pos, ev_sorted.size - 1)] == cand
                )
                cand = cand[~in_ev]
            if seen:
                cand = np.array([x for x in cand.tolist() if x not in seen], dtype=np.int64)
            take = cand[: rows_per_head - n_got]
            if take.size > 0:
                chosen.append(take)
                seen.update(take.tolist())
                n_got += int(take.size)
        fit_idx[j] = np.sort(np.concatenate(chosen))
    assert_zero_leakage(fit_idx, ev_sorted, head_sizes=head_sizes, head_offsets=head_offsets)
    return fit_idx


def fit_head_metadata(
    fit_rows: np.ndarray,
    torch_mod: Any | None = None,
    fit_idx: np.ndarray | None = None,
    eval_idx: np.ndarray | None = None,
    head_sizes: Sequence[int] = PLE_EXPECTED_VOCAB_SIZES,
    head_offsets: Sequence[int] = PLE_EXPECTED_OFFSETS,
) -> dict[str, Any]:
    if fit_idx is not None and eval_idx is not None:
        assert_zero_leakage(fit_idx, eval_idx, head_sizes=head_sizes, head_offsets=head_offsets)
    if torch_mod is None:
        torch_mod = require_torch()
    n_heads, d_row = seq.PLE_N_HEADS, seq.PLE_HEAD_DIM
    fr = np.asarray(fit_rows)
    if fr.ndim != 3 or fr.shape[0] != n_heads or fr.shape[2] != d_row:
        raise ValueError(f"fit_rows must have shape [{n_heads}, M, {d_row}], got {fr.shape}")
    fr64 = (
        capture.bf16_u16_to_f32(fr).astype(np.float64)
        if fr.dtype == np.uint16
        else fr.astype(np.float64)
    )
    if not np.isfinite(fr64).all():
        raise FloatingPointError("fit_head_metadata received non-finite fit_rows")
    mu_fp8_u8 = np.empty((n_heads, d_row), dtype=np.uint8)
    mu_scale_f32 = np.empty(n_heads, dtype=np.float32)
    mu_f64 = np.empty((n_heads, d_row), dtype=np.float64)
    scale_lo_f32 = np.empty(n_heads, dtype=np.float32)
    scale_step_f32 = np.empty(n_heads, dtype=np.float32)
    for j in range(n_heads):
        u8, sc, dec = encode_fp8_mean_vec(fr64[j].mean(axis=0), torch_mod=torch_mod)
        mu_fp8_u8[j] = u8
        mu_scale_f32[j] = sc
        mu_f64[j] = dec
        lo, step = fit_log_uniform_scale_8b(fr64[j] - dec[None, :])
        scale_lo_f32[j] = lo
        scale_step_f32[j] = step
    return {
        "mu_fp8_u8": mu_fp8_u8,
        "mu_scale_f32": mu_scale_f32,
        "mu_f64": mu_f64,
        "scale_lo_f32": scale_lo_f32,
        "scale_step_f32": scale_step_f32,
        "fit_rows_per_head": int(fr64.shape[1]),
        "zero_leakage_checked": bool(fit_idx is not None and eval_idx is not None),
    }


def viterbi_128_oracle_np(
    y: np.ndarray,
    lut: np.ndarray,
    fresh: np.ndarray,
    L: int = TRELLIS_W15_WINDOW,
    two_pass: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy FP32 tail-biting Viterbi oracle (exact semantics of cuda_viterbi_ng & FV128 p=64)."""
    y32 = np.ascontiguousarray(y, dtype=np.float32)
    lut32 = np.ascontiguousarray(lut, dtype=np.float32).reshape(-1)
    fr = np.asarray(fresh, dtype=np.int32)
    S = 1 << L
    B, T = y32.shape
    if lut32.size != S or fr.shape != (T,) or T < 2:
        raise ValueError(
            f"viterbi_128_oracle_np invalid geometry: y={y32.shape}, lut={lut32.shape}, fresh={fr.shape}"
        )
    if not (np.isfinite(y32).all() and np.isfinite(lut32).all()):
        raise FloatingPointError("viterbi_128_oracle_np received non-finite y or lut")
    if np.any(fr < 1) or np.any(fr >= L):
        raise ValueError("fresh[t] out of range [1, L-1]")
    if two_pass == 1 and int(fr.sum()) < L:
        raise ValueError(f"sum(fresh)={int(fr.sum())} < L={L}")
    if B == 0:
        return np.zeros((0, T), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    ar = np.arange(B, dtype=np.int64)
    s0 = np.full(B, -1, dtype=np.int32)
    out_st = np.zeros((B, T), dtype=np.int32)
    out_err = np.zeros((B,), dtype=np.float32)

    for p_idx in range(2 if two_pass == 1 else 1):
        start = (T // 2) if (two_pass == 1 and p_idx == 0) else 0
        cost = np.zeros((B, S), dtype=np.float32)
        if two_pass == 1 and p_idx == 1:
            cost[:] = np.inf
            cost[ar, s0] = np.float32(0.0)
        bps: list[np.ndarray] = [np.empty((0, 0), dtype=np.int32)] * T
        for i in range(T):
            t = (start + i) % T
            f = int(fr[t])
            sh = L - f
            nlow, nhi = 1 << sh, 1 << f
            c_mat = cost.reshape(B, nhi, nlow)
            bi = np.argmin(c_mat, axis=1).astype(np.int32)
            m = np.take_along_axis(c_mat, bi[:, None, :], axis=1)[:, 0, :]
            bps[t] = bi
            d = (y32[:, t : t + 1] - lut32[None, :]).astype(np.float32)
            cost = (np.repeat(m, nhi, axis=1) + (d * d).astype(np.float32)).astype(np.float32)
        end_s = (
            s0.copy()
            if (two_pass == 1 and p_idx == 1)
            else np.argmin(cost, axis=1).astype(np.int32)
        )
        err = cost[ar, end_s]
        s = end_s.copy()
        st_cur = np.zeros((B, T), dtype=np.int32)
        for i in range(T - 1, -1, -1):
            t = (start + i) % T
            st_cur[:, t] = s
            f = int(fr[t])
            lo = s >> f
            s = (bps[t][ar, lo] << (L - f)) | lo
        if two_pass == 1 and p_idx == 0:
            s0 = st_cur[:, T - 1].copy()
        else:
            out_st = st_cur
            out_err = err.astype(np.float32)
    return out_st, out_err


class Viterbi128Engine:
    """Unified T=128 `trellis-w15` Viterbi engine backed by `erallm_quant.kernels` (`fv128`, `viterbi_ng`) or CPU oracle."""

    def __init__(
        self,
        backend: str = "auto",
        device: str = "cpu",
        cache_dir: str | Path | None = None,
        pin_pass: int = 64,
        *,
        allowed_cache_roots: Iterable[str | Path] = (),
    ) -> None:
        self.pin_pass = int(pin_pass)
        if not (1 <= self.pin_pass <= 64):
            raise ValueError(f"pin_pass must be in 1..64, got {self.pin_pass}")
        self.cache_dir = cache_dir
        self._allowed_cache_roots = tuple(allowed_cache_roots)
        if backend == "auto":
            torch = require_torch()

            if str(device).startswith("cuda") and torch.cuda.is_available():
                backend = "cuda"
            else:
                backend = "oracle"
        if backend not in ("cuda", "oracle"):
            raise ValueError(
                f"unsupported Viterbi128 backend {backend!r}; expected 'auto', 'cuda', or 'oracle'"
            )
        self.backend = backend
        self.device = str(device)
        self._fv128_ext: Any = None
        self._cv_ng_ext: Any = None
        self._bp_bufs: dict[tuple[int, int], Any] = {}
        self._n_sms: int = 128
        if self.backend == "cuda":
            torch = require_torch()

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Viterbi128Engine backend='cuda' requested but CUDA is not available"
                )
            hessian.enforce_tf32_off(torch)
            self._dev = torch.device(device)
            self._n_sms = int(torch.cuda.get_device_properties(self._dev).multi_processor_count)

    def encode_states(
        self, y_f32: np.ndarray, lut_f32: np.ndarray, fresh: np.ndarray
    ) -> np.ndarray:
        y32 = np.ascontiguousarray(y_f32, dtype=np.float32)
        l32 = np.ascontiguousarray(lut_f32, dtype=np.float32).reshape(-1)
        fr = np.asarray(fresh, dtype=np.int32)
        B = int(y32.shape[0])
        if B == 0:
            return np.zeros((0, seq.PLE_HEAD_DIM), dtype=np.int32)
        f0 = int(fr[0])
        is_uniform = bool(np.all(fr == f0)) and (f0 in kernels.FV128_SUPPORTED_F)

        if self.backend == "oracle":
            st, _ = viterbi_128_oracle_np(y32, l32, fr, L=TRELLIS_W15_WINDOW, two_pass=1)
            return st

        torch = require_torch()

        hessian.assert_tf32_off(torch)
        if is_uniform:
            if self._fv128_ext is None:
                self._fv128_ext = kernels.load_kernel(
                    "fv128",
                    cache_dir=self.cache_dir,
                    allowed_cache_roots=self._allowed_cache_roots,
                    raise_on_error=True,
                )
            blk_per_sm = 1 if f0 == 2 else (2 if f0 == 3 else 3)
            grid = max(1, min(B, self._n_sms * blk_per_sm, 65535))
            need = grid * seq.PLE_HEAD_DIM * 512 * kernels.fv128_word_bytes(f0)
            dev_idx = (
                self._dev.index if self._dev.index is not None else torch.cuda.current_device()
            )
            stream_ptr = int(torch.cuda.current_stream(self._dev).cuda_stream)
            bkey = (int(dev_idx), stream_ptr)
            bp = self._bp_bufs.get(bkey)
            if bp is None or int(bp.numel()) < need:
                bp = torch.empty(need, dtype=torch.uint8, device=self._dev)
                self._bp_bufs[bkey] = bp
            y_g = torch.from_numpy(y32).to(self._dev)
            l_g = torch.from_numpy(l32).to(self._dev)
            out_g = torch.empty((B, seq.PLE_HEAD_DIM), dtype=torch.int32, device=self._dev)
            self._fv128_ext.fv128_launch(
                y_g, l_g, bp, out_g, int(f0), int(self.pin_pass), int(grid)
            )
            kernels.record_backend_usage("cuda_fv128")
            return out_g.cpu().numpy()

        if self._cv_ng_ext is None:
            self._cv_ng_ext = kernels.load_kernel(
                "viterbi_ng",
                cache_dir=self.cache_dir,
                allowed_cache_roots=self._allowed_cache_roots,
                raise_on_error=True,
            )
        y_g = torch.from_numpy(y32).to(self._dev)
        l_g = torch.from_numpy(l32).to(self._dev)
        fr_t = torch.from_numpy(np.ascontiguousarray(fr, dtype=np.int32))
        st_g, _ = self._cv_ng_ext.viterbi_ng_cuda(
            TRELLIS_W15_WINDOW, seq.PLE_HEAD_DIM, 1, l_g, y_g, None, fr_t, 1
        )
        kernels.record_backend_usage("cuda_viterbi_ng")
        return st_g.cpu().numpy()


def encode_q4ples1_head_rows(
    rows_u16: np.ndarray,
    mu_f64: np.ndarray,
    lo_f32: np.float32,
    step_f32: np.float32,
    arm: str,
    engine: Viterbi128Engine,
    g_scales_override: tuple[float, ...] | None = None,
    chunk_rows: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    arm = resolve_ple_arm_name(arm)
    sp = PLE_COMPRESS_ARM_SPECS[arm]
    code_bits = int(sp["code_bits"])
    code_bytes = code_bits // 8
    d_row = seq.PLE_HEAD_DIM
    g_grid = tuple(g_scales_override) if g_scales_override is not None else tuple(sp["g_grid"])
    fr = seq.make_fresh(code_bits, d_row)
    lut_f32, nw, mult, mask = seq.build_trellis_w15_lut_f32(code_bits / float(d_row))
    lut_f64 = lut_f32.astype(np.float64)

    N = int(rows_u16.shape[0])
    if N == 0:
        return (
            np.zeros((0, code_bytes), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, d_row), dtype=np.uint16),
            {"n_rows": 0, "clip_count": 0, "nw": nw, "mult": mult, "mask": mask},
        )
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")

    packed_out = np.empty((N, code_bytes), dtype=np.uint8)
    scale_out = np.empty((N,), dtype=np.uint8)
    rec_out = np.empty((N, d_row), dtype=np.uint16)
    lo_val = math.exp(float(np.float32(lo_f32)))
    hi_val = math.exp(float(np.float32(lo_f32)) + 255.0 * float(np.float32(step_f32)))
    clip_count = 0

    for i0 in range(0, N, chunk_rows):
        i1 = min(N, i0 + chunk_rows)
        rows_c = capture.bf16_u16_to_f32(rows_u16[i0:i1]).astype(np.float64)
        xv = rows_c - mu_f64[None, :]
        rms = np.maximum(np.sqrt(np.mean(xv**2, axis=1, keepdims=True)), 1e-12)
        zv = xv / rms

        best_sc = np.full(i1 - i0, -np.inf, dtype=np.float64)
        best_st = np.empty((i1 - i0, d_row), dtype=np.int32)
        best_q = np.empty((i1 - i0, d_row), dtype=np.float64)

        for g in g_grid:
            y_c = np.ascontiguousarray((zv * g).astype(np.float32))
            st = engine.encode_states(y_c, lut_f32, fr)
            q = lut_f64[st]
            if len(g_grid) == 1:
                best_st = st
                best_q = q
            else:
                num = np.sum(zv * q, axis=1)
                den = np.maximum(np.linalg.norm(q, axis=1), 1e-12)
                sc = num / den
                better = sc > best_sc
                best_sc[better] = sc[better]
                best_st[better] = st[better]
                best_q[better] = q[better]

        q_unit = best_q / np.maximum(np.linalg.norm(best_q, axis=1, keepdims=True), 1e-12)
        alpha = solve_energy_alpha(rows_c, mu_f64, q_unit)
        clip_count += int(((alpha < lo_val) | (alpha > hi_val)).sum())
        sc_u8 = quant_log_uniform_scale_8b_idx(alpha, lo_f32, step_f32)
        pk = pack_states_to_bytes(best_st, fr, L=TRELLIS_W15_WINDOW, verify=False)
        rec_c = seq.decode_q4ples1_rows(
            pk, sc_u8, lut_f32, fr, mu_f64, lo_f32, step_f32, L=TRELLIS_W15_WINDOW
        )
        packed_out[i0:i1] = pk
        scale_out[i0:i1] = sc_u8
        rec_out[i0:i1] = rec_c

    return (
        packed_out,
        scale_out,
        rec_out,
        {"n_rows": N, "clip_count": int(clip_count), "nw": nw, "mult": mult, "mask": mask},
    )


def pack_ple_bin_header(
    code_bits: int,
    total_rows: int,
    uniform_f: int | None,
    trellis_pairs_16: np.ndarray,
    mu_fp8_u8: np.ndarray,
    mu_scale_f32: np.ndarray,
    scale_lo_f32: np.ndarray,
    scale_step_f32: np.ndarray,
) -> bytes:
    if code_bits % 8 != 0:
        raise ValueError(f"code_bits must be divisible by 8, got {code_bits}")
    n_heads, d_row = seq.PLE_N_HEADS, seq.PLE_HEAD_DIM
    code_bytes = code_bits // 8
    codes_offset = Q4PLES1_CODES_OFFSET
    scales_offset = codes_offset + int(total_rows) * code_bytes
    flags = (
        Q4PLES1_FLAG_MEAN_FP8
        | Q4PLES1_FLAG_VALIN_UNIT_NORM
        | (Q4PLES1_FLAG_UNIFORM_F if uniform_f is not None else 0)
    )

    meta = bytearray()
    meta += np.ascontiguousarray(trellis_pairs_16, dtype="<u4").reshape(n_heads, 2).tobytes()
    meta += np.ascontiguousarray(mu_fp8_u8, dtype=np.uint8).reshape(n_heads, d_row).tobytes()
    meta += np.ascontiguousarray(mu_scale_f32, dtype="<f4").reshape(n_heads).tobytes()
    lo_st = np.stack(
        [np.asarray(scale_lo_f32, dtype="<f4"), np.asarray(scale_step_f32, dtype="<f4")], axis=1
    )
    meta += np.ascontiguousarray(lo_st, dtype="<f4").reshape(n_heads, 2).tobytes()
    if len(meta) != Q4PLES1_SHARED_META_BYTES:
        raise AssertionError(f"shared meta size {len(meta)} != {Q4PLES1_SHARED_META_BYTES}")

    crc = zlib.crc32(bytes(meta)) & 0xFFFFFFFF
    hdr = struct.pack(
        seq.PLE_BIN_HEADER_FMT,
        Q4PLES1_MAGIC,
        Q4PLES1_VERSION,
        n_heads,
        d_row,
        TRELLIS_W15_WINDOW,
        int(code_bits),
        int(code_bytes),
        8,
        int(flags),
        int(total_rows),
        int(codes_offset),
        int(scales_offset),
        TRELLIS_W15_DIGEST_U32,
        0,
        int(crc),
        0,
    )
    if len(hdr) != Q4PLES1_HEADER_BYTES:
        raise AssertionError(f"header size {len(hdr)} != {Q4PLES1_HEADER_BYTES}")
    return hdr + bytes(meta)
