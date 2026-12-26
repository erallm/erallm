"""Pure-NumPy zero-profile 2-point within-layer MCKP estimator with write-back, tail, and cold guard."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .costs import (
    INFEASIBLE_COST,
    MAX_GROUPS_PER_LAYER,
    _require_finite_array,
    _require_finite_scalar,
    _require_strict_int,
    pair_grid_def,
    trimmed_mean,
)
from .solver import _subset_can_reach_exact_masked, enforce_max_groups_mckp

TWO_POINT_SLOPE: float = 4.0
DEFAULT_TAIL_FRAC: float = 0.02
DEFAULT_COLD_MIN_BITS: int = 0
DEFAULT_COLD_TOK_THRESH: int = 8192
DEGENERATE_B_FRAC: float = 0.95
SLOPE_FALLBACK_LO: float = 3.4
SLOPE_FALLBACK_HI: float = 4.6
POOL_LOW_B: str = "grid_17pair_gu2to5_dn2to6"
POOL_HIGH_B: str = "grid_9pair_gu4to6_dn4to6"


@dataclass(frozen=True)
class TwoPointAllocationResult:
    """Result and falsification-monitoring receipt from `allocate_two_point`."""

    choices: list[tuple[int, int]]
    opt_cost: float
    n_groups: int
    cost_matrix: np.ndarray
    pool_name: str
    pairs: tuple[tuple[int, int], ...]
    base_rate: int
    units: int
    tail_indices: tuple[int, ...]
    degenerate_indices: tuple[int, ...]
    cold_indices: tuple[int, ...]
    cold_guard_dropped: bool
    measured_slope_median: float | None
    choices_sha256: str
    receipt: dict[str, Any]


def _require_nonneg_finite_array(arr: np.ndarray, name: str) -> None:
    _require_finite_array(arr, name)
    if arr.size > 0 and bool((arr < 0.0).any()):
        raise ValueError(f"{name} must be non-negative, got min={float(np.min(arr)):.6g}")


def _normalize_pairs(pairs: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for idx, raw in enumerate(pairs):
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise ValueError(f"pairs[{idx}] must be a (g, d) 2-tuple, got {raw!r}")
        g = _require_strict_int(raw[0], f"pairs[{idx}][0]", min_val=2)
        d = _require_strict_int(raw[1], f"pairs[{idx}][1]", min_val=2)
        p = (g, d)
        if p in seen:
            raise ValueError(f"duplicate pair {p!r} in pairs")
        seen.add(p)
        out.append(p)
    if not out:
        raise ValueError("pairs must be non-empty")
    return tuple(out)


def select_two_point_pool(
    units: int,
    n_experts: int,
) -> tuple[int, str, tuple[tuple[int, int], ...]]:
    """Select base probe rate `b = U // (3*E)` and canonical wide pair pool for `U`, `E`."""
    u = _require_strict_int(units, "units", min_val=1)
    n_exp = _require_strict_int(n_experts, "n_experts", min_val=1)
    min_u = 6 * n_exp
    max_u = 18 * n_exp
    if u < min_u or u > max_u:
        raise ValueError(
            f"units={u} out of feasible range [{min_u}, {max_u}] for n_experts={n_exp}"
        )
    b = u // (3 * n_exp)
    pool_name = POOL_LOW_B if b <= 4 else POOL_HIGH_B
    pairs, _, _ = pair_grid_def(pool_name)
    return b, pool_name, pairs


def fit_two_point(
    d0: np.ndarray,
    d1: np.ndarray,
    b: int,
    pairs: Sequence[tuple[int, int]],
    *,
    slope: float = TWO_POINT_SLOPE,
    write_back: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit additive `C[g, d] = A*slope^(b-g) + B*slope^(b-d)` from `(b,b)` and `(b,b+1)` probes.

    When `write_back=True` (default), overwrites the two probed columns with measured `d0`, `d1`.
    Returns `(costs [E, P], A [E], B [E])`.
    """
    b_i = _require_strict_int(b, "b", min_val=2)
    if b_i > 5:
        raise ValueError(f"fit_two_point requires b in [2, 5], got {b_i}")
    s_val = _require_finite_scalar(slope, "slope")
    if s_val <= 1.0:
        raise ValueError(f"slope must be > 1.0, got {s_val}")
    norm_pairs = _normalize_pairs(pairs)

    a0 = np.asarray(d0, dtype=np.float64).ravel()
    a1 = np.asarray(d1, dtype=np.float64).ravel()
    _require_nonneg_finite_array(a0, "d0")
    _require_nonneg_finite_array(a1, "d1")
    if a0.shape != a1.shape or a0.size == 0:
        raise ValueError(f"d0 shape {a0.shape} and d1 shape {a1.shape} must match and be non-empty")

    k_fac = 1.0 - 1.0 / s_val
    b_comp = np.clip((a0 - a1) / k_fac, 0.0, a0)
    a_comp = a0 - b_comp
    costs = np.stack(
        [a_comp * (s_val ** (b_i - g)) + b_comp * (s_val ** (b_i - d)) for g, d in norm_pairs],
        axis=1,
    )
    if write_back:
        pidx = {p: j for j, p in enumerate(norm_pairs)}
        if (b_i, b_i) in pidx:
            costs[:, pidx[(b_i, b_i)]] = a0
        if (b_i, b_i + 1) in pidx:
            costs[:, pidx[(b_i, b_i + 1)]] = a1
    _require_finite_array(costs, "fitted_costs")
    return costs, a_comp, b_comp


def select_tail(
    d0: np.ndarray,
    d1: np.ndarray,
    b_comp: np.ndarray,
    *,
    tail_frac: float = DEFAULT_TAIL_FRAC,
    deg_b_frac: float = DEGENERATE_B_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Select full-row measurement mask `(D1 >= D0) | (B >= 0.95*D0) | top ceil(tail_frac*E)` by `D0`."""
    a0 = np.asarray(d0, dtype=np.float64).ravel()
    a1 = np.asarray(d1, dtype=np.float64).ravel()
    ab = np.asarray(b_comp, dtype=np.float64).ravel()
    _require_nonneg_finite_array(a0, "d0")
    _require_nonneg_finite_array(a1, "d1")
    _require_nonneg_finite_array(ab, "b_comp")
    if not (a0.shape == a1.shape == ab.shape) or a0.size == 0:
        raise ValueError("d0, d1, and b_comp must have matching non-empty 1D shapes")
    tf = _require_finite_scalar(tail_frac, "tail_frac")
    if not (0.0 <= tf <= 1.0):
        raise ValueError(f"tail_frac must be in [0, 1], got {tf}")
    dbf = _require_finite_scalar(deg_b_frac, "deg_b_frac")
    if not (0.0 < dbf <= 1.0):
        raise ValueError(f"deg_b_frac must be in (0, 1], got {dbf}")

    deg = (a1 >= a0) | (ab >= dbf * a0)
    tail = deg.copy()
    n_exp = int(a0.size)
    top_k = math.ceil(tf * n_exp) if tf > 0.0 else 0
    if top_k > 0:
        order = np.argsort(-a0, kind="mergesort")
        tail[order[:top_k]] = True
    return tail, deg


def cold_mask(
    expert_tok_counts: np.ndarray,
    pairs: Sequence[tuple[int, int]],
    *,
    cold_tok_thresh: int = DEFAULT_COLD_TOK_THRESH,
    cold_min_bits: int = DEFAULT_COLD_MIN_BITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build boolean mask `[E, P]` forbidding `min(g, d) < cold_min_bits` for cold experts (`tok < thresh`)."""
    counts = np.asarray(expert_tok_counts, dtype=np.float64).ravel()
    _require_nonneg_finite_array(counts, "expert_tok_counts")
    if counts.size == 0:
        raise ValueError("expert_tok_counts must be non-empty")
    thresh = _require_strict_int(cold_tok_thresh, "cold_tok_thresh", min_val=0)
    min_b = _require_strict_int(cold_min_bits, "cold_min_bits", min_val=0)
    norm_pairs = _normalize_pairs(pairs)

    is_cold = counts < float(thresh)
    forbid = np.zeros((int(counts.size), len(norm_pairs)), dtype=bool)
    if min_b > 0 and bool(is_cold.any()):
        for j, (g, d) in enumerate(norm_pairs):
            if min(g, d) < min_b:
                forbid[is_cold, j] = True
    return forbid, is_cold


def estimate_tail_slope_median(
    tail_costs: np.ndarray,
    pairs: Sequence[tuple[int, int]],
) -> float | None:
    """Estimate per-bit distortion decay ratio median across measured tail rows."""
    tc = np.asarray(tail_costs, dtype=np.float64)
    if tc.ndim != 2 or tc.shape[0] == 0:
        return None
    _require_nonneg_finite_array(tc, "tail_costs")
    norm_pairs = _normalize_pairs(pairs)
    if tc.shape[1] != len(norm_pairs):
        raise ValueError(f"tail_costs cols {tc.shape[1]} != len(pairs) {len(norm_pairs)}")
    idx = {p: i for i, p in enumerate(norm_pairs)}
    gs = sorted({g for g, _ in norm_pairs})
    ds = sorted({d for _, d in norm_pairs})

    g_diffs: list[np.ndarray] = []
    for j in range(len(gs) - 1):
        cols = [
            tc[:, idx[(gs[j], d)]] - tc[:, idx[(gs[j + 1], d)]]
            for d in ds
            if (gs[j], d) in idx and (gs[j + 1], d) in idx
        ]
        if cols:
            g_diffs.append(np.mean(cols, axis=0))

    d_diffs: list[np.ndarray] = []
    for j in range(len(ds) - 1):
        cols = [
            tc[:, idx[(g, ds[j])]] - tc[:, idx[(g, ds[j + 1])]]
            for g in gs
            if (g, ds[j]) in idx and (g, ds[j + 1]) in idx
        ]
        if cols:
            d_diffs.append(np.mean(cols, axis=0))

    ratios: list[float] = []
    for arrs in (g_diffs, d_diffs):
        for j in range(len(arrs) - 1):
            num = arrs[j]
            den = arrs[j + 1]
            ok = (num > 0.0) & (den > 1e-30)
            if bool(ok.any()):
                r = num[ok] / den[ok]
                r_fin = r[np.isfinite(r)]
                if r_fin.size > 0:
                    ratios.extend(r_fin.tolist())
    if not ratios:
        return None
    return float(np.median(np.asarray(ratios, dtype=np.float64)))


def _choices_digest(choices: Sequence[tuple[int, int]]) -> str:
    payload = [[int(g), int(d)] for g, d in choices]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def allocate_two_point(
    units: int,
    expert_tok_counts: np.ndarray,
    *,
    probe_e_in: np.ndarray | None = None,
    probe_e_ood: np.ndarray | None = None,
    tail_e_in: np.ndarray | None = None,
    tail_e_ood: np.ndarray | None = None,
    measure_tail_fn: (
        Callable[[np.ndarray, tuple[tuple[int, int], ...]], tuple[np.ndarray, np.ndarray]] | None
    ) = None,
    full_e_in: np.ndarray | None = None,
    full_e_ood: np.ndarray | None = None,
    full_pairs: Sequence[tuple[int, int]] | None = None,
    pool_name: str | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    tail_frac: float = DEFAULT_TAIL_FRAC,
    cold_min_bits: int = DEFAULT_COLD_MIN_BITS,
    cold_tok_thresh: int = DEFAULT_COLD_TOK_THRESH,
    slope: float = TWO_POINT_SLOPE,
    lam_rob: float = 1.0,
    trim_lo: float = 0.10,
    trim_hi: float = 0.90,
) -> TwoPointAllocationResult:
    """Run leak-free 2-point within-layer MCKP allocation with write-back, tail rows, and cold guard."""
    counts = np.asarray(expert_tok_counts, dtype=np.float64).ravel()
    _require_nonneg_finite_array(counts, "expert_tok_counts")
    n_exp = int(counts.size)
    if n_exp <= 0:
        raise ValueError("expert_tok_counts must be non-empty")
    u = _require_strict_int(units, "units", min_val=1)
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    lr = _require_finite_scalar(lam_rob, "lam_rob")
    if lr < 0.0:
        raise ValueError(f"lam_rob must be >= 0, got {lr}")

    b, default_pool_name, default_pairs = select_two_point_pool(u, n_exp)
    if pairs is not None:
        active_pairs = _normalize_pairs(pairs)
        eff_pool_name = pool_name if pool_name is not None else "custom"
    elif pool_name is not None:
        active_pairs, _, _ = pair_grid_def(pool_name)
        eff_pool_name = pool_name
    else:
        active_pairs = default_pairs
        eff_pool_name = default_pool_name

    forbid, is_cold = cold_mask(
        counts, active_pairs, cold_tok_thresh=cold_tok_thresh, cold_min_bits=cold_min_bits
    )
    cold_idx = tuple(int(i) for i in np.flatnonzero(is_cold).tolist())

    if b >= 6:
        if (6, 6) not in active_pairs:
            raise ValueError(f"active_pairs for b={b} must include (6, 6)")
        choices = [(6, 6)] * n_exp
        c_zero = np.zeros((n_exp, len(active_pairs)), dtype=np.float64)
        ch_sha = _choices_digest(choices)
        receipt: dict[str, Any] = {
            "b": int(b),
            "U": int(u),
            "n_experts": n_exp,
            "pool_name": eff_pool_name,
            "zero_probe": True,
            "tail_count": 0,
            "degenerate_count": 0,
            "cold_count": len(cold_idx),
            "cold_guard_dropped": False,
            "cold_min_bits": int(cold_min_bits),
            "cold_tok_thresh": int(cold_tok_thresh),
            "tail_frac": float(tail_frac),
            "slope_assumed": float(slope),
            "measured_slope_median": None,
            "n_groups": 1,
            "choices_sha256": ch_sha,
        }
        return TwoPointAllocationResult(
            choices=choices,
            opt_cost=0.0,
            n_groups=1,
            cost_matrix=c_zero,
            pool_name=eff_pool_name,
            pairs=active_pairs,
            base_rate=b,
            units=u,
            tail_indices=(),
            degenerate_indices=(),
            cold_indices=cold_idx,
            cold_guard_dropped=False,
            measured_slope_median=None,
            choices_sha256=ch_sha,
            receipt=receipt,
        )

    probe_p0, probe_p1 = (b, b), (b, b + 1)
    if probe_p0 not in active_pairs or probe_p1 not in active_pairs:
        raise ValueError(
            f"active_pairs for pool={eff_pool_name!r} must include probe pairs {probe_p0} and {probe_p1}"
        )

    full_mode = full_e_in is not None or full_e_ood is not None
    probe_mode = probe_e_in is not None or probe_e_ood is not None
    if full_mode and probe_mode:
        raise ValueError(
            "pass either (probe_e_in, probe_e_ood) or (full_e_in, full_e_ood), not both"
        )
    if not full_mode and not probe_mode:
        raise ValueError("must supply either (probe_e_in, probe_e_ood) or (full_e_in, full_e_ood)")

    full_in_active: np.ndarray | None = None
    full_ood_active: np.ndarray | None = None
    if full_mode:
        if full_e_in is None or full_e_ood is None:
            raise ValueError("full_e_in and full_e_ood must both be provided")
        src_pairs = _normalize_pairs(full_pairs) if full_pairs is not None else active_pairs
        src_idx = {p: j for j, p in enumerate(src_pairs)}
        missing = [p for p in active_pairs if p not in src_idx]
        if missing:
            raise ValueError(f"active_pairs {missing} missing from full_pairs {list(src_pairs)}")
        cols = [src_idx[p] for p in active_pairs]
        ei_all = np.asarray(full_e_in, dtype=np.float64)
        eo_all = np.asarray(full_e_ood, dtype=np.float64)
        _require_nonneg_finite_array(ei_all, "full_e_in")
        _require_nonneg_finite_array(eo_all, "full_e_ood")
        if ei_all.shape != (n_exp, len(src_pairs)) or eo_all.shape != (n_exp, len(src_pairs)):
            raise ValueError(
                f"full_e_in/full_e_ood shapes {ei_all.shape}/{eo_all.shape} != ({n_exp}, {len(src_pairs)})"
            )
        full_in_active = ei_all[:, cols]
        full_ood_active = eo_all[:, cols]
        i0, i1 = active_pairs.index(probe_p0), active_pairs.index(probe_p1)
        p_in = np.stack([full_in_active[:, i0], full_in_active[:, i1]], axis=1)
        p_ood = np.stack([full_ood_active[:, i0], full_ood_active[:, i1]], axis=1)
    else:
        if probe_e_in is None or probe_e_ood is None:
            raise ValueError("probe_e_in and probe_e_ood must both be provided")
        p_in = np.asarray(probe_e_in, dtype=np.float64)
        p_ood = np.asarray(probe_e_ood, dtype=np.float64)
        _require_nonneg_finite_array(p_in, "probe_e_in")
        _require_nonneg_finite_array(p_ood, "probe_e_ood")
        if p_in.shape != (n_exp, 2) or p_ood.shape != (n_exp, 2):
            raise ValueError(
                f"probe_e_in/probe_e_ood shapes {p_in.shape}/{p_ood.shape} != ({n_exp}, 2)"
            )

    t_in = trimmed_mean(p_in[:, 0], lo_frac=trim_lo, hi_frac=trim_hi)
    t_ood = trimmed_mean(p_ood[:, 0], lo_frac=trim_lo, hi_frac=trim_hi)
    d0 = (p_in[:, 0] / t_in) + lr * (p_ood[:, 0] / t_ood)
    d1 = (p_in[:, 1] / t_in) + lr * (p_ood[:, 1] / t_ood)

    cost_mat, _a_comp, b_comp = fit_two_point(d0, d1, b, active_pairs, slope=slope, write_back=True)
    tail_mask, deg_mask = select_tail(d0, d1, b_comp, tail_frac=tail_frac)
    tail_arr = np.flatnonzero(tail_mask)
    tail_idx = tuple(int(i) for i in tail_arr.tolist())
    deg_idx = tuple(int(i) for i in np.flatnonzero(deg_mask).tolist())

    measured_slope_med: float | None = None
    if tail_arr.size > 0:
        if full_in_active is not None and full_ood_active is not None:
            t_ei = full_in_active[tail_arr]
            t_eo = full_ood_active[tail_arr]
        elif measure_tail_fn is not None:
            raw_t_ei, raw_t_eo = measure_tail_fn(tail_arr, active_pairs)
            t_ei = np.asarray(raw_t_ei, dtype=np.float64)
            t_eo = np.asarray(raw_t_eo, dtype=np.float64)
        elif tail_e_in is not None and tail_e_ood is not None:
            t_ei = np.asarray(tail_e_in, dtype=np.float64)
            t_eo = np.asarray(tail_e_ood, dtype=np.float64)
        else:
            raise ValueError(
                f"tail measurement required for {int(tail_arr.size)} expert(s); "
                "supply measure_tail_fn, (tail_e_in, tail_e_ood), or (full_e_in, full_e_ood)"
            )
        _require_nonneg_finite_array(t_ei, "tail_e_in")
        _require_nonneg_finite_array(t_eo, "tail_e_ood")
        exp_t_shape = (int(tail_arr.size), len(active_pairs))
        if t_ei.shape != exp_t_shape or t_eo.shape != exp_t_shape:
            raise ValueError(
                f"tail_e_in/tail_e_ood shapes {t_ei.shape}/{t_eo.shape} != expected {exp_t_shape}"
            )
        tail_costs = (t_ei / t_in) + lr * (t_eo / t_ood)
        cost_mat[tail_arr, :] = tail_costs
        measured_slope_med = estimate_tail_slope_median(tail_costs, active_pairs)

    pidx = {p: j for j, p in enumerate(active_pairs)}
    pair_units = [2 * g + d for g, d in active_pairs]
    cold_guard_dropped = False
    choices: list[tuple[int, int]] | None = None
    opt_cost = 0.0
    n_groups = 0

    if cold_min_bits > 0 and bool(forbid.any()):
        if _subset_can_reach_exact_masked(~forbid, pair_units, u):
            infeas_val = max(INFEASIBLE_COST, float(np.max(cost_mat)) * 1e6 + INFEASIBLE_COST)
            c_guarded = np.where(forbid, infeas_val, cost_mat)
            try:
                cand_ch, cand_cost, cand_ng = enforce_max_groups_mckp(
                    c_guarded, active_pairs, u, max_groups=max_g
                )
                if any(forbid[e, pidx[ch]] for e, ch in enumerate(cand_ch)):
                    cold_guard_dropped = True
                else:
                    choices, opt_cost, n_groups = cand_ch, cand_cost, cand_ng
            except (RuntimeError, ValueError, AssertionError):
                cold_guard_dropped = True
        else:
            cold_guard_dropped = True

    if choices is None:
        choices, opt_cost, n_groups = enforce_max_groups_mckp(
            cost_mat, active_pairs, u, max_groups=max_g
        )

    ch_sha = _choices_digest(choices)
    receipt = {
        "b": int(b),
        "U": int(u),
        "n_experts": n_exp,
        "pool_name": eff_pool_name,
        "zero_probe": False,
        "tail_count": len(tail_idx),
        "degenerate_count": len(deg_idx),
        "cold_count": len(cold_idx),
        "cold_guard_dropped": bool(cold_guard_dropped),
        "cold_min_bits": int(cold_min_bits),
        "cold_tok_thresh": int(cold_tok_thresh),
        "tail_frac": float(tail_frac),
        "slope_assumed": float(slope),
        "measured_slope_median": measured_slope_med,
        "n_groups": int(n_groups),
        "choices_sha256": ch_sha,
    }
    return TwoPointAllocationResult(
        choices=choices,
        opt_cost=float(opt_cost),
        n_groups=int(n_groups),
        cost_matrix=cost_mat,
        pool_name=eff_pool_name,
        pairs=active_pairs,
        base_rate=b,
        units=u,
        tail_indices=tail_idx,
        degenerate_indices=deg_idx,
        cold_indices=cold_idx,
        cold_guard_dropped=bool(cold_guard_dropped),
        measured_slope_median=measured_slope_med,
        choices_sha256=ch_sha,
        receipt=receipt,
    )


__all__ = [
    "DEFAULT_COLD_MIN_BITS",
    "DEFAULT_COLD_TOK_THRESH",
    "DEFAULT_TAIL_FRAC",
    "DEGENERATE_B_FRAC",
    "POOL_HIGH_B",
    "POOL_LOW_B",
    "SLOPE_FALLBACK_HI",
    "SLOPE_FALLBACK_LO",
    "TWO_POINT_SLOPE",
    "TwoPointAllocationResult",
    "allocate_two_point",
    "cold_mask",
    "estimate_tail_slope_median",
    "fit_two_point",
    "select_tail",
    "select_two_point_pool",
]
