"""Pure-numpy MCKP constants, specs, pair grids, and orig/robust layer cost tables."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MAX_GROUPS_PER_LAYER = 8
DEFAULT_LAM_OOD = 0.25
INFEASIBLE_COST = 1e12
VALID_COST_MODES: tuple[str, ...] = ("orig", "pen2_only", "rob_only", "robust")
VALID_CURV_TRANSFORMS: tuple[str, ...] = ("linear", "sqrt", "log1p")
VALID_CROSS_LAYER_KINDS: tuple[str, ...] = ("qe02b_fisher",)

# Exact Wave-1 / Wave-3 decoupled SwiGLU MCKP pair grids
PAIRS_5P50: tuple[tuple[int, int], ...] = tuple((kg, kd) for kg in (5, 6) for kd in (5, 6))
PAIRS_GU4TO6_DN4TO6: tuple[tuple[int, int], ...] = tuple(
    (kg, kd) for kg in (4, 5, 6) for kd in (4, 5, 6)
)
PAIRS_4P00: tuple[tuple[int, int], ...] = tuple((kg, kd) for kg in (3, 4, 5) for kd in (4, 5, 6))
PAIRS_3P00: tuple[tuple[int, int], ...] = tuple((kg, kd) for kg in (2, 3, 4) for kd in (2, 3, 4, 5))
PAIRS_2P75: tuple[tuple[int, int], ...] = tuple((kg, kd) for kg in (2, 3, 4) for kd in (2, 3, 4))
PAIRS_4P00_NO3B: tuple[tuple[int, int], ...] = (
    (4, 4),
    (4, 5),
    (4, 6),
    (5, 5),
    (5, 6),
)
UNION_PAIRS: tuple[tuple[int, int], ...] = tuple(
    sorted(set(PAIRS_4P00) | set(PAIRS_3P00) | set(PAIRS_2P75))
)


@dataclass(frozen=True)
class CostSpec:
    cost_mode: str = "orig"
    gamma: float = 0.0
    lam_rob: float = 1.0
    pen2: float = 1.0
    n_floor: float = 512.0
    winsor_q: float | None = None
    lam_ood: float = DEFAULT_LAM_OOD
    trim_lo: float = 0.10
    trim_hi: float = 0.90


@dataclass(frozen=True)
class EnvelopeSpec:
    pool_u_range: tuple[tuple[str, int, int, int], ...]
    units_run: int | tuple[int, ...] | None = None
    lam_ood: float = DEFAULT_LAM_OOD
    max_groups: int = MAX_GROUPS_PER_LAYER


@dataclass(frozen=True)
class LayerPlan:
    choices: list[tuple[int, int]]
    opt_cost: float
    n_groups: int
    cost_matrix: np.ndarray
    cost_diag: dict[str, Any] = field(default_factory=dict)
    masked_entries: int = 0
    envelope_components: dict[str, list[int]] | None = None


@dataclass(frozen=True)
class CrossLayerSpec:
    kind: str = "qe02b_fisher"
    fisher_summary_json: str | Path = ""
    u_ref: int = 2384
    total_units: int | None = None
    u_step: int = 32
    headroom_frac: float = 0.5
    curv_transform: str = "linear"
    u_min: int | None = None
    u_max: int | None = None
    max_layer_2b_share: float | None = None


@dataclass(frozen=True)
class CrossLayerPlan:
    units_by_layer: list[int]
    total_units: int
    u_floor: int
    u_min: int
    u_max: int
    u_step: int
    layer_weights: np.ndarray
    layer_e_in_trim: np.ndarray
    layer_g_rms: np.ndarray
    dp_objective_exact: float
    dp_objective_raw: float
    summary: dict[str, Any]
    layers: dict[int, tuple[LayerPlan, str]]


def pair_grid_def(
    name: str,
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]:
    """Map canonical mechanism pair grid name -> (pairs, rates_gu, rates_dn)."""
    if name == "grid_4pair_gu5to6_dn5to6":
        return PAIRS_5P50, (5, 6), (5, 6)
    if name == "grid_9pair_gu4to6_dn4to6":
        return PAIRS_GU4TO6_DN4TO6, (4, 5, 6), (4, 5, 6)
    if name == "grid_9pair_gu3to5_dn4to6":
        return PAIRS_4P00, (3, 4, 5), (4, 5, 6)
    if name == "grid_5pair_gu4to5_dn4to6":
        return PAIRS_4P00_NO3B, (4, 5), (4, 5, 6)
    if name == "grid_9pair_gu2to4_dn2to4":
        return PAIRS_2P75, (2, 3, 4), (2, 3, 4)
    if name == "grid_17pair_gu2to5_dn2to6":
        return UNION_PAIRS, (2, 3, 4, 5), (2, 3, 4, 5, 6)
    raise ValueError(f"unknown pair_grid={name!r}")


def parse_layers(spec: str | None, n_layers: int) -> list[int] | None:
    """Parse layer selection string like '0,1,5-7' -> sorted unique list; None/'all' -> None."""
    n_l = _require_strict_int(n_layers, "n_layers", min_val=1)
    if spec is None or str(spec).strip().lower() in ("", "all"):
        return None
    out: set[int] = set()
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = (int(x) for x in tok.split("-", 1))
            if b < a:
                raise ValueError(f"bad layer range {tok!r}")
            if a < 0 or b >= n_l:
                raise ValueError(f"--layers {spec!r}: range {tok!r} out of range [0, {n_l})")
            out.update(range(a, b + 1))
        else:
            v = int(tok)
            if not 0 <= v < n_l:
                raise ValueError(f"--layers {spec!r}: layer {v} out of range [0, {n_l})")
            out.add(v)
    if not out:
        raise ValueError(f"--layers {spec!r}: empty selection")
    return sorted(out)


def parse_pool_u_range(spec: str | Sequence[Any]) -> list[tuple[str, list[int]]]:
    """Normalize string spec or [[grid, u_lo, u_hi, step], ...] / [(grid, [u...]), ...] -> [(grid, [u...]), ...]."""
    out: list[tuple[str, list[int]]] = []
    if isinstance(spec, str):
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            parts = tok.split(":")
            if len(parts) != 4:
                raise ValueError(f"pool_u_range item {tok!r} must be grid:u_lo:u_hi:step")
            name, a, b, st = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
            if a < 0 or st <= 0 or b < a:
                raise ValueError(
                    f"pool_u_range item {tok!r}: need u_lo >= 0, step > 0 and u_hi >= u_lo"
                )
            pair_grid_def(name)
            out.append((name, list(range(a, b + 1, st))))
    else:
        for item in spec:
            if isinstance(item, (list, tuple)) and len(item) == 4:
                if not isinstance(item[0], str) or not item[0]:
                    raise ValueError(
                        f"pool_u_range grid name must be a non-empty string, got {item[0]!r}"
                    )
                name = item[0]
                a = _require_strict_int(item[1], "pool_u_range u_lo", min_val=0)
                b = _require_strict_int(item[2], "pool_u_range u_hi", min_val=0)
                st = _require_strict_int(item[3], "pool_u_range step", min_val=1)
                if b < a:
                    raise ValueError(f"pool_u_range item {item!r}: need step > 0 and u_hi >= u_lo")
                pair_grid_def(name)
                out.append((name, list(range(a, b + 1, st))))
            elif (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[1], (list, tuple))
            ):
                if not isinstance(item[0], str) or not item[0]:
                    raise ValueError(
                        f"pool_u_range grid name must be a non-empty string, got {item[0]!r}"
                    )
                name = item[0]
                pair_grid_def(name)
                us = [
                    _require_strict_int(u, f"pool_u_range[{name}][{i}]", min_val=0)
                    for i, u in enumerate(item[1])
                ]
                if not us:
                    raise ValueError(f"pool_u_range item {item!r} has empty unit list")
                out.append((name, us))
            else:
                raise ValueError(f"invalid pool_u_range item: {item!r}")
    if not out:
        raise ValueError("pool_u_range is empty")
    return out


def _require_strict_int(val: Any, name: str, *, min_val: int | None = None) -> int:
    """Validate an exact integer budget/parameter, rejecting bool, floats (finite or non-finite), and strings."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got bool {val!r}")
    if isinstance(val, (float, np.floating)):
        raise ValueError(f"{name} must be an integer, got float {val!r}")
    if not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}: {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    return iv


def _require_finite_scalar(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite scalar {name}={val!r}")
    return f


def _require_finite_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"non-finite values in {name}")
    return arr


def _resolve_envelope_arg(
    spec: CostSpec,
    envelope: EnvelopeSpec | str | None,
) -> EnvelopeSpec | None:
    if isinstance(envelope, EnvelopeSpec):
        return envelope
    if envelope == "none":
        return None
    if envelope is None:
        if spec.cost_mode != "orig":
            raise ValueError(
                f"non-orig cost_mode={spec.cost_mode!r} requires an explicit EnvelopeSpec "
                "or envelope='none' to acknowledge an unmasked solve"
            )
        return None
    raise ValueError(
        f"envelope must be an EnvelopeSpec, 'none', or None (for orig), got {envelope!r}"
    )


def _resolve_and_check_read_file(
    path: str | Path,
    allowed_read_roots: Sequence[str | Path] | None = None,
    *,
    label: str = "file",
) -> Path:
    raw = Path(path).expanduser()
    try:
        real = raw.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"missing {label}: {raw}") from exc
    if not real.is_file():
        raise FileNotFoundError(f"missing {label}: {raw}")
    if allowed_read_roots is not None:
        allowed = tuple(Path(r).expanduser().resolve(strict=False) for r in allowed_read_roots)
        if not allowed or not any(real == a or real.is_relative_to(a) for a in allowed):
            raise ValueError(
                f"{label} {str(raw)!r} resolves to {str(real)!r}, "
                f"outside allowed_read_roots {[str(a) for a in allowed]}"
            )
    return real


def combine_costs(
    e_in: np.ndarray,
    e_ood: np.ndarray,
    sig_in: float,
    sig_ood: float,
    *,
    lam_ood: float = DEFAULT_LAM_OOD,
) -> np.ndarray:
    """Exact production per-layer objective: e_in/max(sig_in,1e-12) + lam_ood * e_ood/max(sig_ood,1e-12)."""
    _require_finite_array(np.asarray(e_in), "e_in")
    _require_finite_array(np.asarray(e_ood), "e_ood")
    s_in = _require_finite_scalar(sig_in, "sig_in")
    s_ood = _require_finite_scalar(sig_ood, "sig_ood")
    lo = _require_finite_scalar(lam_ood, "lam_ood")
    costs = (e_in / max(s_in, 1e-12)) + lo * (e_ood / max(s_ood, 1e-12))
    out = np.asarray(costs, dtype=np.float64)
    return _require_finite_array(out, "costs")


def _ref_pair_index(active_pairs: tuple[tuple[int, int], ...]) -> int:
    """Pick canonical lowest non-2-bit symmetric pair as anchor: (3,3) if present, else (4,4)/(5,5)."""
    for cand in ((3, 3), (4, 4), (5, 5)):
        if cand in active_pairs:
            return active_pairs.index(cand)
    non2 = [i for i, (kg, kd) in enumerate(active_pairs) if kg >= 3 and kd >= 3]
    pool = non2 if non2 else list(range(len(active_pairs)))
    return min(pool, key=lambda i: (2 * active_pairs[i][0] + active_pairs[i][1], active_pairs[i]))


def trimmed_mean(vals: np.ndarray, lo_frac: float = 0.10, hi_frac: float = 0.90) -> float:
    """Deterministic trimmed mean over sorted 1D array [lo_frac, hi_frac] with median fallback."""
    a = np.sort(np.asarray(vals, dtype=np.float64).ravel())
    n = int(a.size)
    if n == 0:
        return 1.0
    i0 = max(0, min(n - 1, math.floor(lo_frac * n)))
    i1 = max(i0 + 1, min(n, math.ceil(hi_frac * n)))
    m = float(a[i0:i1].mean())
    if not math.isfinite(m) or m <= 1e-30:
        med = float(np.median(a))
        return med if (math.isfinite(med) and med > 1e-30) else max(float(a.mean()), 1e-30)
    return m


def compute_robust_layer_costs(
    e_in: np.ndarray,
    e_ood: np.ndarray,
    sig_in: float,
    sig_ood: float,
    expert_tok_counts: np.ndarray,
    full_pairs: tuple[tuple[int, int], ...],
    active_pairs: tuple[tuple[int, int], ...],
    *,
    mode: str = "robust",
    gamma: float = 0.35,
    lam_rob: float = 1.0,
    pen2: float = 2.0,
    n_floor: float = 512.0,
    trim_lo: float = 0.10,
    trim_hi: float = 0.90,
    winsor_q: float | None = None,
    lam_ood_orig: float = DEFAULT_LAM_OOD,
    ref_pair: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute per-layer [E, P_active] MCKP cost matrix (orig, pen2_only, rob_only, robust)."""
    if mode not in VALID_COST_MODES:
        raise ValueError(f"invalid cost mode={mode!r}; expected one of {VALID_COST_MODES}")
    pidx = {tuple(int(x) for x in p): j for j, p in enumerate(full_pairs)}
    missing = [p for p in active_pairs if p not in pidx]
    if missing:
        raise ValueError(f"active_pairs {missing} not in costs pairs {list(full_pairs)}")
    cols = [pidx[p] for p in active_pairs]
    ei = np.asarray(e_in, dtype=np.float64)[:, cols].copy()
    eo = np.asarray(e_ood, dtype=np.float64)[:, cols].copy()
    cnt = np.asarray(expert_tok_counts, dtype=np.float64).ravel()
    _require_finite_array(ei, "e_in")
    _require_finite_array(eo, "e_ood")
    _require_finite_array(cnt, "expert_tok_counts")
    _require_finite_scalar(sig_in, "sig_in")
    _require_finite_scalar(sig_ood, "sig_ood")
    _require_finite_scalar(gamma, "gamma")
    _require_finite_scalar(lam_rob, "lam_rob")
    _require_finite_scalar(pen2, "pen2")
    _require_finite_scalar(n_floor, "n_floor")
    _require_finite_scalar(lam_ood_orig, "lam_ood_orig")
    if ei.shape[0] != cnt.shape[0]:
        raise ValueError(f"expert_tok_counts len {cnt.shape[0]} != e_in rows {ei.shape[0]}")

    if ref_pair is None:
        ref_col = _ref_pair_index(active_pairs)
    else:
        if not isinstance(ref_pair, (tuple, list)) or len(ref_pair) != 2:
            raise ValueError(f"ref_pair must be a (kg, kd) 2-tuple or None, got {ref_pair!r}")
        rg = _require_strict_int(ref_pair[0], "ref_pair[0]", min_val=1)
        rd = _require_strict_int(ref_pair[1], "ref_pair[1]", min_val=1)
        norm_ref = (rg, rd)
        if norm_ref not in active_pairs:
            raise ValueError(f"ref_pair={norm_ref!r} not in active_pairs {list(active_pairs)}")
        ref_col = active_pairs.index(norm_ref)
    orig_in_med = float(np.median(ei[:, ref_col] / max(float(sig_in), 1e-12)))
    orig_ood_med = float(np.median(lam_ood_orig * eo[:, ref_col] / max(float(sig_ood), 1e-12)))
    orig_ratio = orig_in_med / max(orig_ood_med, 1e-30)

    if mode in ("orig", "pen2_only"):
        c = (ei / max(float(sig_in), 1e-12)) + float(lam_ood_orig) * (
            eo / max(float(sig_ood), 1e-12)
        )
        eff_pen2 = float(pen2) if mode == "pen2_only" else 1.0
        if eff_pen2 != 1.0:
            for j, (kg, kd) in enumerate(active_pairs):
                if kg == 2 or kd == 2:
                    c[:, j] *= eff_pen2
        _require_finite_array(c, "costs")
        return c, {
            "mode": mode,
            "ref_pair": list(active_pairs[ref_col]),
            "orig_med_in_over_ood": round(orig_ratio, 6),
            "eff_pen2": eff_pen2,
        }

    eff_gamma = float(gamma) if mode == "robust" else 0.0
    eff_pen2 = float(pen2) if mode == "robust" else 1.0

    if winsor_q is not None:
        wq = float(winsor_q)
        if not (0.5 < wq < 1.0):
            raise ValueError(f"winsor_q must be in (0.5, 1.0), got {wq}")
        cap = float(np.quantile(ei[:, ref_col], wq))
        if cap > 1e-30:
            scale_e = np.minimum(1.0, cap / np.maximum(ei[:, ref_col], 1e-30))
            ei = ei * scale_e[:, None]

    if eff_gamma > 0.0:
        n_eff = np.maximum(cnt, float(n_floor))
        med_n = max(float(np.median(n_eff)), float(n_floor))
        wf = (med_n / n_eff) ** eff_gamma
        ei_w = ei * wf[:, None]
    else:
        ei_w = ei

    t_in = trimmed_mean(ei_w[:, ref_col], lo_frac=trim_lo, hi_frac=trim_hi)
    t_oo = trimmed_mean(eo[:, ref_col], lo_frac=trim_lo, hi_frac=trim_hi)
    c = (ei_w / t_in) + float(lam_rob) * (eo / t_oo)

    if eff_pen2 != 1.0:
        for j, (kg, kd) in enumerate(active_pairs):
            if kg == 2 or kd == 2:
                c[:, j] *= eff_pen2

    _require_finite_array(c, "costs")
    return c, {
        "mode": mode,
        "ref_pair": list(active_pairs[ref_col]),
        "orig_med_in_over_ood": round(orig_ratio, 6),
        "t_in": float(t_in),
        "t_ood": float(t_oo),
        "gamma": eff_gamma,
        "lam_rob": float(lam_rob),
        "pen2": eff_pen2,
        "winsor_q": winsor_q,
    }


def apply_pool_mask(
    costs: np.ndarray,
    active_pairs: tuple[tuple[int, int], ...],
    components_map: Mapping[str, set[int] | Sequence[int] | np.ndarray],
    infeas_cost: float = INFEASIBLE_COST,
) -> tuple[np.ndarray, int]:
    """Mask pairs whose (gu_k, d_k) component is absent. Fails closed if any expert has 0 feasible pairs."""
    c = np.asarray(costs, dtype=np.float64).copy()
    n_exp, n_p = c.shape
    if n_p != len(active_pairs):
        raise ValueError(f"costs cols {n_p} != len(active_pairs) {len(active_pairs)}")
    comp_sets: dict[str, set[int]] = {
        k: {_require_strict_int(x, f"components_map[{k!r}]", min_val=0) for x in v}
        for k, v in components_map.items()
    }
    empty: set[int] = set()
    masked_entries = 0
    for e in range(n_exp):
        n_ok = 0
        for j, (kg, kd) in enumerate(active_pairs):
            if e in comp_sets.get(f"gu{int(kg)}", empty) and e in comp_sets.get(
                f"d{int(kd)}", empty
            ):
                n_ok += 1
            else:
                c[e, j] = float(infeas_cost)
                masked_entries += 1
        if n_ok == 0:
            raise RuntimeError(
                f"pool mask fail-closed: expert {e} has 0 feasible pairs in {list(active_pairs)}"
            )
    return c, masked_entries
