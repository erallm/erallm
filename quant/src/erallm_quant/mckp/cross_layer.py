"""QE-02b homologous cross-layer Fisher-curvature budget allocation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .costs import (
    INFEASIBLE_COST,
    MAX_GROUPS_PER_LAYER,
    CostSpec,
    CrossLayerPlan,
    CrossLayerSpec,
    EnvelopeSpec,
    LayerPlan,
    _ref_pair_index,
    _require_finite_array,
    _require_strict_int,
    _resolve_and_check_read_file,
    _resolve_envelope_arg,
    apply_pool_mask,
    combine_costs,
    compute_robust_layer_costs,
    pair_grid_def,
    parse_pool_u_range,
    trimmed_mean,
)
from .layers import (
    _read_checked_npz_and_sha,
)
from .solver import (
    enforce_max_groups_mckp,
    envelope_mask,
    layer_2bit_param_share,
)


def compute_layer_weights(
    n_layers: int,
    *,
    mode: str = "log_sens",
    sensitivity: Sequence[float] | np.ndarray | None = None,
    g_rms: Sequence[float] | np.ndarray | None = None,
    power: float = 0.3,
) -> np.ndarray:
    """Parameter-free cross-layer importance weights (or `pow_sens` reference), normalized to mean 1.0."""
    if mode == "uniform":
        return np.ones(n_layers, dtype=np.float64)
    if mode in ("log_sens", "pow_sens"):
        if sensitivity is None:
            raise ValueError(f"weight mode={mode!r} requires sensitivity vector")
        s = np.asarray(sensitivity, dtype=np.float64)
        if s.shape != (n_layers,) or not bool(np.isfinite(s).all()) or bool((s <= 0.0).any()):
            raise ValueError(f"invalid sensitivity vector: shape={s.shape}")
        w = np.log1p(s / float(s.min())) if mode == "log_sens" else np.power(s, float(power))
        return w / float(w.mean())
    if mode == "g_rms":
        if g_rms is None:
            raise ValueError("weight mode='g_rms' requires layer_g_rms vector")
        g = np.asarray(g_rms, dtype=np.float64)
        if g.shape != (n_layers,) or not bool(np.isfinite(g).all()) or bool((g <= 0.0).any()):
            raise ValueError(f"invalid g_rms vector: shape={g.shape}")
        return g / float(g.mean())
    raise ValueError(f"unknown weight mode={mode!r}")


def compute_fisher_curvature_weights(
    g_rms: np.ndarray | Sequence[float],
    e_in_trim: np.ndarray | Sequence[float],
    *,
    transform: str = "linear",
) -> np.ndarray:
    """Compute normalized per-layer QE-02b Fisher curvature weights `w_l` (mean = 1.0)."""
    g = np.asarray(g_rms, dtype=np.float64)
    et = np.asarray(e_in_trim, dtype=np.float64)
    if g.ndim != 1 or g.shape != et.shape:
        raise ValueError(f"shape mismatch: g_rms={g.shape}, e_in_trim={et.shape}")
    if not (bool(np.isfinite(g).all()) and bool(np.isfinite(et).all())):
        raise ValueError("non-finite g_rms or e_in_trim")
    if bool((g <= 0.0).any()) or bool((et <= 0.0).any()):
        raise ValueError("g_rms and e_in_trim must be strictly positive")

    raw = (g**2) * et
    if transform == "linear":
        w = raw
    elif transform == "sqrt":
        w = np.sqrt(raw)
    elif transform == "log1p":
        w = np.log1p(raw / float(raw.min()))
    else:
        raise ValueError(f"invalid transform={transform!r}; expected linear|sqrt|log1p")
    return w / float(w.mean())


def auto_homologous_u_bounds(
    n_exp: int,
    active_pairs: tuple[tuple[int, int], ...],
    u_ref: int,
    *,
    step: int = 32,
    headroom_frac: float = 0.5,
    pool_u_lo: int | None = None,
    pool_u_hi: int | None = None,
) -> tuple[int, int, int]:
    """Derive homologous zero-cliff bounds `(u_floor, u_min, u_max)` on `step` grid aligned to `u_ref`."""
    n_exp = _require_strict_int(n_exp, "n_exp", min_val=1)
    u_ref = _require_strict_int(u_ref, "u_ref", min_val=0)
    step = _require_strict_int(step, "step", min_val=1)
    if pool_u_lo is not None:
        pool_u_lo = _require_strict_int(pool_u_lo, "pool_u_lo", min_val=0)
    if pool_u_hi is not None:
        pool_u_hi = _require_strict_int(pool_u_hi, "pool_u_hi", min_val=0)
    ks = sorted({int(p[0]) for p in active_pairs if int(p[0]) >= 3 and int(p[1]) >= 3})
    if not ks:
        ks = [min(int(p[0]) for p in active_pairs)]
    k_floor = ks[0]
    u_floor = int(n_exp) * 3 * k_floor
    if u_ref < u_floor:
        raise ValueError(f"u_ref={u_ref} < zero-cliff u_floor={u_floor}")
    spare = u_ref - u_floor
    target_min = u_floor + headroom_frac * spare
    n_down = max(0, math.floor((u_ref - target_min) / float(step)))
    u_min = u_ref - n_down * step
    if spare >= step and u_min <= u_floor:
        u_min = u_ref - max(0, ((spare - 1) // step)) * step
    max_pair_u = max(2 * kg + kd for kg, kd in active_pairs)
    hard_hi = int(n_exp) * max_pair_u
    n_up = max(4, 3 * max(1, n_down))
    u_max = u_ref + n_up * step
    if pool_u_hi is not None:
        u_max = min(u_max, int(pool_u_hi))
    u_max = min(u_max, hard_hi)
    u_max = u_min + ((u_max - u_min) // step) * step
    if pool_u_lo is not None:
        while u_min < int(pool_u_lo) and u_min + step <= u_ref:
            u_min += step
    if u_max < u_ref:
        u_max = u_ref
    return u_floor, int(u_min), int(u_max)


def solve_homologous_cross_layer(
    layer_costs: Sequence[np.ndarray],
    active_pairs: tuple[tuple[int, int], ...],
    layer_weights: np.ndarray | Sequence[float],
    total_units: int,
    u_ref: int,
    u_min: int,
    u_max: int,
    *,
    step: int = 32,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    max_layer_2b_share: float | None = None,
    pool_components_by_layer: Sequence[Mapping[str, set[int] | Sequence[int] | np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Exact cross-layer integer DP with <=max_groups per layer, optional 2-bit ceiling, and pool verification."""
    total_units = _require_strict_int(total_units, "total_units", min_val=0)
    u_ref = _require_strict_int(u_ref, "u_ref", min_val=0)
    u_min = _require_strict_int(u_min, "u_min", min_val=0)
    u_max = _require_strict_int(u_max, "u_max", min_val=0)
    step = _require_strict_int(step, "step", min_val=1)
    max_groups = _require_strict_int(max_groups, "max_groups", min_val=1)
    n_layers = len(layer_costs)
    w = np.asarray(layer_weights, dtype=np.float64)
    if w.shape != (n_layers,) or not bool(np.isfinite(w).all()) or bool((w < 0.0).any()):
        raise ValueError(f"invalid layer_weights shape={w.shape}")
    if step <= 0 or (u_max - u_min) % step != 0 or (total_units - n_layers * u_min) % step != 0:
        raise ValueError(f"grid misalignment: total={total_units}, [{u_min},{u_max}], step={step}")

    grid = np.arange(u_min, u_max + 1, step, dtype=np.int64)
    n_grid = int(grid.size)
    target_g = (int(total_units) - n_layers * int(u_min)) // int(step)
    if target_g < 0 or target_g > n_layers * (n_grid - 1):
        raise ValueError(
            f"infeasible total_units={total_units} for {n_layers} layers in [{u_min},{u_max}]"
        )

    kl_curves = np.full((n_layers, n_grid), np.inf, dtype=np.float64)
    sol_cache: list[dict[int, tuple[list[tuple[int, int]], float, int, float]]] = []
    pruned_2b_states = 0
    pidx = {tuple(int(x) for x in p): j for j, p in enumerate(active_pairs)}
    empty: set[int] = set()

    for l_idx in range(n_layers):
        c_l = _require_finite_array(
            np.asarray(layer_costs[l_idx], dtype=np.float64), f"layer_costs[{l_idx}]"
        )
        cm_l: dict[str, set[int]] | None = None
        if pool_components_by_layer is not None:
            cm_raw = pool_components_by_layer[l_idx]
            cm_l = {
                k: {
                    _require_strict_int(x, f"pool_components[{l_idx}][{k!r}]", min_val=0) for x in v
                }
                for k, v in cm_raw.items()
            }
        ch_ref, j_ref, _ = enforce_max_groups_mckp(
            c_l, active_pairs, int(u_ref), max_groups=max_groups
        )
        if sum(2 * kg + kd for kg, kd in ch_ref) != int(u_ref):
            raise RuntimeError(f"L{l_idx:02d}: reference solution failed exact u_ref={u_ref}")
        if (
            not math.isfinite(j_ref)
            or j_ref <= 1e-30
            or j_ref >= INFEASIBLE_COST * 0.5
            or any(float(c_l[e, pidx[p]]) >= INFEASIBLE_COST * 0.5 for e, p in enumerate(ch_ref))
        ):
            raise RuntimeError(
                f"L{l_idx:02d}: infeasible or degenerate j_ref={j_ref} at u_ref={u_ref}"
            )
        if cm_l is not None:
            ref_misses = sum(
                1
                for e, (kg, kd) in enumerate(ch_ref)
                if e not in cm_l.get(f"gu{int(kg)}", empty)
                or e not in cm_l.get(f"d{int(kd)}", empty)
            )
            if ref_misses > 0:
                raise RuntimeError(
                    f"L{l_idx:02d}: reference solution at u_ref={u_ref} has {ref_misses} choice(s) outside pool"
                )
        smap: dict[int, tuple[list[tuple[int, int]], float, int, float]] = {}
        for gi, u_val in enumerate(grid.tolist()):
            try:
                ch, opt_c, ng = enforce_max_groups_mckp(
                    c_l, active_pairs, int(u_val), max_groups=max_groups
                )
            except Exception:
                continue
            if sum(2 * kg + kd for kg, kd in ch) != int(u_val):
                continue
            if opt_c >= INFEASIBLE_COST * 0.5 or any(
                float(c_l[e, pidx[p]]) >= INFEASIBLE_COST * 0.5 for e, p in enumerate(ch)
            ):
                continue
            if cm_l is not None and any(
                e not in cm_l.get(f"gu{int(kg)}", empty) or e not in cm_l.get(f"d{int(kd)}", empty)
                for e, (kg, kd) in enumerate(ch)
            ):
                continue
            b2 = layer_2bit_param_share(ch)
            if max_layer_2b_share is not None and b2 > float(max_layer_2b_share) + 1e-12:
                pruned_2b_states += 1
                continue
            smap[int(u_val)] = (ch, float(opt_c), int(ng), float(b2))
            kl_curves[l_idx, gi] = float(w[l_idx]) * (float(opt_c) / float(j_ref))
        sol_cache.append(smap)

    dp = np.full((n_layers + 1, target_g + 1), np.inf, dtype=np.float64)
    back = np.full((n_layers, target_g + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    max_step_g = n_grid - 1
    for l_idx in range(n_layers):
        hi_prev = min(l_idx * max_step_g, target_g)
        for g in range(n_grid):
            v = float(kl_curves[l_idx, g])
            if not math.isfinite(v):
                continue
            src_end = min(hi_prev, target_g - g) + 1
            if src_end <= 0:
                continue
            cand = dp[l_idx, :src_end] + v
            dst = dp[l_idx + 1, g : g + src_end]
            better = cand < dst
            if bool(better.any()):
                dst[better] = cand[better]
                back[l_idx, g : g + src_end][better] = g

    dp_obj_raw = float(dp[n_layers, target_g])
    if not math.isfinite(dp_obj_raw):
        raise RuntimeError(
            f"Homologous cross-layer DP infeasible (total={total_units}, [{u_min},{u_max}], max_layer_2b_share={max_layer_2b_share})"
        )

    units_by_layer = [0] * n_layers
    cur = target_g
    for l_idx in range(n_layers - 1, -1, -1):
        g = int(back[l_idx, cur])
        if g < 0:
            raise RuntimeError(f"DP backtrack failed at L{l_idx:02d}")
        units_by_layer[l_idx] = int(grid[g])
        cur -= g
    if cur != 0 or sum(units_by_layer) != int(total_units):
        raise AssertionError(f"budget mismatch: sum={sum(units_by_layer)} != {total_units}")

    choices_by_layer: list[list[tuple[int, int]]] = []
    opt_costs_by_layer: list[float] = []
    n_groups_by_layer: list[int] = []
    b2_by_layer: list[float] = []
    pool_misses = 0
    empty: set[int] = set()
    for l_idx, u_l in enumerate(units_by_layer):
        ch, opt_c, ng, b2 = sol_cache[l_idx][u_l]
        if ng > max_groups:
            raise AssertionError(f"L{l_idx:02d} n_groups={ng} > max_groups={max_groups}")
        if pool_components_by_layer is not None:
            cm_raw = pool_components_by_layer[l_idx]
            cm = {
                k: {
                    _require_strict_int(x, f"pool_components[{l_idx}][{k!r}]", min_val=0) for x in v
                }
                for k, v in cm_raw.items()
            }
            for e, (kg, kd) in enumerate(ch):
                if e not in cm.get(f"gu{int(kg)}", empty) or e not in cm.get(f"d{int(kd)}", empty):
                    pool_misses += 1
        choices_by_layer.append(ch)
        opt_costs_by_layer.append(float(opt_c))
        n_groups_by_layer.append(ng)
        b2_by_layer.append(round(b2, 6))

    if pool_misses > 0:
        raise RuntimeError(f"pool_misses={pool_misses} after masked solve")

    u_arr = np.asarray(units_by_layer, dtype=np.float64)
    return {
        "units_by_layer": units_by_layer,
        "total_units": int(sum(units_by_layer)),
        "pairs": [list(p) for p in active_pairs],
        "u_min": int(u_min),
        "u_max": int(u_max),
        "u_step": int(step),
        "u_min_actual": int(min(units_by_layer)),
        "u_max_actual": int(max(units_by_layer)),
        "n_groups_by_layer": n_groups_by_layer,
        "max_groups_actual": int(max(n_groups_by_layer)),
        "per_layer_2b_param_share": b2_by_layer,
        "mean_2b_param_share": round(float(np.mean(b2_by_layer)), 6),
        "late_2b_param_share": round(float(np.mean(b2_by_layer[n_layers // 2 :])), 6),
        "max_2b_param_share": round(float(max(b2_by_layer)), 6),
        "quarter_mean_units": [
            round(float(u_arr[0:10].mean()), 2),
            round(float(u_arr[10:20].mean()), 2),
            round(float(u_arr[20:30].mean()), 2),
            round(float(u_arr[30:40].mean()), 2),
        ]
        if n_layers == 40
        else [],
        "pruned_2b_states": int(pruned_2b_states),
        "pool_misses": int(pool_misses),
        "dp_objective_exact": round(dp_obj_raw, 8),
        "dp_objective_raw": dp_obj_raw,
        "opt_costs_by_layer": opt_costs_by_layer,
        "choices_by_layer": choices_by_layer,
    }


def load_fisher_layer_g_rms(
    fisher_summary_json: str | Path,
    n_layers: int,
    *,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> np.ndarray:
    """Read per-layer `layer_g_rms` vector [L00..L{n_layers-1}] from fisher_summary.json."""
    n_l = _require_strict_int(n_layers, "n_layers", min_val=1)
    real = _resolve_and_check_read_file(
        fisher_summary_json, allowed_read_roots, label="fisher_summary_json"
    )
    fsum = json.loads(real.read_text(encoding="utf-8"))
    if "layer_g_rms" not in fsum or not isinstance(fsum["layer_g_rms"], Mapping):
        raise ValueError(f"fisher_summary_json {real} missing 'layer_g_rms' mapping")
    lg = fsum["layer_g_rms"]
    vals: list[float] = []
    for l_idx in range(n_l):
        raw_v = lg[f"L{l_idx:02d}"]
        if isinstance(raw_v, (bool, np.bool_)) or not isinstance(
            raw_v, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"fisher_summary_json layer_g_rms['L{l_idx:02d}'] must be a number, got {raw_v!r}"
            )
        vals.append(float(raw_v))
    out = np.array(vals, dtype=np.float64)
    return _require_finite_array(out, "layer_g_rms")


def allocate_cross_layer_qe02b(
    costs_dir: str | Path,
    n_layers: int,
    grid_name: str,
    cross_layer: CrossLayerSpec,
    *,
    cost: CostSpec | None = None,
    envelope: EnvelopeSpec | str | None = None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> CrossLayerPlan:
    """Run QE-02b Fisher curvature cross-layer DP + per-layer choices in-process from mckp_costs alone."""
    if cross_layer.kind != "qe02b_fisher":
        raise ValueError(f"unknown cross_layer.kind={cross_layer.kind!r}; expected 'qe02b_fisher'")
    spec = cost if cost is not None else CostSpec()
    eff_env = _resolve_envelope_arg(spec, envelope)
    cdir = Path(costs_dir).expanduser()
    eff_costs_roots: Sequence[str | Path] = (
        allowed_read_roots if allowed_read_roots is not None else (cdir.resolve(strict=False),)
    )
    n_l = _require_strict_int(n_layers, "n_layers", min_val=1)
    active_pairs: tuple[tuple[int, int], ...] = tuple(
        (int(p[0]), int(p[1])) for p in pair_grid_def(grid_name)[0]
    )
    ref_pair = active_pairs[_ref_pair_index(active_pairs)]
    g_rms = load_fisher_layer_g_rms(
        cross_layer.fisher_summary_json,
        n_l,
        allowed_read_roots=allowed_read_roots,
    )

    inferred_lo: int | None = None
    inferred_hi: int | None = None
    if eff_env is not None:
        all_u = [u for _, us in parse_pool_u_range(eff_env.pool_u_range) for u in us]
        if all_u:
            inferred_lo, inferred_hi = min(all_u), max(all_u)

    layer_costs: list[np.ndarray] = []
    cost_diags: list[dict[str, Any]] = []
    masked_counts: list[int] = []
    env_comps_list: list[dict[str, list[int]]] = []
    costs_shas: list[str] = []
    e_in_trim = np.zeros((n_l,), dtype=np.float64)
    n_exp = 0

    for l_idx in range(n_l):
        cp = cdir / f"mckp_costs_L{l_idx:02d}.npz"
        (e_in, e_ood, sig_in, sig_ood, counts, fpairs), digest = _read_checked_npz_and_sha(
            cp,
            eff_costs_roots,
            label=f"costs file L{l_idx:02d}",
        )
        costs_shas.append(digest)
        pidx = {p: j for j, p in enumerate(fpairs)}
        if ref_pair not in pidx:
            raise ValueError(f"L{l_idx:02d}: ref_pair={ref_pair} not in pairs {list(fpairs)}")
        ei_raw = np.asarray(e_in, dtype=np.float64)
        n_exp = int(ei_raw.shape[0])
        e_in_trim[l_idx] = trimmed_mean(ei_raw[:, pidx[ref_pair]], lo_frac=0.10, hi_frac=0.90)
        c_l, c_diag = compute_robust_layer_costs(
            e_in,
            e_ood,
            sig_in,
            sig_ood,
            counts,
            fpairs,
            active_pairs,
            mode=spec.cost_mode,
            gamma=spec.gamma,
            lam_rob=spec.lam_rob,
            pen2=spec.pen2,
            n_floor=spec.n_floor,
            trim_lo=spec.trim_lo,
            trim_hi=spec.trim_hi,
            winsor_q=spec.winsor_q,
            lam_ood_orig=spec.lam_ood,
        )
        masked_n = 0
        if eff_env is not None:
            orig_full = combine_costs(e_in, e_ood, sig_in, sig_ood, lam_ood=eff_env.lam_ood)
            if isinstance(eff_env.units_run, (tuple, list)):
                u_run: int | None = _require_strict_int(
                    eff_env.units_run[l_idx], f"envelope.units_run[{l_idx}]", min_val=0
                )
            else:
                u_run = (
                    _require_strict_int(eff_env.units_run, "envelope.units_run", min_val=0)
                    if eff_env.units_run is not None
                    else None
                )
            env_max_g = _require_strict_int(eff_env.max_groups, "envelope.max_groups", min_val=1)
            env_comps = envelope_mask(
                orig_full,
                fpairs,
                eff_env.pool_u_range,
                units_run=u_run,
                max_groups=env_max_g,
            )
            c_l, masked_n = apply_pool_mask(c_l, active_pairs, env_comps)
            env_comps_list.append(env_comps)
        layer_costs.append(c_l)
        cost_diags.append(c_diag)
        masked_counts.append(int(masked_n))

    weights = compute_fisher_curvature_weights(
        g_rms, e_in_trim, transform=str(cross_layer.curv_transform)
    )
    u_ref = _require_strict_int(cross_layer.u_ref, "cross_layer.u_ref", min_val=0)
    total_units = (
        _require_strict_int(cross_layer.total_units, "cross_layer.total_units", min_val=0)
        if cross_layer.total_units is not None
        else n_l * u_ref
    )
    u_step_i = _require_strict_int(cross_layer.u_step, "cross_layer.u_step", min_val=1)
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    u_floor, auto_min, auto_max = auto_homologous_u_bounds(
        n_exp,
        active_pairs,
        u_ref,
        step=u_step_i,
        headroom_frac=float(cross_layer.headroom_frac),
        pool_u_lo=inferred_lo,
        pool_u_hi=inferred_hi,
    )
    u_min = (
        _require_strict_int(cross_layer.u_min, "cross_layer.u_min", min_val=0)
        if cross_layer.u_min is not None
        else auto_min
    )
    u_max = (
        _require_strict_int(cross_layer.u_max, "cross_layer.u_max", min_val=0)
        if cross_layer.u_max is not None
        else auto_max
    )

    comps_arg = env_comps_list if eff_env is not None else None
    sol = solve_homologous_cross_layer(
        layer_costs,
        active_pairs,
        weights,
        total_units,
        u_ref,
        u_min,
        u_max,
        step=u_step_i,
        max_groups=max_g,
        max_layer_2b_share=cross_layer.max_layer_2b_share,
        pool_components_by_layer=comps_arg,
    )

    u_arr = np.asarray(sol["units_by_layer"], dtype=np.float64)
    qsa_mask = np.array([(l_i % 4) == 3 for l_i in range(n_l)], dtype=bool)
    summary = {
        k: v
        for k, v in sol.items()
        if k not in ("choices_by_layer", "opt_costs_by_layer", "dp_objective_raw")
    }
    summary.update(
        {
            "kind": cross_layer.kind,
            "pair_grid": str(grid_name),
            "ref_pair_for_e_in_trim": list(ref_pair),
            "curv_transform": str(cross_layer.curv_transform),
            "u_floor_zero_cliff": int(u_floor),
            "u_ref": int(u_ref),
            "max_layer_2b_share": cross_layer.max_layer_2b_share,
            "pool_masked": bool(eff_env is not None),
            "qsa_mean_units": round(float(u_arr[qsa_mask].mean()), 2)
            if bool(qsa_mask.any())
            else None,
            "gdn_mean_units": round(float(u_arr[~qsa_mask].mean()), 2)
            if bool((~qsa_mask).any())
            else None,
            "early_2b_param_share": round(
                float(np.mean(sol["per_layer_2b_param_share"][: max(1, n_l // 4)])), 6
            ),
            "layer_weights": [round(float(x), 6) for x in weights.tolist()],
            "layer_e_in_trim": [round(float(x), 4) for x in e_in_trim.tolist()],
            "layer_g_rms": [round(float(x), 6) for x in g_rms.tolist()],
        }
    )

    layers_out: dict[int, tuple[LayerPlan, str]] = {}
    for l_idx in range(n_l):
        lp = LayerPlan(
            choices=[(int(p[0]), int(p[1])) for p in sol["choices_by_layer"][l_idx]],
            opt_cost=float(sol["opt_costs_by_layer"][l_idx]),
            n_groups=int(sol["n_groups_by_layer"][l_idx]),
            cost_matrix=layer_costs[l_idx],
            cost_diag=cost_diags[l_idx],
            masked_entries=masked_counts[l_idx],
            envelope_components=(env_comps_list[l_idx] if eff_env is not None else None),
        )
        layers_out[l_idx] = (lp, costs_shas[l_idx])

    return CrossLayerPlan(
        units_by_layer=list(sol["units_by_layer"]),
        total_units=int(sol["total_units"]),
        u_floor=int(u_floor),
        u_min=int(u_min),
        u_max=int(u_max),
        u_step=int(cross_layer.u_step),
        layer_weights=weights,
        layer_e_in_trim=e_in_trim,
        layer_g_rms=g_rms,
        dp_objective_exact=float(sol["dp_objective_exact"]),
        dp_objective_raw=float(sol["dp_objective_raw"]),
        summary=summary,
        layers=layers_out,
    )
