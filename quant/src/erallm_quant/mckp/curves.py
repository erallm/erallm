"""All-budget DP cost curves and cross-layer unit allocation (`solve_cross_layer_unit_allocation`)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .costs import (
    MAX_GROUPS_PER_LAYER,
    _require_finite_array,
    _require_strict_int,
)
from .solver import enforce_max_groups_mckp, solve_mckp_pairs_dp


def solve_mckp_all_budgets_dp(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    u_min: int,
    u_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass exact MCKP DP returning optimal cost for every total budget U in [u_min, u_max]."""
    u_min = _require_strict_int(u_min, "u_min", min_val=0)
    u_max = _require_strict_int(u_max, "u_max", min_val=0)
    c = _require_finite_array(np.asarray(costs, dtype=np.float64), "costs")
    if c.ndim != 2:
        raise ValueError(f"costs must be 2D [E, P], got shape {c.shape}")
    n_exp, n_p = int(c.shape[0]), int(c.shape[1])
    if n_p != len(pairs):
        raise ValueError(f"costs cols {n_p} != len(pairs) {len(pairs)}")
    u_vals = np.array([2 * int(kg) + int(kd) for kg, kd in pairs], dtype=np.int64)
    lo_each, hi_each = int(u_vals.min()), int(u_vals.max())
    if u_min < n_exp * lo_each or u_max > n_exp * hi_each or u_min > u_max:
        raise ValueError(
            f"budget range [{u_min}, {u_max}] outside feasible [{n_exp * lo_each}, {n_exp * hi_each}]"
        )

    shift = n_exp * lo_each
    max_s = int(u_max) - shift
    du = u_vals - lo_each
    dp = np.full((max_s + 1,), np.inf, dtype=np.float64)
    dp[0] = 0.0

    for e in range(n_exp):
        hi_prev = min(e * (hi_each - lo_each), max_s)
        hi_cur = min((e + 1) * (hi_each - lo_each), max_s)
        nxt = np.full((max_s + 1,), np.inf, dtype=np.float64)
        for p_i in range(n_p):
            d_i = int(du[p_i])
            if d_i > hi_cur:
                continue
            src_end = min(hi_prev, max_s - d_i) + 1
            cand = dp[:src_end] + c[e, p_i]
            dst = nxt[d_i : d_i + src_end]
            np.minimum(dst, cand, out=dst)
        dp = nxt

    grid = np.arange(int(u_min), int(u_max) + 1, dtype=np.int64)
    return dp[grid - shift].copy(), grid


def _exact_max_groups_curve(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    u_min: int,
    u_max: int,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> tuple[np.ndarray, list[tuple[int, ...]], np.ndarray]:
    """Compute exact minimum-cost curve over [u_min, u_max] subject to <= max_groups active pairs."""
    u_min = _require_strict_int(u_min, "u_min", min_val=0)
    u_max = _require_strict_int(u_max, "u_max", min_val=0)
    max_groups = _require_strict_int(max_groups, "max_groups", min_val=1)
    c = _require_finite_array(np.asarray(costs, dtype=np.float64), "costs")
    n_p = len(pairs)
    n_u = int(u_max) - int(u_min) + 1
    if n_p <= max_groups:
        c_full, _ = solve_mckp_all_budgets_dp(c, pairs, u_min, u_max)
        return c_full, [tuple(range(n_p))], np.zeros((n_u,), dtype=np.int32)

    n_comb = math.comb(n_p, max_groups)
    if n_comb <= 64:
        subsets = list(itertools.combinations(range(n_p), max_groups))
        n_exp = int(c.shape[0])
        best_c = np.full((n_u,), np.inf, dtype=np.float64)
        best_idx = np.full((n_u,), -1, dtype=np.int32)
        for s_i, sub in enumerate(subsets):
            sub_pairs = tuple(pairs[i] for i in sub)
            sub_u = [2 * kg + kd for kg, kd in sub_pairs]
            lo_s = max(int(u_min), n_exp * min(sub_u))
            hi_s = min(int(u_max), n_exp * max(sub_u))
            if lo_s > hi_s:
                continue
            sub_costs = c[:, list(sub)]
            c_sub, _ = solve_mckp_all_budgets_dp(sub_costs, sub_pairs, lo_s, hi_s)
            o0, o1 = lo_s - int(u_min), hi_s - int(u_min) + 1
            sl_c = best_c[o0:o1]
            better = c_sub < sl_c
            if bool(better.any()):
                sl_c[better] = c_sub[better]
                best_idx[o0:o1][better] = s_i
        return best_c, subsets, best_idx

    c_full, _ = solve_mckp_all_budgets_dp(c, pairs, u_min, u_max)
    return c_full, [tuple(range(n_p))], np.full((n_u,), -1, dtype=np.int32)


def solve_cross_layer_unit_allocation(
    layer_costs: Sequence[np.ndarray],
    pairs: tuple[tuple[int, int], ...],
    layer_sensitivities: np.ndarray | Sequence[float],
    total_units: int,
    u_ref_per_layer: int,
    u_min: int,
    u_max: int,
    step: int = 16,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> dict[str, Any]:
    """Exact global cross-layer bit allocation DP minimizing sum_l S_l * (J_l^(<=G)(U_l) / J_l^(<=G)(U_ref))."""
    total_units = _require_strict_int(total_units, "total_units", min_val=0)
    u_ref_per_layer = _require_strict_int(u_ref_per_layer, "u_ref_per_layer", min_val=0)
    u_min = _require_strict_int(u_min, "u_min", min_val=0)
    u_max = _require_strict_int(u_max, "u_max", min_val=0)
    step = _require_strict_int(step, "step", min_val=1)
    max_groups = _require_strict_int(max_groups, "max_groups", min_val=1)
    n_layers = len(layer_costs)
    if n_layers < 1:
        raise ValueError("layer_costs must be non-empty")
    checked_costs = [
        _require_finite_array(np.asarray(lc, dtype=np.float64), f"layer_costs[{l_i}]")
        for l_i, lc in enumerate(layer_costs)
    ]
    sens = np.asarray(layer_sensitivities, dtype=np.float64)
    if sens.shape != (n_layers,) or not bool(np.isfinite(sens).all()) or bool((sens < 0.0).any()):
        raise ValueError(f"Invalid layer_sensitivities: shape={sens.shape}")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    if (u_max - u_min) % step != 0:
        raise ValueError(f"u_max - u_min ({u_max - u_min}) must be divisible by step={step}")
    if (total_units - n_layers * u_min) % step != 0:
        raise ValueError(
            f"total_units - n_layers*u_min ({total_units - n_layers * u_min}) must be divisible by step={step}"
        )

    n_grid = (u_max - u_min) // step + 1
    target_g = (total_units - n_layers * u_min) // step
    if target_g < 0 or target_g > n_layers * (n_grid - 1):
        raise ValueError(
            f"total_units={total_units} infeasible for {n_layers} layers in [{u_min}, {u_max}]"
        )
    if not (u_min <= u_ref_per_layer <= u_max):
        raise ValueError(f"u_ref_per_layer={u_ref_per_layer} outside [{u_min}, {u_max}]")

    grid_vals = np.arange(u_min, u_max + 1, step, dtype=np.int64)
    kl_curves = np.empty((n_layers, n_grid), dtype=np.float64)
    j_ref_list: list[float] = []
    use_direct_grid = (len(pairs) > max_groups) and (math.comb(len(pairs), max_groups) > 64)
    subsets_by_layer: list[list[tuple[int, ...]]] = []
    best_sub_idx_by_layer: list[np.ndarray] = []
    direct_grid_sols: list[dict[int, tuple[list[tuple[int, int]], float, int]]] = []
    for l_idx in range(n_layers):
        if use_direct_grid:
            sol_map: dict[int, tuple[list[tuple[int, int]], float, int]] = {}
            c_step = np.full((n_grid,), np.inf, dtype=np.float64)
            for gi, u_val in enumerate(grid_vals.tolist()):
                try:
                    ch_g, opt_g, ng_g = enforce_max_groups_mckp(
                        checked_costs[l_idx], pairs, int(u_val), max_groups=max_groups
                    )
                    c_step[gi] = float(opt_g)
                    sol_map[int(u_val)] = (ch_g, float(opt_g), int(ng_g))
                except Exception:
                    c_step[gi] = np.inf
            if int(u_ref_per_layer) in sol_map:
                j_ref = sol_map[int(u_ref_per_layer)][1]
            else:
                _, opt_ref, _ = enforce_max_groups_mckp(
                    checked_costs[l_idx], pairs, int(u_ref_per_layer), max_groups=max_groups
                )
                j_ref = float(opt_ref)
            direct_grid_sols.append(sol_map)
            j_ref_list.append(j_ref)
        else:
            c_full, subsets_l, best_sub_l = _exact_max_groups_curve(
                checked_costs[l_idx], pairs, u_min, u_max, max_groups=max_groups
            )
            subsets_by_layer.append(subsets_l)
            best_sub_idx_by_layer.append(best_sub_l)
            j_ref = float(c_full[u_ref_per_layer - u_min])
            j_ref_list.append(j_ref)
            c_step = c_full[::step]
        if j_ref <= 1e-30 or not math.isfinite(j_ref):
            kl_curves[l_idx] = 0.0
        else:
            kl_curves[l_idx] = float(sens[l_idx]) * (c_step / j_ref)

    dp = np.full((n_layers + 1, target_g + 1), np.inf, dtype=np.float64)
    back = np.full((n_layers, target_g + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0
    max_step_g = n_grid - 1
    for l_idx in range(n_layers):
        hi_prev = min(l_idx * max_step_g, target_g)
        for g in range(n_grid):
            if not math.isfinite(float(kl_curves[l_idx, g])):
                continue
            src_end = min(hi_prev, target_g - g) + 1
            if src_end <= 0:
                continue
            cand = dp[l_idx, :src_end] + kl_curves[l_idx, g]
            dst_slice = dp[l_idx + 1, g : g + src_end]
            better = cand < dst_slice
            if bool(better.any()):
                dst_slice[better] = cand[better]
                back[l_idx, g : g + src_end][better] = g

    if not math.isfinite(float(dp[n_layers, target_g])):
        raise RuntimeError("Global cross-layer DP failed to reach finite solution")

    units_by_layer: list[int] = [0] * n_layers
    cur_g = target_g
    for l_idx in range(n_layers - 1, -1, -1):
        g = int(back[l_idx, cur_g])
        if g < 0:
            raise RuntimeError(f"Cross-layer DP backtrack failed at layer {l_idx}")
        units_by_layer[l_idx] = int(grid_vals[g])
        cur_g -= g
    if cur_g != 0 or sum(units_by_layer) != int(total_units):
        raise AssertionError(f"budget mismatch: sum={sum(units_by_layer)} != {total_units}")

    choices_by_layer: list[list[tuple[int, int]]] = []
    n_groups_by_layer: list[int] = []
    pred_kl_by_layer: list[float] = []
    active_subset_by_layer: list[list[list[int]]] = []
    for l_idx in range(n_layers):
        if use_direct_grid:
            ch_l, opt_c_l, ng_l = direct_grid_sols[l_idx][int(units_by_layer[l_idx])]
            active_subset_by_layer.append([list(pr) for pr in sorted(set(ch_l))])
        else:
            u_off = units_by_layer[l_idx] - u_min
            sub_i = int(best_sub_idx_by_layer[l_idx][u_off])
            if sub_i >= 0:
                win_sub = subsets_by_layer[l_idx][sub_i]
                win_pairs = tuple(pairs[i] for i in win_sub)
                ch_l, opt_c_l = solve_mckp_pairs_dp(
                    checked_costs[l_idx][:, list(win_sub)], win_pairs, units_by_layer[l_idx]
                )
                if sum(2 * kg + kd for kg, kd in ch_l) != int(units_by_layer[l_idx]):
                    raise AssertionError(
                        f"L{l_idx:02d} winning subset failed exact budget {units_by_layer[l_idx]}"
                    )
                ng_l = len(set(ch_l))
                if ng_l > max_groups:
                    raise AssertionError(
                        f"L{l_idx:02d} winning subset exceeded max_groups={max_groups}: {ng_l}"
                    )
                active_subset_by_layer.append([list(pr) for pr in win_pairs])
            else:
                ch_l, opt_c_l, ng_l = enforce_max_groups_mckp(
                    checked_costs[l_idx], pairs, units_by_layer[l_idx], max_groups=max_groups
                )
                active_subset_by_layer.append([list(pr) for pr in sorted(set(ch_l))])
        choices_by_layer.append(ch_l)
        n_groups_by_layer.append(ng_l)
        j_ref = j_ref_list[l_idx]
        pred_kl_by_layer.append(
            float(sens[l_idx]) * (float(opt_c_l) / j_ref) if j_ref > 1e-30 else 0.0
        )

    sens_sum = float(sens.sum())
    pred_opt_sum = float(sum(pred_kl_by_layer))
    pred_ratio = pred_opt_sum / max(sens_sum, 1e-30) if sens_sum > 0 else 1.0
    return {
        "units_by_layer": units_by_layer,
        "total_units": int(sum(units_by_layer)),
        "u_min_actual": int(min(units_by_layer)),
        "u_max_actual": int(max(units_by_layer)),
        "n_groups_by_layer": n_groups_by_layer,
        "max_groups_actual": int(max(n_groups_by_layer)),
        "choices_by_layer": choices_by_layer,
        "active_subset_by_layer": active_subset_by_layer,
        "dp_objective_exact": round(float(dp[n_layers, target_g]), 8),
        "pred_kl_uniform_sum": round(sens_sum, 6),
        "pred_kl_opt_sum": round(pred_opt_sum, 6),
        "pred_kl_ratio_vs_uniform": round(pred_ratio, 6),
    }
