"""Pure-numpy exact MCKP DP solver, <=8-group enforcer, and envelope masking."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .costs import (
    INFEASIBLE_COST,
    MAX_GROUPS_PER_LAYER,
    _require_finite_array,
    _require_strict_int,
    pair_grid_def,
    parse_pool_u_range,
)


def solve_mckp_pairs_dp(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    target_units: int,
) -> tuple[list[tuple[int, int]], float]:
    """Exact globally-optimal integer MCKP DP over N experts choosing (k_gu, k_d) in pairs.

    Achieves sum_e (2 * k_gu + k_d) == target_units when reachable, else highest reachable <= target_units.
    """
    N, P = costs.shape
    assert len(pairs) == P, (P, len(pairs))
    target_i = _require_strict_int(target_units, "target_units", min_val=0)
    _require_finite_array(np.asarray(costs, dtype=np.float64), "costs")
    units = np.array([2 * kg + kd for kg, kd in pairs], dtype=np.int64)
    u_min, u_max = int(units.min()), int(units.max())
    if target_i < N * u_min or target_i > N * u_max:
        raise ValueError(
            f"infeasible target_units={target_i} for N={N} in [{N * u_min}, {N * u_max}]"
        )
    shifts = units - u_min
    B = target_i - N * u_min

    INF = 1e300
    dp = np.full(B + 1, INF, dtype=np.float64)
    dp[0] = 0.0
    back = np.full((N, B + 1), -1, dtype=np.int16)

    for i in range(N):
        new_dp = np.full(B + 1, INF, dtype=np.float64)
        new_ch = np.full(B + 1, -1, dtype=np.int16)
        ci = costs[i]
        for p in range(P):
            sh = int(shifts[p])
            val = float(ci[p])
            if sh == 0:
                cand = dp + val
                better = cand < new_dp
                new_dp = np.where(better, cand, new_dp)
                new_ch = np.where(better, p, new_ch)
            elif sh <= B:
                cand = dp[:-sh] + val
                better = cand < new_dp[sh:]
                new_dp[sh:] = np.where(better, cand, new_dp[sh:])
                new_ch[sh:] = np.where(better, p, new_ch[sh:])
        dp = new_dp
        back[i] = new_ch

    b = B
    while b >= 0 and dp[b] >= INF * 0.5:
        b -= 1
    if b < 0:
        raise RuntimeError("MCKP DP found no feasible solution")
    opt_cost = float(dp[b])
    chosen_idx = [0] * N
    for i in range(N - 1, -1, -1):
        p = int(back[i, b])
        assert p >= 0, (i, b)
        chosen_idx[i] = p
        b -= int(shifts[p])
    assert b == 0, b
    alloc = [pairs[p] for p in chosen_idx]
    used_units = sum(2 * kg + kd for kg, kd in alloc)
    assert used_units <= target_units, (used_units, target_units)
    return alloc, opt_cost


def _subset_can_reach_exact(sub_u: Sequence[int], n_exp: int, target_units: int) -> bool:
    """Exact check whether `n_exp` draws with replacement from `sub_u` can sum to `target_units`."""
    if not sub_u:
        return False
    u_min = min(sub_u)
    u_max = max(sub_u)
    if target_units < n_exp * u_min or target_units > n_exp * u_max:
        return False
    if u_min == u_max:
        return target_units == n_exp * u_min
    B = target_units - n_exp * u_min
    if B == 0:
        return True
    shifts = sorted({int(u) - u_min for u in sub_u if int(u) > u_min})
    g = math.gcd(*shifts)
    if B % g != 0:
        return False
    if len(shifts) == 1:
        return B % shifts[0] == 0 and (B // shifts[0]) <= n_exp
    inf_c = n_exp + 1
    mc = [inf_c] * (B + 1)
    mc[0] = 0
    for sh in shifts:
        if sh > B:
            continue
        for s in range(sh, B + 1):
            cand = mc[s - sh] + 1
            if cand < mc[s]:
                mc[s] = cand
    return mc[B] <= n_exp


_FORBIDDEN_COST_THRESH = INFEASIBLE_COST * 0.5


def _solution_has_forbidden(
    c: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    choices: Sequence[tuple[int, int]],
) -> bool:
    """Return True iff any expert choice maps to a masked/forbidden entry (>= INFEASIBLE_COST/2)."""
    pidx = {p: j for j, p in enumerate(pairs)}
    for e, ch in enumerate(choices):
        j = pidx.get(ch)
        if j is None or float(c[e, j]) >= _FORBIDDEN_COST_THRESH:
            return True
    return False


def _subset_can_reach_exact_masked(
    allowed_sub: np.ndarray,
    sub_u: Sequence[int],
    target_units: int,
) -> bool:
    """Exact check whether every expert can pick an allowed pair in `sub_u` summing to `target_units`."""
    n_exp = int(allowed_sub.shape[0])
    if n_exp == 0 or not sub_u:
        return target_units == 0
    if not bool(allowed_sub.any(axis=1).all()):
        return False
    u_arr = np.asarray(sub_u, dtype=np.int64)
    min_sum = 0
    max_sum = 0
    shift_counts: dict[tuple[int, ...], int] = {}
    for e in range(n_exp):
        us = u_arr[allowed_sub[e]]
        lo = int(us.min())
        hi = int(us.max())
        min_sum += lo
        max_sum += hi
        if hi > lo:
            sh = tuple(sorted({int(x) - lo for x in us}))
            shift_counts[sh] = shift_counts.get(sh, 0) + 1
    if target_units < min_sum or target_units > max_sum:
        return False
    B = int(target_units) - min_sum
    if B == 0 or int(target_units) == max_sum:
        return True
    if not shift_counts:
        return False
    all_nz = [s for sh in shift_counts for s in sh if s > 0]
    if all_nz and (B % math.gcd(*all_nz)) != 0:
        return False
    dp = 1
    mask_B = (1 << (B + 1)) - 1
    for sh, cnt in shift_counts.items():
        for _ in range(cnt):
            nxt = 0
            for s in sh:
                nxt |= dp << s
            dp = nxt & mask_B
            if dp == 0:
                return False
    return bool((dp >> B) & 1)


def _exact_feasibility_search_mckp(
    c: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    target_units: int,
    max_groups: int,
) -> tuple[list[tuple[int, int]], float, int] | None:
    """Mask-aware exact feasibility search over <= max_groups subsets when greedy dropping fails or hits forbidden items."""
    n_exp = int(c.shape[0])
    n_pairs = len(pairs)
    k = min(n_pairs, int(max_groups))
    units = [2 * kg + kd for kg, kd in pairs]
    allowed = c < _FORBIDDEN_COST_THRESH
    has_mask = not bool(allowed.all())

    def _eval_subset(
        sub: tuple[int, ...],
        *,
        require_clean: bool = False,
    ) -> tuple[list[tuple[int, int]], float, int, bool] | None:
        sub_u = [units[i] for i in sub]
        if require_clean:
            if not _subset_can_reach_exact_masked(allowed[:, list(sub)], sub_u, int(target_units)):
                return None
        elif not _subset_can_reach_exact(sub_u, n_exp, int(target_units)):
            return None
        sub_pairs = tuple(pairs[i] for i in sub)
        try:
            ch_s, c_s = solve_mckp_pairs_dp(c[:, list(sub)], sub_pairs, int(target_units))
        except Exception:
            return None
        if sum(2 * kg + kd for kg, kd in ch_s) != int(target_units):
            return None
        ng_s = len(set(ch_s))
        if ng_s > max_groups:
            return None
        is_clean = not _solution_has_forbidden(c, pairs, ch_s)
        if require_clean and not is_clean:
            return None
        return ch_s, float(c_s), ng_s, is_clean

    best_clean: tuple[list[tuple[int, int]], float, int] | None = None
    best_any: tuple[list[tuple[int, int]], float, int] | None = None

    def _record(res: tuple[list[tuple[int, int]], float, int, bool] | None) -> None:
        nonlocal best_clean, best_any
        if res is None:
            return
        ch_s, c_s, ng_s, is_clean = res
        if is_clean and (best_clean is None or c_s < best_clean[1]):
            best_clean = (ch_s, c_s, ng_s)
        if best_any is None or c_s < best_any[1]:
            best_any = (ch_s, c_s, ng_s)

    if math.comb(n_pairs, k) <= 4096:
        for sub in itertools.combinations(range(n_pairs), k):
            if has_mask and best_clean is not None:
                res = _eval_subset(sub, require_clean=True)
            else:
                res = _eval_subset(sub, require_clean=False)
            _record(res)
        return best_clean if best_clean is not None else best_any

    # Large combination space (comb(P, k) > 4096):
    # 1. If per-expert masks exist, run mask-aware MRV branch-and-bound preserving distinct (u, mask) pairs.
    if has_mask and bool(allowed.any(axis=1).all()):
        all_mask = (1 << n_exp) - 1
        cov: list[int] = []
        clean_rank: list[tuple[int, float, int]] = []
        exp_to_pairs: list[list[int]] = [[] for _ in range(n_exp)]
        for j in range(n_pairs):
            m_j = 0
            cnt_j = 0
            cost_sum_j = 0.0
            for e in range(n_exp):
                if allowed[e, j]:
                    m_j |= 1 << e
                    cnt_j += 1
                    cost_sum_j += float(c[e, j])
                    exp_to_pairs[e].append(j)
            cov.append(m_j)
            mean_c = (cost_sum_j / cnt_j) if cnt_j > 0 else float("inf")
            clean_rank.append((-cnt_j, mean_c, j))

        clean_order = [j for _, _, j in sorted(clean_rank) if cov[j] != 0]
        # Deduplicate ONLY pairs sharing BOTH identical unit AND identical allowed-expert bitmask for branching,
        # while keeping the best clean-cost representative per (u, cov_mask) first.
        rep_by_um: dict[tuple[int, int], int] = {}
        for j in clean_order:
            key = (units[j], cov[j])
            if key not in rep_by_um:
                rep_by_um[key] = j
        branch_pairs = set(rep_by_um.values())

        exp_branch_pairs: list[list[int]] = []
        for e in range(n_exp):
            cands = [j for j in exp_to_pairs[e] if j in branch_pairs]
            if not cands:
                cands = list(exp_to_pairs[e])
            cands.sort(key=lambda j: (float(c[e, j]), -cov[j].bit_count(), j))
            exp_branch_pairs.append(cands)

        visited: set[frozenset[int]] = set()
        evals = 0
        nodes = 0
        max_evals = 128
        max_nodes = 12000

        def _top_up_and_eval(chosen: list[int]) -> None:
            nonlocal evals
            full = list(chosen)
            chosen_set = set(full)
            for j in clean_order:
                if len(full) >= k:
                    break
                if j not in chosen_set:
                    full.append(j)
                    chosen_set.add(j)
            res = _eval_subset(tuple(sorted(full)), require_clean=True)
            if res is not None:
                evals += 1
                _record(res)

        def _dfs(chosen: list[int], covered: int) -> None:
            nonlocal nodes
            if evals >= max_evals or nodes >= max_nodes:
                return
            state_key = frozenset(chosen)
            if state_key in visited:
                return
            visited.add(state_key)
            nodes += 1
            rem = k - len(chosen)

            if covered != all_mask:
                if rem <= 0:
                    return
                uncov = all_mask ^ covered
                # MRV heuristic: pick uncovered expert with fewest available pairs.
                best_e = -1
                best_deg = n_pairs + 1
                tmp = uncov
                while tmp:
                    lsb = tmp & -tmp
                    e = lsb.bit_length() - 1
                    tmp ^= lsb
                    deg = len(exp_branch_pairs[e])
                    if deg < best_deg:
                        best_deg = deg
                        best_e = e
                        if deg <= 1:
                            break
                if best_e < 0 or best_deg == 0:
                    return
                for j in exp_branch_pairs[best_e]:
                    if j in state_key:
                        continue
                    chosen.append(j)
                    _dfs(chosen, covered | cov[j])
                    chosen.pop()
                    if evals >= max_evals or nodes >= max_nodes:
                        return
                return

            # All experts are covered. Check exact masked reachability.
            sub_u = [units[j] for j in chosen]
            sub_allow = allowed[:, chosen]
            if _subset_can_reach_exact_masked(sub_allow, sub_u, int(target_units)):
                _top_up_and_eval(chosen)
                return
            if rem <= 0:
                return

            # Need more pairs to reach target_units under masks: compute current per-expert [lo, hi].
            u_arr = np.asarray(sub_u, dtype=np.int64)
            lo_e = np.empty(n_exp, dtype=np.int64)
            hi_e = np.empty(n_exp, dtype=np.int64)
            for e in range(n_exp):
                us = u_arr[sub_allow[e]]
                lo_e[e] = int(us.min())
                hi_e[e] = int(us.max())
            min_sum = int(lo_e.sum())
            max_sum = int(hi_e.sum())

            scored: list[tuple[int, float, int]] = []
            for j in branch_pairs:
                if j in state_key or cov[j] == 0:
                    continue
                uj = units[j]
                mask_j = allowed[:, j]
                if max_sum < target_units:
                    gain = int(np.maximum(0, uj - hi_e[mask_j]).sum())
                    if gain <= 0:
                        continue
                    scored.append((-gain, float(c[mask_j, j].mean()), j))
                elif min_sum > target_units:
                    gain = int(np.maximum(0, lo_e[mask_j] - uj).sum())
                    if gain <= 0:
                        continue
                    scored.append((-gain, float(c[mask_j, j].mean()), j))
                else:
                    # Parity/gcd gap: prefer pairs adding a new unit to covered experts.
                    adds = int(np.sum((uj != lo_e[mask_j]) & (uj != hi_e[mask_j])))
                    scored.append((-adds, float(c[mask_j, j].mean()), j))
            scored.sort()
            for _, _, j in scored:
                chosen.append(j)
                _dfs(chosen, covered | cov[j])
                chosen.pop()
                if evals >= max_evals or nodes >= max_nodes:
                    return

        _dfs([], 0)
        if best_clean is not None:
            return best_clean

    # 2. Unmasked (or fallback when no forbidden-free subset exists) unit-combination search.
    by_u: dict[int, list[int]] = {}
    for idx, u in enumerate(units):
        by_u.setdefault(u, []).append(idx)
    col_sums = c.sum(axis=0)
    for u in by_u:
        by_u[u].sort(key=lambda idx: (float(col_sums[idx]), idx))
    uniq_u = sorted(by_u)
    max_m = min(len(uniq_u), k)
    all_by_cost = sorted(range(n_pairs), key=lambda idx: (float(col_sums[idx]), idx))
    evaluated = 0
    for m in range(1, max_m + 1):
        for u_sub in itertools.combinations(uniq_u, m):
            if not _subset_can_reach_exact(u_sub, n_exp, int(target_units)):
                continue
            chosen = [by_u[u][0] for u in u_sub]
            chosen_set = set(chosen)
            for idx in all_by_cost:
                if len(chosen) >= k:
                    break
                if idx not in chosen_set:
                    chosen.append(idx)
                    chosen_set.add(idx)
            res = _eval_subset(tuple(sorted(chosen)), require_clean=False)
            if res is not None:
                evaluated += 1
                _record(res)
                if evaluated >= 256:
                    return best_clean if best_clean is not None else best_any
    return best_clean if best_clean is not None else best_any


def enforce_max_groups_mckp(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    target_units: int,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> tuple[list[tuple[int, int]], float, int]:
    """Solve exact integer MCKP while strictly guaranteeing len(set(choices)) <= max_groups."""
    target_i = _require_strict_int(target_units, "target_units", min_val=0)
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    c = _require_finite_array(np.asarray(costs, dtype=np.float64), "costs")
    n_exp = int(c.shape[0])
    active_idx = list(range(len(pairs)))

    choices0, opt_cost0 = solve_mckp_pairs_dp(c, pairs, target_i)
    used0 = sum(2 * kg + kd for kg, kd in choices0)
    if used0 != target_i:
        raise AssertionError(f"MCKP used_units={used0} != target_units={target_i}")
    ng0 = len(set(choices0))
    if ng0 <= max_g:
        return choices0, float(opt_cost0), ng0

    if len(pairs) > max_g and math.comb(len(pairs), max_g) <= 64:
        best_choices: list[tuple[int, int]] | None = None
        best_cost = float("inf")
        best_ng = 0
        for sub in itertools.combinations(range(len(pairs)), max_g):
            sub_pairs = tuple(pairs[i] for i in sub)
            sub_u = [2 * kg + kd for kg, kd in sub_pairs]
            if not (n_exp * min(sub_u) <= target_i <= n_exp * max(sub_u)):
                continue
            try:
                ch_s, c_s = solve_mckp_pairs_dp(c[:, list(sub)], sub_pairs, target_i)
            except Exception:
                continue
            if sum(2 * kg + kd for kg, kd in ch_s) != target_i:
                continue
            if float(c_s) < best_cost:
                best_cost = float(c_s)
                best_choices = ch_s
                best_ng = len(set(ch_s))
        if best_choices is not None:
            return best_choices, best_cost, best_ng
        raise RuntimeError(
            f"Cannot reduce rate groups from {ng0} to <= {max_g} while keeping exact target_units={target_i}"
        )

    greedy_fallback: tuple[list[tuple[int, int]], float, int] | None = None
    while True:
        cur_pairs = tuple(pairs[i] for i in active_idx)
        cur_costs = c[:, active_idx]
        choices, opt_cost = solve_mckp_pairs_dp(cur_costs, cur_pairs, target_i)
        used_units = sum(2 * kg + kd for kg, kd in choices)
        if used_units != target_i:
            break
        counts: dict[tuple[int, int], int] = {}
        for ch in choices:
            counts[ch] = counts.get(ch, 0) + 1
        n_groups = len(counts)
        if n_groups <= max_g:
            if not _solution_has_forbidden(c, pairs, choices):
                return choices, float(opt_cost), n_groups
            greedy_fallback = (choices, float(opt_cost), n_groups)
            break

        used_idx = [i for i in active_idx if pairs[i] in counts]
        candidates_to_drop: list[tuple[int, float, int]] = []
        for drop_i in used_idx:
            rem = [i for i in active_idx if i != drop_i]
            if not rem:
                continue
            rem_u = [2 * pairs[i][0] + pairs[i][1] for i in rem]
            if n_exp * min(rem_u) <= target_i <= n_exp * max(rem_u):
                ch_rem, c_rem = solve_mckp_pairs_dp(
                    c[:, rem], tuple(pairs[i] for i in rem), target_i
                )
                if sum(2 * kg + kd for kg, kd in ch_rem) == target_i:
                    candidates_to_drop.append((counts[pairs[drop_i]], float(c_rem), drop_i))
        if not candidates_to_drop:
            break
        candidates_to_drop.sort(key=lambda x: (x[1], x[0]))
        drop_best = candidates_to_drop[0][2]
        active_idx = [i for i in active_idx if i != drop_best]

    exact_sol = _exact_feasibility_search_mckp(c, pairs, target_i, max_g)
    if exact_sol is not None and (
        greedy_fallback is None
        or exact_sol[1] < greedy_fallback[1]
        or not _solution_has_forbidden(c, pairs, exact_sol[0])
    ):
        return exact_sol
    if greedy_fallback is not None:
        return greedy_fallback
    raise RuntimeError(
        f"Cannot reduce rate groups from {ng0} to <= {max_g} while keeping exact target_units={target_i}"
    )


def solve_layer_mckp(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    target_units: int,
    *,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> tuple[list[tuple[int, int]], float, int]:
    """Alias for `enforce_max_groups_mckp`."""
    return enforce_max_groups_mckp(
        costs,
        pairs,
        _require_strict_int(target_units, "target_units", min_val=0),
        max_groups=_require_strict_int(max_groups, "max_groups", min_val=1),
    )


def envelope_keep_mask(
    costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    u_specs: str | Sequence[Any],
    extra_choices: list[tuple[int, int]] | None = None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> np.ndarray:
    """Boolean [E, P] mask: True iff pair j is selected under some (grid, u) in u_specs or extra_choices."""
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    c = np.asarray(costs, dtype=np.float64)
    pidx: dict[tuple[int, int], int] = {(int(p[0]), int(p[1])): j for j, p in enumerate(pairs)}
    keep = np.zeros((int(c.shape[0]), len(pairs)), dtype=bool)
    norm_specs = parse_pool_u_range(u_specs)
    for name, us in norm_specs:
        gp: tuple[tuple[int, int], ...] = tuple(
            (int(p[0]), int(p[1])) for p in pair_grid_def(name)[0]
        )
        miss = [p for p in gp if p not in pidx]
        if miss:
            raise ValueError(
                f"pool grid {name} pairs {miss} not in quantized pair grid {list(pairs)}"
            )
        cols = [pidx[p] for p in gp]
        for u in us:
            ch, _, _ = enforce_max_groups_mckp(c[:, cols], gp, u, max_groups=max_g)
            for e, p in enumerate(ch):
                keep[e, pidx[(int(p[0]), int(p[1]))]] = True
    if extra_choices is not None:
        for e, p in enumerate(extra_choices):
            keep[e, pidx[(int(p[0]), int(p[1]))]] = True
    return keep


def pool_component_experts(
    keep: np.ndarray, pairs: tuple[tuple[int, int], ...]
) -> dict[str, np.ndarray]:
    """Deduplicated component membership: gu{k} / d{k} -> sorted int32 expert indices."""
    out: dict[str, np.ndarray] = {}
    for kind, pos in (("gu", 0), ("d", 1)):
        for k in sorted({int(p[pos]) for p in pairs}):
            cols = [j for j, p in enumerate(pairs) if int(p[pos]) == k]
            exs = np.flatnonzero(keep[:, cols].any(axis=1)).astype(np.int32)
            if exs.size:
                out[f"{kind}{k}"] = exs
    return out


def envelope_mask(
    orig_costs: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
    u_specs: str | Sequence[Any],
    units_run: int | None = None,
    *,
    max_groups: int = MAX_GROUPS_PER_LAYER,
) -> dict[str, list[int]]:
    """Recompute exact pool component membership from orig_costs + u_specs + optional units_run (no pool payload)."""
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    extra: list[tuple[int, int]] | None = None
    if units_run is not None:
        u_run_i = _require_strict_int(units_run, "units_run", min_val=0)
        extra, _, _ = enforce_max_groups_mckp(orig_costs, pairs, u_run_i, max_groups=max_g)
    keep = envelope_keep_mask(orig_costs, pairs, u_specs, extra_choices=extra, max_groups=max_g)
    return {k: v.tolist() for k, v in pool_component_experts(keep, pairs).items()}


def layer_2bit_param_share(choices: Sequence[tuple[int, int]]) -> float:
    """Fraction of expert parameters quantized at 2-bit (gate+up weight 2, down weight 1)."""
    if not choices:
        return 0.0
    return float(sum((2 * int(kg == 2) + int(kd == 2)) / 3.0 for kg, kd in choices) / len(choices))


def layer_2bit_expert_share(choices: Sequence[tuple[int, int]]) -> float:
    """Fraction of experts with at least one 2-bit matrix."""
    if not choices:
        return 0.0
    return float(sum(1 for kg, kd in choices if kg == 2 or kd == 2) / len(choices))
