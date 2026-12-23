"""Internal DP, Lagrangian dual search, deterministic greedy repair, and bounded B&B core."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from erallm_quant.config.guards import _req

from .sites import Site, SiteOption

_MAX_DP_CELLS = 2_000_000
_OPT_TOL = 1e-11


@dataclass(frozen=True)
class _SiteProblem:
    site: Site
    options: tuple[SiteOption, ...]
    b: tuple[int, ...]
    a: tuple[int, ...]
    r: tuple[int, ...]
    obj: tuple[float, ...]


@dataclass(frozen=True)
class _Candidate:
    choices: tuple[int, ...]
    b: int
    a: int
    r: int
    obj: float


def _eval_choices(probs: Sequence[_SiteProblem], choices: Sequence[int]) -> _Candidate:
    tb = 0
    ta = 0
    tr = 0
    tobj = 0.0
    for p, idx in zip(probs, choices, strict=True):
        tb += p.b[idx]
        ta += p.a[idx]
        tr += p.r[idx]
        tobj += p.obj[idx]
    return _Candidate(choices=tuple(int(c) for c in choices), b=tb, a=ta, r=tr, obj=tobj)


def _is_feasible(cand: _Candidate, b_cap: int, a_cap: int | None, r_cap: int | None) -> bool:
    if cand.b > b_cap:
        return False
    if a_cap is not None and cand.a > a_cap:
        return False
    return not (r_cap is not None and cand.r > r_cap)


def _violation(cand: _Candidate, b_cap: int, a_cap: int | None, r_cap: int | None) -> float:
    v = 0.0
    if cand.b > b_cap:
        v += float(cand.b - b_cap) / float(max(1, b_cap))
    if a_cap is not None and cand.a > a_cap:
        v += float(cand.a - a_cap) / float(max(1, a_cap))
    if r_cap is not None and cand.r > r_cap:
        v += float(cand.r - r_cap) / float(max(1, r_cap))
    return v


def _allowed_indices(
    probs: Sequence[_SiteProblem],
    bounds: Mapping[int, tuple[int, int]] | None,
) -> list[tuple[int, ...]]:
    if not bounds:
        return [tuple(range(len(p.options))) for p in probs]
    out: list[tuple[int, ...]] = []
    for i, p in enumerate(probs):
        if i in bounds:
            lo, hi = bounds[i]
            out.append(tuple(range(lo, hi + 1)))
        else:
            out.append(tuple(range(len(p.options))))
    return out


def _solve_1d_dp(
    probs: Sequence[_SiteProblem],
    option_costs: Sequence[Sequence[float]],
    b_cap: int,
    cell_bytes: int,
    *,
    bounds: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[tuple[int, ...], float] | None:
    """Exact 1D multiple-choice knapsack DP over conservative `ceil(delta_B / cell_bytes)` cells."""
    n_sites = len(probs)
    allowed_by_site = _allowed_indices(probs, bounds)
    min_b_by_site = [min(probs[i].b[k] for k in allowed_by_site[i]) for i in range(n_sites)]

    base_b = sum(min_b_by_site)
    if base_b > b_cap:
        return None
    slack_b = b_cap - base_b
    c_cap = slack_b // cell_bytes
    _req(
        c_cap <= _MAX_DP_CELLS,
        f"DP cell count {c_cap} exceeds limit {_MAX_DP_CELLS} (increase cell_bytes from {cell_bytes})",
    )

    delta_c_by_site: list[dict[int, int]] = []
    for i, p in enumerate(probs):
        mb = min_b_by_site[i]
        delta_c_by_site.append(
            {k: (p.b[k] - mb + cell_bytes - 1) // cell_bytes for k in allowed_by_site[i]}
        )

    dp_cur = np.full((c_cap + 1,), np.inf, dtype=np.float64)
    dp_nxt = np.empty((c_cap + 1,), dtype=np.float64)
    dp_cur[0] = 0.0
    max_n_opts = max((len(p.options) for p in probs), default=0)
    back_dtype = np.int16 if max_n_opts <= 32767 else np.int32
    back_opt = np.full((n_sites, c_cap + 1), -1, dtype=back_dtype)
    hi_prev = 0
    fixed_cost_offset = 0.0
    fixed_singletons: dict[int, int] = {}

    for i in range(n_sites):
        allowed_i = allowed_by_site[i]
        costs_i = option_costs[i]
        if len(allowed_i) == 1:
            k0 = allowed_i[0]
            # Delta cell is guaranteed 0 because min_b_by_site[i] == probs[i].b[k0].
            c0 = float(costs_i[k0])
            if not math.isfinite(c0):
                return None
            fixed_cost_offset += c0
            fixed_singletons[i] = k0
            continue

        dmap = delta_c_by_site[i]
        max_dc = 0
        for k in allowed_i:
            dc = dmap[k]
            if dc <= c_cap and dc > max_dc:
                max_dc = dc
        hi_next = min(c_cap, hi_prev + max_dc)
        dp_nxt[: hi_next + 1] = np.inf

        for k in allowed_i:
            dc = dmap[k]
            if dc > c_cap:
                continue
            cost = float(costs_i[k])
            if not math.isfinite(cost):
                continue
            src_end = min(hi_prev, c_cap - dc) + 1
            if src_end <= 0:
                continue
            cand = dp_cur[:src_end] + cost
            dst = dp_nxt[dc : dc + src_end]
            better = cand < dst
            if bool(better.any()):
                dst[better] = cand[better]
                back_opt[i, dc : dc + src_end][better] = k
        dp_cur, dp_nxt = dp_nxt, dp_cur
        hi_prev = hi_next

    valid_slice = dp_cur[: hi_prev + 1]
    best_c = int(np.argmin(valid_slice))
    best_val = float(valid_slice[best_c]) + fixed_cost_offset
    if not math.isfinite(best_val):
        return None

    chosen = [0] * n_sites
    cur_c = best_c
    for i in range(n_sites - 1, -1, -1):
        if i in fixed_singletons:
            chosen[i] = fixed_singletons[i]
            continue
        k = int(back_opt[i, cur_c])
        if k < 0:
            return None
        chosen[i] = k
        cur_c -= delta_c_by_site[i][k]
    return tuple(chosen), best_val


def _lagrangian_dp(
    probs: Sequence[_SiteProblem],
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
    lam_a: float,
    lam_r: float,
    cell_bytes: int,
    *,
    bounds: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[_Candidate, float] | None:
    costs = [
        [p.obj[k] + lam_a * float(p.a[k]) + lam_r * float(p.r[k]) for k in range(len(p.options))]
        for p in probs
    ]
    res = _solve_1d_dp(probs, costs, b_cap, cell_bytes, bounds=bounds)
    if res is None:
        return None
    choices, dp_val = res
    cand = _eval_choices(probs, choices)
    dual_lb = dp_val
    if a_cap is not None:
        dual_lb -= lam_a * float(a_cap)
    if r_cap is not None:
        dual_lb -= lam_r * float(r_cap)
    return cand, dual_lb


def _greedy_repair(
    probs: Sequence[_SiteProblem],
    start: _Candidate,
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
) -> _Candidate | None:
    """Deterministically repair an infeasible candidate into `(B, A, R)` feasibility."""
    cur = start
    max_iters = sum(len(p.options) for p in probs) + 16
    for _ in range(max_iters):
        cur_v = _violation(cur, b_cap, a_cap, r_cap)
        if cur_v <= 0.0:
            return cur
        best_move: tuple[float, float, int, int, _Candidate] | None = None
        for i, p in enumerate(probs):
            cur_k = cur.choices[i]
            for k in range(len(p.options)):
                if k == cur_k:
                    continue
                nb = cur.b - p.b[cur_k] + p.b[k]
                if cur.b <= b_cap and nb > b_cap:
                    continue
                na = cur.a - p.a[cur_k] + p.a[k]
                nr = cur.r - p.r[cur_k] + p.r[k]
                nobj = cur.obj - p.obj[cur_k] + p.obj[k]
                nc = _Candidate(
                    choices=(*cur.choices[:i], k, *cur.choices[i + 1 :]),
                    b=nb,
                    a=na,
                    r=nr,
                    obj=nobj,
                )
                dv = cur_v - _violation(nc, b_cap, a_cap, r_cap)
                if dv <= 1e-15:
                    continue
                ratio = max(0.0, nobj - cur.obj) / dv
                key = (ratio, nobj, i, k, nc)
                if best_move is None or key[:4] < best_move[:4]:
                    best_move = key
        if best_move is None:
            return None
        cur = best_move[4]
    return cur if _is_feasible(cur, b_cap, a_cap, r_cap) else None


def _polish_feasible(
    probs: Sequence[_SiteProblem],
    start: _Candidate,
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
    *,
    allow_pairwise: bool = True,
) -> _Candidate:
    """Deterministically improve a feasible candidate via single-site upgrades and 1-for-1 swaps."""
    cur = start
    n_sites = len(probs)

    while True:
        best_single: tuple[float, int, int, _Candidate] | None = None
        for i, p in enumerate(probs):
            cur_k = cur.choices[i]
            for k in range(len(p.options)):
                if k == cur_k:
                    continue
                nobj = cur.obj - p.obj[cur_k] + p.obj[k]
                if nobj >= cur.obj - _OPT_TOL:
                    continue
                nb = cur.b - p.b[cur_k] + p.b[k]
                if nb > b_cap:
                    continue
                na = cur.a - p.a[cur_k] + p.a[k]
                if a_cap is not None and na > a_cap:
                    continue
                nr = cur.r - p.r[cur_k] + p.r[k]
                if r_cap is not None and nr > r_cap:
                    continue
                nc = _Candidate(
                    choices=(*cur.choices[:i], k, *cur.choices[i + 1 :]),
                    b=nb,
                    a=na,
                    r=nr,
                    obj=nobj,
                )
                key = (nobj, i, k, nc)
                if best_single is None or key[:3] < best_single[:3]:
                    best_single = key
        if best_single is None:
            break
        cur = best_single[3]

    if not allow_pairwise or n_sites < 2 or n_sites > 256:
        return cur

    for _ in range(128):
        ups: list[tuple[int, int, int, int, int, float]] = []
        downs: list[tuple[int, int, int, int, int, float]] = []
        for i, p in enumerate(probs):
            ck = cur.choices[i]
            for k in range(len(p.options)):
                if k == ck:
                    continue
                db = p.b[k] - p.b[ck]
                da = p.a[k] - p.a[ck]
                dr = p.r[k] - p.r[ck]
                do = p.obj[k] - p.obj[ck]
                if do < -_OPT_TOL:
                    ups.append((i, k, db, da, dr, do))
                elif db < 0 or da < 0 or dr < 0:
                    downs.append((i, k, db, da, dr, do))
        if not ups or not downs:
            break
        ups.sort(key=lambda t: (t[5], t[0], t[1]))
        downs.sort(key=lambda t: (t[5], t[0], t[1]))

        best_swap: tuple[float, int, int, int, int] | None = None
        for i, ki, dbi, dai, dri, doi in ups[:64]:
            for j, kj, dbj, daj, drj, doj in downs[:64]:
                if i == j:
                    continue
                do_tot = doi + doj
                if do_tot >= -_OPT_TOL or cur.b + dbi + dbj > b_cap:
                    continue
                if a_cap is not None and cur.a + dai + daj > a_cap:
                    continue
                if r_cap is not None and cur.r + dri + drj > r_cap:
                    continue
                key = (do_tot, i, ki, j, kj)
                if best_swap is None or key < best_swap:
                    best_swap = key
        if best_swap is None:
            break
        _, i, ki, j, kj = best_swap
        new_ch = list(cur.choices)
        new_ch[i] = ki
        new_ch[j] = kj
        cur = _eval_choices(probs, new_ch)
    return cur


def _bisect_single_multiplier(
    record_fn: Callable[[float, float], _Candidate | None],
    cap: int,
    c0_val: int,
    obj_span: float,
    *,
    is_resident: bool,
    max_iters: int,
) -> None:
    lo = 0.0
    hi = max(obj_span / float(max(1, c0_val - cap)), 1e-12)
    for _ in range(36):
        c_hi = record_fn(hi, 0.0) if is_resident else record_fn(0.0, hi)
        if c_hi is None:
            return
        metric = c_hi.a if is_resident else c_hi.r
        if metric <= cap:
            break
        lo = hi
        hi *= 2.0
        if hi > 1e30:
            break
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
        cm = record_fn(mid, 0.0) if is_resident else record_fn(0.0, mid)
        if cm is None:
            break
        metric = cm.a if is_resident else cm.r
        if metric > cap:
            lo = mid
        else:
            hi = mid


def _solve_dual_and_repair(
    probs: Sequence[_SiteProblem],
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
    cell_bytes: int,
    *,
    bounds: Mapping[int, tuple[int, int]] | None = None,
    init_lam_a: float = 0.0,
    init_lam_r: float = 0.0,
    max_iters: int = 36,
) -> tuple[_Candidate | None, _Candidate | None, float, float, float]:
    """Solve Lagrangian dual over `(lam_a, lam_r) >= 0` + repair."""
    best_feas: _Candidate | None = None
    best_lb_cand: _Candidate | None = None
    best_lb = -float("inf")
    best_la = float(init_lam_a)
    best_lr = float(init_lam_r)
    repair_seeds: list[_Candidate] = []

    def _record(lam_a: float, lam_r: float) -> _Candidate | None:
        nonlocal best_feas, best_lb_cand, best_lb, best_la, best_lr
        out = _lagrangian_dp(probs, b_cap, a_cap, r_cap, lam_a, lam_r, cell_bytes, bounds=bounds)
        if out is None:
            return None
        cand, lb = out
        if lb > best_lb + 1e-14:
            best_lb = lb
            best_lb_cand = cand
            best_la = lam_a
            best_lr = lam_r
        if _is_feasible(cand, b_cap, a_cap, r_cap):
            if best_feas is None or cand.obj < best_feas.obj - 1e-14:
                best_feas = cand
        else:
            repair_seeds.append(cand)
        return cand

    c0 = _record(0.0, 0.0)
    if c0 is None:
        return None, None, float("inf"), 0.0, 0.0
    if _is_feasible(c0, b_cap, a_cap, r_cap):
        return c0, c0, c0.obj, 0.0, 0.0
    if init_lam_a > 0.0 or init_lam_r > 0.0:
        _record(init_lam_a, init_lam_r)

    obj_span = max(1e-9, sum(max(p.obj) - min(p.obj) for p in probs))

    if a_cap is not None and r_cap is None:
        min_a_res = _solve_1d_dp(
            probs, [[float(v) for v in p.a] for p in probs], b_cap, cell_bytes, bounds=bounds
        )
        if min_a_res is None:
            return None, None, float("inf"), 0.0, 0.0
        cand_min_a = _eval_choices(probs, min_a_res[0])
        if cand_min_a.a > a_cap:
            return None, None, float("inf"), 0.0, 0.0
        if best_feas is None or cand_min_a.obj < best_feas.obj - 1e-14:
            best_feas = cand_min_a
        _bisect_single_multiplier(
            _record, a_cap, c0.a, obj_span, is_resident=True, max_iters=max_iters
        )
    elif r_cap is not None and a_cap is None:
        min_r_res = _solve_1d_dp(
            probs, [[float(v) for v in p.r] for p in probs], b_cap, cell_bytes, bounds=bounds
        )
        if min_r_res is None:
            return None, None, float("inf"), 0.0, 0.0
        cand_min_r = _eval_choices(probs, min_r_res[0])
        if cand_min_r.r > r_cap:
            return None, None, float("inf"), 0.0, 0.0
        if best_feas is None or cand_min_r.obj < best_feas.obj - 1e-14:
            best_feas = cand_min_r
        _bisect_single_multiplier(
            _record, r_cap, c0.r, obj_span, is_resident=False, max_iters=max_iters
        )
    else:
        assert a_cap is not None and r_cap is not None
        for wa, wr in (
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0 / float(max(1, a_cap)), 1.0 / float(max(1, r_cap))),
        ):
            fc = [
                [wa * float(p.a[k]) + wr * float(p.r[k]) for k in range(len(p.options))]
                for p in probs
            ]
            fres = _solve_1d_dp(probs, fc, b_cap, cell_bytes, bounds=bounds)
            if fres is None:
                return None, None, float("inf"), 0.0, 0.0
            cf = _eval_choices(probs, fres[0])
            if wa == 1.0 and wr == 0.0 and cf.a > a_cap:
                return None, None, float("inf"), 0.0, 0.0
            if wa == 0.0 and wr == 1.0 and cf.r > r_cap:
                return None, None, float("inf"), 0.0, 0.0
            if _is_feasible(cf, b_cap, a_cap, r_cap):
                if best_feas is None or cf.obj < best_feas.obj - 1e-14:
                    best_feas = cf
            else:
                repair_seeds.append(cf)

        # Fast 1D coordinate bisection along each violated axis before 2D subgradient.
        if c0.a > a_cap:
            _bisect_single_multiplier(
                _record, a_cap, c0.a, obj_span, is_resident=True, max_iters=min(20, max_iters)
            )
        if c0.r > r_cap and (best_feas is None or best_feas.obj - best_lb > _OPT_TOL):
            _bisect_single_multiplier(
                _record, r_cap, c0.r, obj_span, is_resident=False, max_iters=min(20, max_iters)
            )

        if best_feas is None or best_feas.obj - best_lb > _OPT_TOL:
            la = max(best_la, 0.0)
            lr = max(best_lr, 0.0)
            scale_a = 1.0 / float(max(1, a_cap))
            scale_r = 1.0 / float(max(1, r_cap))
            step_scale = 2.0
            no_improve = 0
            prev_best_lb = best_lb
            for it in range(max_iters):
                cand = _record(la, lr)
                if cand is None:
                    break
                if best_lb > prev_best_lb + 1e-12:
                    prev_best_lb = best_lb
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= 6:
                        step_scale *= 0.5
                        no_improve = 0
                ga = float(cand.a - a_cap)
                gr = float(cand.r - r_cap)
                if (
                    ga <= 0.0
                    and gr <= 0.0
                    and (la == 0.0 or ga == 0.0)
                    and (lr == 0.0 or gr == 0.0)
                ):
                    break
                g_norm2 = (ga * scale_a) ** 2 + (gr * scale_r) ** 2
                if g_norm2 <= 1e-24:
                    break
                target_ub = (
                    best_feas.obj if best_feas is not None else (best_lb + obj_span / float(it + 1))
                )
                gap_est = max(1e-9, target_ub - best_lb)
                la = max(0.0, la + step_scale * gap_est * (ga * scale_a) / g_norm2 * scale_a)
                lr = max(0.0, lr + step_scale * gap_est * (gr * scale_r) / g_norm2 * scale_r)

    if bounds is None and repair_seeds:
        dedup = {s.choices: s for s in repair_seeds}
        ranked = sorted(
            dedup.values(),
            key=lambda c: (_violation(c, b_cap, a_cap, r_cap), c.obj, c.choices),
        )[:8]
        for seed in ranked:
            rep = _greedy_repair(probs, seed, b_cap, a_cap, r_cap)
            if rep is not None and (best_feas is None or rep.obj < best_feas.obj - 1e-14):
                best_feas = rep

    return best_feas, best_lb_cand, best_lb, best_la, best_lr


def _choose_branch_site(
    probs: Sequence[_SiteProblem],
    bounds: Mapping[int, tuple[int, int]],
    lb_cand: _Candidate | None,
    incumbent: _Candidate | None,
) -> tuple[int, int, int] | None:
    """Choose `(site_idx, lo, hi)` with `lo < hi` for binary interval branching."""
    free: list[tuple[int, int, int]] = []
    for i, p in enumerate(probs):
        lo, hi = bounds.get(i, (0, len(p.options) - 1))
        if lo < hi:
            free.append((i, lo, hi))
    if not free:
        return None
    if lb_cand is not None and incumbent is not None:
        disagree = [item for item in free if lb_cand.choices[item[0]] != incumbent.choices[item[0]]]
        if disagree:
            return max(
                disagree,
                key=lambda t: (
                    probs[t[0]].obj[t[1]] - probs[t[0]].obj[t[2]],
                    -(t[2] - t[1]),
                    -t[0],
                ),
            )
    return max(
        free,
        key=lambda t: (
            max(probs[t[0]].obj[t[1] : t[2] + 1]) - min(probs[t[0]].obj[t[1] : t[2] + 1]),
            -(t[2] - t[1]),
            -t[0],
        ),
    )


def _child_bounds_min_feasible(
    probs: Sequence[_SiteProblem],
    bounds: Mapping[int, tuple[int, int]],
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
) -> bool:
    min_b = 0
    min_a = 0
    min_r = 0
    for i, p in enumerate(probs):
        lo, hi = bounds.get(i, (0, len(p.options) - 1))
        min_b += min(p.b[lo : hi + 1])
        if a_cap is not None:
            min_a += min(p.a[lo : hi + 1])
        if r_cap is not None:
            min_r += min(p.r[lo : hi + 1])
    if min_b > b_cap:
        return False
    if a_cap is not None and min_a > a_cap:
        return False
    return not (r_cap is not None and min_r > r_cap)


def _bounded_branch_and_bound(
    probs: Sequence[_SiteProblem],
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
    cell_bytes: int,
    *,
    incumbent: _Candidate | None,
    root_lb_cand: _Candidate | None,
    root_lb: float,
    root_lam_a: float,
    root_lam_r: float,
) -> tuple[_Candidate | None, float, bool, int]:
    """Binary-interval best-first branch-and-bound with warm-started Lagrangian bounds."""
    best = incumbent
    min_b = sum(min(p.b) for p in probs)
    c_cap_est = max(1, (b_cap - min_b) // cell_bytes)
    large_problem = (len(probs) * c_cap_est) > 400_000
    max_dp_calls = 40 if large_problem else 4000
    child_dual_iters = 0 if large_problem else 6

    # Heap item: (node_lb, tie_id, bounds_tuple, lb_cand, lam_a, lam_r)
    heap: list[
        tuple[float, int, tuple[tuple[int, tuple[int, int]], ...], _Candidate | None, float, float]
    ] = [(root_lb, 0, (), root_lb_cand, root_lam_a, root_lam_r)]
    next_id = 1
    nodes = 0
    dp_calls = 0

    while heap and dp_calls < max_dp_calls:
        node_lb, _, b_items, lb_cand, lam_a, lam_r = heapq.heappop(heap)
        if best is not None and node_lb >= best.obj - _OPT_TOL:
            return best, best.obj, True, nodes
        bounds = dict(b_items)
        br = _choose_branch_site(probs, bounds, lb_cand, best)
        if br is None:
            continue
        br_site, lo, hi = br
        if lb_cand is not None and lo <= lb_cand.choices[br_site] < hi:
            mid = lb_cand.choices[br_site]
        else:
            mid = (lo + hi) // 2
        nodes += 1

        for sub_lo, sub_hi in ((lo, mid), (mid + 1, hi)):
            if dp_calls >= max_dp_calls:
                break
            child_bounds = {**bounds, br_site: (sub_lo, sub_hi)}
            if not _child_bounds_min_feasible(probs, child_bounds, b_cap, a_cap, r_cap):
                continue

            # Fast 1-call warm-started Lagrangian lower bound check before refining dual.
            dp_calls += 1
            warm = _lagrangian_dp(
                probs, b_cap, a_cap, r_cap, lam_a, lam_r, cell_bytes, bounds=child_bounds
            )
            if warm is None:
                continue
            c_lb_cand, c_lb = warm
            c_la, c_lr = lam_a, lam_r
            if _is_feasible(c_lb_cand, b_cap, a_cap, r_cap) and (
                best is None or c_lb_cand.obj < best.obj - 1e-14
            ):
                best = c_lb_cand
            if best is not None and c_lb >= best.obj - _OPT_TOL:
                continue

            if child_dual_iters > 0 and dp_calls < max_dp_calls:
                c_feas, ref_cand, ref_lb, ref_la, ref_lr = _solve_dual_and_repair(
                    probs,
                    b_cap,
                    a_cap,
                    r_cap,
                    cell_bytes,
                    bounds=child_bounds,
                    init_lam_a=lam_a,
                    init_lam_r=lam_r,
                    max_iters=child_dual_iters,
                )
                dp_calls += child_dual_iters + 2
                if c_feas is not None and (best is None or c_feas.obj < best.obj - 1e-14):
                    best = c_feas
                if ref_cand is None or not math.isfinite(ref_lb):
                    continue
                if ref_lb > c_lb:
                    c_lb, c_lb_cand, c_la, c_lr = ref_lb, ref_cand, ref_la, ref_lr
                if best is not None and c_lb >= best.obj - _OPT_TOL:
                    continue

            heapq.heappush(
                heap,
                (c_lb, next_id, tuple(sorted(child_bounds.items())), c_lb_cand, c_la, c_lr),
            )
            next_id += 1

    if not heap:
        if best is None:
            return None, float("inf"), True, nodes
        return best, best.obj, True, nodes
    remaining_lb = min(item[0] for item in heap)
    certified = best is not None and (best.obj - remaining_lb <= _OPT_TOL)
    return best, max(root_lb, remaining_lb), certified, nodes
