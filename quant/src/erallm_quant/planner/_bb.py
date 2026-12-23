"""Lagrangian dual search (floor-relaxed lower bounds) and frontier-preserving bounded B&B."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ._dp import (
    _Candidate,
    _dual_converged,
    _dual_tol,
    _eval_choices,
    _exact_certified,
    _ExactBound,
    _is_feasible,
    _is_finite_bound,
    _lagrangian_dp,
    _safe_float_from_fraction,
    _SiteProblem,
    _solve_1d_dp,
    _strictly_better,
    _strictly_greater,
    _to_exact_bound,
    _violation,
)
from ._primal import _greedy_repair


@dataclass(frozen=True)
class _DualResult:
    best_feas: _Candidate | None
    lb_cand: _Candidate | None
    lower_bound: _ExactBound
    lam_a: float
    lam_r: float
    proven_infeasible: bool
    dp_calls: int


@dataclass(frozen=True)
class _BBResult:
    best: _Candidate | None
    lower_bound: _ExactBound
    proven_optimal: bool
    proven_infeasible: bool
    exhausted: bool
    nodes: int
    open_nodes: int
    node_lower_bounds: tuple[_ExactBound, ...]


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
    hi_raw = obj_span / float(max(1, c0_val - cap)) if obj_span > 0.0 else 1e-12
    hi = min(hi_raw, 1e150) if math.isfinite(hi_raw) else 1e150
    for _ in range(36):
        c_hi = record_fn(hi, 0.0) if is_resident else record_fn(0.0, hi)
        if c_hi is None:
            return
        metric = c_hi.a if is_resident else c_hi.r
        if metric <= cap:
            break
        lo = hi
        nxt_hi = hi * 2.0
        if not math.isfinite(nxt_hi) or nxt_hi > 1e150:
            break
        hi = nxt_hi
    for _ in range(max_iters):
        mid = lo + 0.5 * (hi - lo)
        if not math.isfinite(mid) or hi - lo <= 1e-15 * max(1.0, hi):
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
    max_dp_calls: int | None = None,
    exact_cells: bool = False,
) -> _DualResult:
    """Solve floor-relaxed Lagrangian dual over `(lam_a, lam_r) >= 0` + primal ceil/repair seeds."""
    best_feas: _Candidate | None = None
    best_lb_cand: _Candidate | None = None
    best_lb: _ExactBound = -float("inf")
    best_la = float(init_lam_a)
    best_lr = float(init_lam_r)
    repair_seeds: list[_Candidate] = []
    dp_calls = 0
    infeasible = False

    def _can_call() -> bool:
        return max_dp_calls is None or dp_calls < max_dp_calls

    def _consider_primal(cand: _Candidate) -> None:
        nonlocal best_feas
        if _is_feasible(cand, b_cap, a_cap, r_cap):
            if best_feas is None or _strictly_better(cand.exact_obj, best_feas.exact_obj):
                best_feas = cand
        else:
            repair_seeds.append(cand)

    def _record(lam_a: float, lam_r: float) -> _Candidate | None:
        nonlocal best_lb_cand, best_lb, best_la, best_lr, dp_calls, infeasible
        if not _can_call():
            return None
        dp_calls += 1
        out = _lagrangian_dp(
            probs, b_cap, a_cap, r_cap, lam_a, lam_r, cell_bytes, bounds=bounds, rounding="floor"
        )
        if out is None:
            infeasible = True
            return None
        cand, lb = out
        if _strictly_greater(lb, best_lb) or (
            _is_finite_bound(lb) and (not _is_finite_bound(best_lb) or lb > best_lb)
        ):
            best_lb = lb
            best_lb_cand = cand
            best_la = lam_a
            best_lr = lam_r
        _consider_primal(cand)
        return cand

    def _run_min_cap_check(
        costs: Sequence[Sequence[float]],
        *,
        exact_int_inputs: bool = False,
    ) -> tuple[_Candidate, bool] | None:
        nonlocal dp_calls, infeasible
        if not _can_call():
            return None
        dp_calls += 1
        res = _solve_1d_dp(probs, costs, b_cap, cell_bytes, bounds=bounds, rounding="floor")
        if res is None:
            infeasible = True
            return None
        return _eval_choices(probs, res[0]), bool(res[2] and exact_int_inputs)

    c0 = _record(0.0, 0.0)
    if infeasible:
        return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
    if c0 is None:
        return _DualResult(None, None, -float("inf"), 0.0, 0.0, False, dp_calls)
    if _is_feasible(c0, b_cap, a_cap, r_cap):
        c0_lb = min(c0.exact_obj, best_lb) if _is_finite_bound(best_lb) else -float("inf")
        return _DualResult(c0, c0, c0_lb, 0.0, 0.0, False, dp_calls)
    if (init_lam_a > 0.0 or init_lam_r > 0.0) and _can_call():
        _record(init_lam_a, init_lam_r)

    raw_span = 0.0
    for p in probs:
        lo_p = min(p.obj)
        hi_p = max(p.obj)
        if math.isfinite(lo_p) and math.isfinite(hi_p):
            raw_span += hi_p - lo_p
        else:
            raw_span = float("inf")
            break
    obj_span = (
        min(raw_span, 1e150)
        if (math.isfinite(raw_span) and raw_span > 0.0)
        else (1e150 if not math.isfinite(raw_span) else 1.0)
    )

    if a_cap is None and r_cap is None:
        pass
    elif a_cap is not None and r_cap is None:
        a_exact_f = all(int(float(v)) == v for p in probs for v in p.a)
        min_a_res = _run_min_cap_check(
            [[float(v) for v in p.a] for p in probs], exact_int_inputs=a_exact_f
        )
        if infeasible:
            return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
        if min_a_res is not None:
            cand_min_a, min_a_exact = min_a_res
            if min_a_exact and cand_min_a.a > a_cap:
                return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
            _consider_primal(cand_min_a)
            if c0.a > a_cap and _can_call():
                _bisect_single_multiplier(
                    _record, a_cap, c0.a, obj_span, is_resident=True, max_iters=max_iters
                )
    elif r_cap is not None and a_cap is None:
        r_exact_f = all(int(float(v)) == v for p in probs for v in p.r)
        min_r_res = _run_min_cap_check(
            [[float(v) for v in p.r] for p in probs], exact_int_inputs=r_exact_f
        )
        if infeasible:
            return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
        if min_r_res is not None:
            cand_min_r, min_r_exact = min_r_res
            if min_r_exact and cand_min_r.r > r_cap:
                return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
            _consider_primal(cand_min_r)
            if c0.r > r_cap and _can_call():
                _bisect_single_multiplier(
                    _record, r_cap, c0.r, obj_span, is_resident=False, max_iters=max_iters
                )
    else:
        assert a_cap is not None and r_cap is not None
        a_exact_f = all(int(float(v)) == v for p in probs for v in p.a)
        r_exact_f = all(int(float(v)) == v for p in probs for v in p.r)
        for wa, wr in (
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0 / float(max(1, a_cap)), 1.0 / float(max(1, r_cap))),
        ):
            fc = [
                [wa * float(p.a[k]) + wr * float(p.r[k]) for k in range(len(p.options))]
                for p in probs
            ]
            exact_in = (wa == 1.0 and wr == 0.0 and a_exact_f) or (
                wa == 0.0 and wr == 1.0 and r_exact_f
            )
            cf_res = _run_min_cap_check(fc, exact_int_inputs=exact_in)
            if infeasible:
                return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
            if cf_res is None:
                break
            cf, cf_exact = cf_res
            if wa == 1.0 and wr == 0.0 and cf_exact and cf.a > a_cap:
                return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
            if wa == 0.0 and wr == 1.0 and cf_exact and cf.r > r_cap:
                return _DualResult(None, None, float("inf"), 0.0, 0.0, True, dp_calls)
            _consider_primal(cf)

        if c0.a > a_cap and _can_call():
            _bisect_single_multiplier(
                _record, a_cap, c0.a, obj_span, is_resident=True, max_iters=min(20, max_iters)
            )
        if (
            c0.r > r_cap
            and _can_call()
            and (best_feas is None or not _dual_converged(best_feas.exact_obj, best_lb))
        ):
            _bisect_single_multiplier(
                _record, r_cap, c0.r, obj_span, is_resident=False, max_iters=min(20, max_iters)
            )

        if _can_call() and (best_feas is None or not _dual_converged(best_feas.exact_obj, best_lb)):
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
                if _strictly_greater(best_lb, prev_best_lb):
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
                best_lb_f = _safe_float_from_fraction(best_lb)
                if not math.isfinite(best_lb_f):
                    break
                target_ub = (
                    best_feas.obj
                    if (best_feas is not None and math.isfinite(best_feas.obj))
                    else (best_lb_f + obj_span / float(it + 1))
                )
                if not math.isfinite(target_ub):
                    break
                gap_floor = max(
                    _dual_tol(max(abs(target_ub), abs(best_lb_f), obj_span)),
                    1e-30 * obj_span,
                )
                gap_est = max(gap_floor, target_ub - best_lb_f)
                nxt_la = max(0.0, la + step_scale * gap_est * (ga * scale_a) / g_norm2 * scale_a)
                nxt_lr = max(0.0, lr + step_scale * gap_est * (gr * scale_r) / g_norm2 * scale_r)
                if not (math.isfinite(nxt_la) and math.isfinite(nxt_lr)):
                    break
                la = min(nxt_la, 1e150)
                lr = min(nxt_lr, 1e150)

    # Primal-only conservative ceil seeding when cells are non-exact (never modifies dual lower bound).
    if (
        (not exact_cells)
        and _can_call()
        and (best_feas is None or not _exact_certified(best_feas.exact_obj, best_lb))
    ):
        dp_calls += 1
        primal_out = _lagrangian_dp(
            probs,
            b_cap,
            a_cap,
            r_cap,
            best_la,
            best_lr,
            cell_bytes,
            bounds=bounds,
            rounding="ceil",
        )
        if primal_out is not None:
            _consider_primal(primal_out[0])
        if bounds is None and best_feas is None and _can_call():
            seed_weights: list[tuple[float, float]] = []
            if a_cap is not None:
                seed_weights.append((1.0, 0.0))
            if r_cap is not None:
                seed_weights.append((0.0, 1.0))
            if a_cap is not None and r_cap is not None:
                seed_weights.append((1.0 / float(max(1, a_cap)), 1.0 / float(max(1, r_cap))))
            for wa, wr in seed_weights:
                if not _can_call():
                    break
                dp_calls += 1
                fc = [
                    [wa * float(p.a[k]) + wr * float(p.r[k]) for k in range(len(p.options))]
                    for p in probs
                ]
                cres = _solve_1d_dp(probs, fc, b_cap, cell_bytes, bounds=bounds, rounding="ceil")
                if cres is not None:
                    _consider_primal(_eval_choices(probs, cres[0]))

    if repair_seeds:
        dedup = {s.choices: s for s in repair_seeds}
        max_seeds = 8 if bounds is None else 2
        ranked = sorted(
            dedup.values(),
            key=lambda c: (_violation(c, b_cap, a_cap, r_cap), c.obj, c.choices),
        )[:max_seeds]
        for seed in ranked:
            rep = _greedy_repair(probs, seed, b_cap, a_cap, r_cap, bounds=bounds)
            if rep is not None and (
                best_feas is None or _strictly_better(rep.exact_obj, best_feas.exact_obj)
            ):
                best_feas = rep

    return _DualResult(
        best_feas=best_feas,
        lb_cand=best_lb_cand,
        lower_bound=best_lb,
        lam_a=best_la,
        lam_r=best_lr,
        proven_infeasible=False,
        dp_calls=dp_calls,
    )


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
                    max(probs[t[0]].obj[t[1] : t[2] + 1]) - min(probs[t[0]].obj[t[1] : t[2] + 1]),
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
    root_lb: _ExactBound,
    root_lam_a: float,
    root_lam_r: float,
    exact_cells: bool = False,
    max_dp_calls: int | None = None,
) -> _BBResult:
    """Binary-interval best-first B&B preserving all open siblings and floor-relaxed bounds."""
    best = incumbent
    root_lb_ex = _to_exact_bound(root_lb)
    min_b = sum(min(p.b) for p in probs)
    c_cap_est = max(1, (b_cap - min_b) // cell_bytes)
    large_problem = len(probs) > 24 or (len(probs) * c_cap_est) > 400_000
    eff_max_dp_calls = (
        (40 if large_problem else 4000) if max_dp_calls is None else int(max_dp_calls)
    )
    child_dual_iters = 0 if large_problem else 6

    # Heap item: (node_lb, tie_id, bounds_tuple, lb_cand, lam_a, lam_r)
    heap: list[
        tuple[
            _ExactBound,
            int,
            tuple[tuple[int, tuple[int, int]], ...],
            _Candidate | None,
            float,
            float,
        ]
    ] = [(root_lb_ex, 0, (), root_lb_cand, root_lam_a, root_lam_r)]
    next_id = 1
    nodes = 0
    dp_calls = 0
    recorded_lbs: list[_ExactBound] = [root_lb_ex]

    while heap:
        if dp_calls >= eff_max_dp_calls:
            break
        node_lb, _, b_items, lb_cand, lam_a, lam_r = heapq.heappop(heap)
        if best is not None and _exact_certified(best.exact_obj, node_lb):
            return _BBResult(
                best=best,
                lower_bound=min(best.exact_obj, node_lb),
                proven_optimal=True,
                proven_infeasible=False,
                exhausted=False,
                nodes=nodes,
                open_nodes=0,
                node_lower_bounds=tuple(recorded_lbs),
            )
        bounds = dict(b_items)
        br = _choose_branch_site(probs, bounds, lb_cand, best)
        if br is None:
            leaf_choices = [bounds.get(i, (0, 0))[0] for i in range(len(probs))]
            leaf_cand = _eval_choices(probs, leaf_choices)
            if _is_feasible(leaf_cand, b_cap, a_cap, r_cap) and (
                best is None or _strictly_better(leaf_cand.exact_obj, best.exact_obj)
            ):
                best = leaf_cand
            continue
        br_site, lo, hi = br
        if lb_cand is not None and lo <= lb_cand.choices[br_site] < hi:
            mid = lb_cand.choices[br_site]
        else:
            mid = (lo + hi) // 2
        nodes += 1

        for sub_lo, sub_hi in ((lo, mid), (mid + 1, hi)):
            child_bounds = {**bounds, br_site: (sub_lo, sub_hi)}
            if not _child_bounds_min_feasible(probs, child_bounds, b_cap, a_cap, r_cap):
                continue

            if dp_calls >= eff_max_dp_calls:
                # Never drop an unexplored sibling: retain it on the open frontier with valid parent LB.
                heapq.heappush(
                    heap,
                    (node_lb, next_id, tuple(sorted(child_bounds.items())), None, lam_a, lam_r),
                )
                next_id += 1
                continue

            dp_calls += 1
            warm = _lagrangian_dp(
                probs,
                b_cap,
                a_cap,
                r_cap,
                lam_a,
                lam_r,
                cell_bytes,
                bounds=child_bounds,
                rounding="floor",
            )
            if warm is None:
                continue
            c_lb_cand, raw_c_lb = warm
            c_lb = max(node_lb, raw_c_lb)
            recorded_lbs.append(c_lb)
            c_la, c_lr = lam_a, lam_r
            if _is_feasible(c_lb_cand, b_cap, a_cap, r_cap) and (
                best is None or _strictly_better(c_lb_cand.exact_obj, best.exact_obj)
            ):
                best = c_lb_cand
            if best is not None and _exact_certified(best.exact_obj, c_lb):
                continue

            if child_dual_iters > 0 and dp_calls < eff_max_dp_calls:
                dual_res = _solve_dual_and_repair(
                    probs,
                    b_cap,
                    a_cap,
                    r_cap,
                    cell_bytes,
                    bounds=child_bounds,
                    init_lam_a=lam_a,
                    init_lam_r=lam_r,
                    max_iters=child_dual_iters,
                    max_dp_calls=(eff_max_dp_calls - dp_calls),
                    exact_cells=exact_cells,
                )
                dp_calls += dual_res.dp_calls
                if dual_res.best_feas is not None and (
                    best is None or _strictly_better(dual_res.best_feas.exact_obj, best.exact_obj)
                ):
                    best = dual_res.best_feas
                if dual_res.proven_infeasible:
                    continue
                if (
                    dual_res.lb_cand is not None
                    and _is_finite_bound(dual_res.lower_bound)
                    and dual_res.lower_bound > c_lb
                ):
                    c_lb = dual_res.lower_bound
                    c_lb_cand = dual_res.lb_cand
                    c_la = dual_res.lam_a
                    c_lr = dual_res.lam_r
                    recorded_lbs.append(c_lb)
                if best is not None and _exact_certified(best.exact_obj, c_lb):
                    continue

            heapq.heappush(
                heap,
                (c_lb, next_id, tuple(sorted(child_bounds.items())), c_lb_cand, c_la, c_lr),
            )
            next_id += 1

    if not heap:
        if best is None:
            return _BBResult(
                best=None,
                lower_bound=float("inf"),
                proven_optimal=False,
                proven_infeasible=True,
                exhausted=False,
                nodes=nodes,
                open_nodes=0,
                node_lower_bounds=tuple(recorded_lbs),
            )
        return _BBResult(
            best=best,
            lower_bound=best.exact_obj,
            proven_optimal=True,
            proven_infeasible=False,
            exhausted=False,
            nodes=nodes,
            open_nodes=0,
            node_lower_bounds=tuple(recorded_lbs),
        )

    remaining_lb = min(item[0] for item in heap)
    global_lb = min(best.exact_obj, remaining_lb) if best is not None else remaining_lb
    return _BBResult(
        best=best,
        lower_bound=global_lb,
        proven_optimal=False,
        proven_infeasible=False,
        exhausted=True,
        nodes=nodes,
        open_nodes=len(heap),
        node_lower_bounds=tuple(recorded_lbs),
    )
