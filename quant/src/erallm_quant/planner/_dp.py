"""Internal 1D DP (conservative primal vs relaxed dual), greedy repair, and feasible polish."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from erallm_quant.config.guards import _req

from .sites import Site, SiteOption

_MAX_DP_CELLS = 2_000_000
_DUAL_CONV_REL_TOL = 1e-12
_VALID_ROUNDING = ("ceil", "floor")


_ExactBound = Fraction | float  # finite bounds are exact Fraction; +-inf stays float


def _to_exact_bound(val: _ExactBound) -> _ExactBound:
    """Convert any finite float to exact `Fraction`, preserving `+-inf`."""
    if isinstance(val, Fraction):
        return val
    return Fraction(val) if math.isfinite(val) else float(val)


def _is_finite_bound(val: _ExactBound) -> bool:
    return isinstance(val, Fraction) or math.isfinite(val)


def _dual_tol(scale: float) -> float:
    """Scale-relative tolerance ONLY for dual-search convergence (never pruning/certification)."""
    s = abs(float(scale))
    return _DUAL_CONV_REL_TOL * s if (math.isfinite(s) and s > 0.0) else 0.0


def _dual_converged(upper: _ExactBound, lower: _ExactBound) -> bool:
    """Approximate convergence test ONLY for stopping dual ascent early (never certifies optimality)."""
    if not (_is_finite_bound(upper) and _is_finite_bound(lower)):
        return False
    u_f = float(upper)
    l_f = float(lower)
    if not (math.isfinite(u_f) and math.isfinite(l_f)):
        return False
    return (u_f - l_f) <= _dual_tol(max(abs(u_f), abs(l_f)))


def _exact_certified(upper: _ExactBound, lower: _ExactBound) -> bool:
    """Exact zero-tolerance arbitrary-precision optimality/pruning check (`lower >= upper`)."""
    if not (_is_finite_bound(upper) and _is_finite_bound(lower)):
        return False
    return _to_exact_bound(lower) >= _to_exact_bound(upper)


def _strictly_better(new_obj: _ExactBound, cur_obj: _ExactBound) -> bool:
    """Exact zero-tolerance arbitrary-precision improvement check (`new_obj < cur_obj`)."""
    if not _is_finite_bound(new_obj):
        return False
    if not _is_finite_bound(cur_obj):
        return True
    return _to_exact_bound(new_obj) < _to_exact_bound(cur_obj)


def _strictly_greater(new_val: _ExactBound, cur_val: _ExactBound) -> bool:
    """Scale-relative dual ascent progress check (used only to track subgradient step progress)."""
    if not _is_finite_bound(new_val):
        return False
    if not _is_finite_bound(cur_val):
        return True
    nv_f = float(new_val)
    cv_f = float(cur_val)
    return nv_f > cv_f + _dual_tol(max(abs(nv_f), abs(cv_f)))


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
    exact_obj: Fraction = Fraction(0)


def _eval_choices(probs: Sequence[_SiteProblem], choices: Sequence[int]) -> _Candidate:
    tb = 0
    ta = 0
    tr = 0
    exact_obj = Fraction(0)
    for p, idx in zip(probs, choices, strict=True):
        tb += p.b[idx]
        ta += p.a[idx]
        tr += p.r[idx]
        exact_obj += Fraction(p.obj[idx])
    return _Candidate(
        choices=tuple(int(c) for c in choices),
        b=tb,
        a=ta,
        r=tr,
        obj=float(exact_obj),
        exact_obj=exact_obj,
    )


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


def _floor_fraction_to_float(val: Fraction) -> float:
    """Convert an exact `Fraction` to the largest IEEE-754 float64 `<= val`."""
    f = float(val)
    if not math.isfinite(f):
        return f
    if Fraction(f) > val:
        f = math.nextafter(f, -math.inf)
    return f


def _two_sum_np(a: np.ndarray, b: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knuth error-free transformation: `s + e == a + b` exactly for finite float64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _solve_1d_dp_exact_int(
    probs: Sequence[_SiteProblem],
    option_costs: Sequence[Sequence[float]],
    allowed_by_site: Sequence[tuple[int, ...]],
    delta_c_by_site: Sequence[dict[int, int]],
    c_cap: int,
) -> tuple[tuple[int, ...], Fraction, bool] | None:
    """Exact arbitrary-precision dyadic integer 1D DP (zero floating-point rounding error)."""
    n_sites = len(probs)
    min_exp = 0
    has_finite = False
    ratios: list[dict[int, tuple[int, int]]] = []
    for i in range(n_sites):
        rmap: dict[int, tuple[int, int]] = {}
        costs_i = option_costs[i]
        dmap = delta_c_by_site[i]
        for k in allowed_by_site[i]:
            if dmap[k] > c_cap:
                continue
            c = float(costs_i[k])
            if not math.isfinite(c):
                continue
            num, den = c.as_integer_ratio()
            exp = -(den.bit_length() - 1)
            rmap[k] = (num, exp)
            if not has_finite or exp < min_exp:
                min_exp = exp
                has_finite = True
        ratios.append(rmap)
    if not has_finite:
        return None

    int_costs: list[dict[int, int]] = []
    for rmap in ratios:
        int_costs.append({k: num << (exp - min_exp) for k, (num, exp) in rmap.items()})

    dp_cur: list[int | None] = [None] * (c_cap + 1)
    dp_cur[0] = 0
    back_opt: list[list[int]] = [[-1] * (c_cap + 1) for _ in range(n_sites)]
    hi_prev = 0
    fixed_offset = 0
    fixed_singletons: dict[int, int] = {}

    for i in range(n_sites):
        allowed_i = allowed_by_site[i]
        ic = int_costs[i]
        if len(allowed_i) == 1:
            k0 = allowed_i[0]
            if k0 not in ic:
                return None
            fixed_offset += ic[k0]
            fixed_singletons[i] = k0
            continue
        dmap = delta_c_by_site[i]
        max_dc = 0
        for k in allowed_i:
            dc = dmap[k]
            if dc <= c_cap and k in ic and dc > max_dc:
                max_dc = dc
        hi_next = min(c_cap, hi_prev + max_dc)
        dp_nxt: list[int | None] = [None] * (hi_next + 1)
        back_i = back_opt[i]
        for k in allowed_i:
            if k not in ic:
                continue
            dc = dmap[k]
            if dc > c_cap:
                continue
            cost_i = ic[k]
            src_end = min(hi_prev, c_cap - dc) + 1
            for s_idx in range(src_end):
                prev_v = dp_cur[s_idx]
                if prev_v is None:
                    continue
                cand_v = prev_v + cost_i
                dst_idx = s_idx + dc
                cur_dst = dp_nxt[dst_idx]
                if cur_dst is None or cand_v < cur_dst:
                    dp_nxt[dst_idx] = cand_v
                    back_i[dst_idx] = k
        dp_cur = dp_nxt + [None] * (c_cap - hi_next)
        hi_prev = hi_next

    best_c = -1
    best_int: int | None = None
    for c_idx in range(hi_prev + 1):
        v = dp_cur[c_idx]
        if v is not None and (best_int is None or v < best_int):
            best_int = v
            best_c = c_idx
    if best_int is None or best_c < 0:
        return None

    chosen = [0] * n_sites
    cur_c = best_c
    for i in range(n_sites - 1, -1, -1):
        if i in fixed_singletons:
            chosen[i] = fixed_singletons[i]
            continue
        k = back_opt[i][cur_c]
        if k < 0:
            return None
        chosen[i] = k
        cur_c -= delta_c_by_site[i][k]

    tot_int = best_int + fixed_offset
    if min_exp >= 0:
        exact_frac = Fraction(tot_int << min_exp, 1)
    else:
        exact_frac = Fraction(tot_int, 1 << (-min_exp))
    return tuple(chosen), exact_frac, True


def _solve_1d_dp_fast_f64(
    probs: Sequence[_SiteProblem],
    option_costs: Sequence[Sequence[float]],
    allowed_by_site: Sequence[tuple[int, ...]],
    delta_c_by_site: Sequence[dict[int, int]],
    c_cap: int,
) -> tuple[tuple[int, ...], _ExactBound, bool] | None:
    """Fast vectorized float64 1D DP with rigorous scalar IEEE-754 ULP error-bound induction."""
    n_sites = len(probs)
    dp_cur = np.full((c_cap + 1,), np.inf, dtype=np.float64)
    dp_nxt = np.empty((c_cap + 1,), dtype=np.float64)
    dp_cur[0] = 0.0
    max_n_opts = max((len(p.options) for p in probs), default=0)
    back_dtype = np.int16 if max_n_opts <= 32767 else np.int32
    back_opt = np.full((n_sites, c_cap + 1), -1, dtype=back_dtype)
    hi_prev = 0
    fixed_costs: list[float] = []
    fixed_singletons: dict[int, int] = {}
    abs_bound = Fraction(0)
    err_frac = Fraction(0)
    overflowed = False

    for i in range(n_sites):
        allowed_i = allowed_by_site[i]
        costs_i = option_costs[i]
        if len(allowed_i) == 1:
            k0 = allowed_i[0]
            c0 = float(costs_i[k0])
            if not math.isfinite(c0):
                return None
            fixed_costs.append(c0)
            fixed_singletons[i] = k0
            continue

        dmap = delta_c_by_site[i]
        max_dc = 0
        max_c_abs = Fraction(0)
        for k in allowed_i:
            dc = dmap[k]
            if dc <= c_cap:
                if dc > max_dc:
                    max_dc = dc
                ck = float(costs_i[k])
                if math.isfinite(ck):
                    ac = abs(Fraction(ck))
                    if ac > max_c_abs:
                        max_c_abs = ac
        hi_next = min(c_cap, hi_prev + max_dc)
        dp_nxt[: hi_next + 1] = np.inf

        cand_abs = abs_bound + max_c_abs
        if cand_abs > 0:
            u_f = float(cand_abs)
            if not math.isfinite(u_f):
                overflowed = True
            else:
                if Fraction(u_f) < cand_abs:
                    u_f = math.nextafter(u_f, math.inf)
                if not math.isfinite(u_f):
                    overflowed = True
                else:
                    e_i = Fraction(math.ulp(u_f)) / 2
                    err_frac += e_i
                    abs_bound = cand_abs + e_i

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

    if overflowed:
        min_ch = tuple(
            min(allowed_by_site[i], key=lambda k: (probs[i].b[k], option_costs[i][k]))
            for i in range(n_sites)
        )
        return min_ch, -float("inf"), False

    valid = dp_cur[: hi_prev + 1]
    best_c = int(np.argmin(valid))
    best_val = float(valid[best_c])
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

    exact_val_frac = Fraction(best_val) + sum((Fraction(c) for c in fixed_costs), Fraction(0))
    if err_frac == 0:
        return tuple(chosen), exact_val_frac, True
    return tuple(chosen), exact_val_frac - 2 * err_frac, False


def _solve_1d_dp(
    probs: Sequence[_SiteProblem],
    option_costs: Sequence[Sequence[float]],
    b_cap: int,
    cell_bytes: int,
    *,
    bounds: Mapping[int, tuple[int, int]] | None = None,
    rounding: str = "ceil",
    exact_int_cell_limit: int = 0,
) -> tuple[tuple[int, ...], _ExactBound, bool] | None:
    """1D multiple-choice knapsack DP over disk cells with exact double-double & dyadic fallback.

    Returns `(chosen_indices, rigorous_lower_bound, dp_exact)`:
    - `rounding="ceil"`: conservative inner approximation (`ceil(delta_B / cell_bytes)`),
      guaranteed disk-feasible (`sum(b) <= b_cap`).
    - `rounding="floor"`: relaxed outer approximation (`floor(delta_B / cell_bytes)`),
      guaranteed valid exact `Fraction` lower bound (`rigorous_lower_bound <= opt_exact`).
    - `dp_exact`: True iff the DP accumulated zero rounding loss (either exact double-double
      with `err_frac == 0` or exact dyadic integer DP fallback).
    """
    _req(rounding in _VALID_ROUNDING, f"invalid DP rounding={rounding!r}")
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
        if rounding == "ceil":
            delta_c_by_site.append(
                {k: (p.b[k] - mb + cell_bytes - 1) // cell_bytes for k in allowed_by_site[i]}
            )
        else:
            delta_c_by_site.append({k: (p.b[k] - mb) // cell_bytes for k in allowed_by_site[i]})

    if exact_int_cell_limit == 0 and (n_sites * (c_cap + 1)) > 40_000:
        return _solve_1d_dp_fast_f64(probs, option_costs, allowed_by_site, delta_c_by_site, c_cap)

    dp_hi = np.full((c_cap + 1,), np.inf, dtype=np.float64)
    dp_lo = np.zeros((c_cap + 1,), dtype=np.float64)
    nxt_hi = np.empty((c_cap + 1,), dtype=np.float64)
    nxt_lo = np.empty((c_cap + 1,), dtype=np.float64)
    dp_hi[0] = 0.0
    max_n_opts = max((len(p.options) for p in probs), default=0)
    back_dtype = np.int16 if max_n_opts <= 32767 else np.int32
    back_opt = np.full((n_sites, c_cap + 1), -1, dtype=back_dtype)
    hi_prev = 0
    fixed_costs: list[float] = []
    fixed_singletons: dict[int, int] = {}
    step_max_errs: list[float] = []
    overflowed = False

    for i in range(n_sites):
        allowed_i = allowed_by_site[i]
        costs_i = option_costs[i]
        if len(allowed_i) == 1:
            k0 = allowed_i[0]
            c0 = float(costs_i[k0])
            if not math.isfinite(c0):
                return None
            fixed_costs.append(c0)
            fixed_singletons[i] = k0
            continue

        dmap = delta_c_by_site[i]
        max_dc = 0
        for k in allowed_i:
            dc = dmap[k]
            if dc <= c_cap and dc > max_dc:
                max_dc = dc
        hi_next = min(c_cap, hi_prev + max_dc)
        nxt_hi[: hi_next + 1] = np.inf
        nxt_lo[: hi_next + 1] = 0.0
        step_max_err = 0.0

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
            src_hi = dp_hi[:src_end]
            src_lo = dp_lo[:src_end]
            finite = np.isfinite(src_hi)
            if not bool(finite.any()):
                continue
            s, e1 = _two_sum_np(np.where(finite, src_hi, 0.0), cost)
            t, e2 = _two_sum_np(np.where(finite, src_lo, 0.0), e1)
            c_hi, c_lo = _two_sum_np(s, t)
            if not bool((np.isfinite(c_hi) & np.isfinite(c_lo) & np.isfinite(e2)).all()):
                overflowed = True
            c_hi = np.where(finite, c_hi, np.inf)
            c_lo = np.where(finite, c_lo, 0.0)
            err_k = float(np.max(np.abs(np.where(finite, e2, 0.0))))
            if not math.isfinite(err_k):
                overflowed = True
            elif err_k > step_max_err:
                step_max_err = err_k

            d_hi = nxt_hi[dc : dc + src_end]
            d_lo = nxt_lo[dc : dc + src_end]
            better = (c_hi < d_hi) | ((c_hi == d_hi) & (c_lo < d_lo))
            if bool(better.any()):
                d_hi[better] = c_hi[better]
                d_lo[better] = c_lo[better]
                back_opt[i, dc : dc + src_end][better] = k
        if step_max_err > 0.0:
            step_max_errs.append(step_max_err)
        dp_hi, nxt_hi = nxt_hi, dp_hi
        dp_lo, nxt_lo = nxt_lo, dp_lo
        hi_prev = hi_next

    err_frac = sum((Fraction(e) for e in step_max_errs), Fraction(0))
    if (
        (overflowed or err_frac > 0)
        and exact_int_cell_limit > 0
        and (n_sites * (c_cap + 1) <= exact_int_cell_limit)
    ):
        return _solve_1d_dp_exact_int(probs, option_costs, allowed_by_site, delta_c_by_site, c_cap)

    if overflowed:
        min_ch = tuple(
            min(allowed_by_site[i], key=lambda k: (probs[i].b[k], option_costs[i][k]))
            for i in range(n_sites)
        )
        return min_ch, -float("inf"), False

    valid_hi = dp_hi[: hi_prev + 1]
    valid_lo = dp_lo[: hi_prev + 1]
    min_hi = float(np.min(valid_hi))
    if not math.isfinite(min_hi):
        return None
    ties = np.flatnonzero(valid_hi == min_hi)
    best_c = int(ties[int(np.argmin(valid_lo[ties]))])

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

    exact_val_frac = (
        Fraction(float(valid_hi[best_c]))
        + Fraction(float(valid_lo[best_c]))
        + sum((Fraction(c) for c in fixed_costs), Fraction(0))
    )
    if err_frac == 0:
        return tuple(chosen), exact_val_frac, True
    # Rigorous exact Fraction lower bound: by induction |D_dd - D_true| <= err_frac everywhere,
    # subtracting 2 * err_frac guarantees a strictly sound lower bound (never falsely certifies).
    return tuple(chosen), exact_val_frac - 2 * err_frac, False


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
    rounding: str = "floor",
) -> tuple[_Candidate, _ExactBound] | None:
    """Solve Lagrangian subproblem; `rounding='floor'` yields a guaranteed valid exact dual LB."""
    allowed_by_site = _allowed_indices(probs, bounds)
    min_a = [
        min(p.a[k] for k in al) if a_cap is not None else 0
        for p, al in zip(probs, allowed_by_site, strict=True)
    ]
    min_r = [
        min(p.r[k] for k in al) if r_cap is not None else 0
        for p, al in zip(probs, allowed_by_site, strict=True)
    ]
    costs = [
        [
            p.obj[k]
            + (lam_a * float(p.a[k] - ma) if a_cap is not None else 0.0)
            + (lam_r * float(p.r[k] - mr) if r_cap is not None else 0.0)
            for k in range(len(p.options))
        ]
        for p, ma, mr in zip(probs, min_a, min_r, strict=True)
    ]
    small_exact_cap = 4_096 if len(probs) <= 16 else 0
    res = _solve_1d_dp(
        probs,
        costs,
        b_cap,
        cell_bytes,
        bounds=bounds,
        rounding=rounding,
        exact_int_cell_limit=small_exact_cap,
    )
    if res is None:
        return None
    choices, dp_lb_val, _dp_exact = res
    cand = _eval_choices(probs, choices)
    if not _is_finite_bound(dp_lb_val):
        return cand, -float("inf")
    lam_round_err = Fraction(0)
    if (a_cap is not None and lam_a != 0.0) or (r_cap is not None and lam_r != 0.0):
        fa = Fraction(lam_a) if (a_cap is not None and lam_a != 0.0) else Fraction(0)
        fr = Fraction(lam_r) if (r_cap is not None and lam_r != 0.0) else Fraction(0)
        for p, al, ma, mr, c_row in zip(probs, allowed_by_site, min_a, min_r, costs, strict=True):
            site_err = Fraction(0)
            for k in al:
                exact_c = Fraction(p.obj[k])
                if fa:
                    exact_c += fa * (p.a[k] - ma)
                if fr:
                    exact_c += fr * (p.r[k] - mr)
                err_k = abs(exact_c - Fraction(c_row[k]))
                if err_k > site_err:
                    site_err = err_k
            lam_round_err += site_err
    # For every feasible x: obj(x) >= L_exact(x) + lam*(min - cap) >= L_approx(x) - lam_round_err + lam*(min - cap)
    # >= dp_lb_val - lam_round_err + lam*(min - cap). Holds unconditionally in exact Fraction arithmetic.
    dual_lb = _to_exact_bound(dp_lb_val)
    assert isinstance(dual_lb, Fraction)
    dual_lb -= lam_round_err
    if a_cap is not None and lam_a != 0.0:
        dual_lb += Fraction(lam_a) * (sum(min_a) - a_cap)
    if r_cap is not None and lam_r != 0.0:
        dual_lb += Fraction(lam_r) * (sum(min_r) - r_cap)
    return cand, dual_lb
