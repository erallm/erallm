"""Internal 1D DP (conservative primal vs relaxed dual), greedy repair, and feasible polish."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from erallm_quant.config.guards import _req

from .sites import Site, SiteOption

_MAX_DP_CELLS = 2_000_000
_DUAL_CONV_REL_TOL = 1e-12
_VALID_ROUNDING = ("ceil", "floor")


def _dual_tol(scale: float) -> float:
    """Scale-relative tolerance ONLY for dual-search convergence (never pruning/certification)."""
    s = abs(float(scale))
    return _DUAL_CONV_REL_TOL * s if (math.isfinite(s) and s > 0.0) else 0.0


def _dual_converged(upper: float, lower: float) -> bool:
    """Approximate convergence test ONLY for stopping dual ascent early (never certifies optimality)."""
    if not (math.isfinite(upper) and math.isfinite(lower)):
        return False
    return (upper - lower) <= _dual_tol(max(abs(upper), abs(lower)))


def _exact_certified(upper: float, lower: float) -> bool:
    """Exact zero-tolerance optimality/pruning check (`lower >= upper`, strictly sound)."""
    if not (math.isfinite(upper) and math.isfinite(lower)):
        return False
    return lower >= upper


def _strictly_better(new_obj: float, cur_obj: float) -> bool:
    """Exact zero-tolerance improvement check (`new_obj < cur_obj`)."""
    if not math.isfinite(new_obj):
        return False
    if not math.isfinite(cur_obj):
        return True
    return new_obj < cur_obj


def _strictly_greater(new_val: float, cur_val: float) -> bool:
    """Scale-relative dual ascent progress check (used only to track subgradient step progress)."""
    if not math.isfinite(new_val):
        return False
    if not math.isfinite(cur_val):
        return True
    return new_val > cur_val + _dual_tol(max(abs(new_val), abs(cur_val)))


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
    objs: list[float] = []
    for p, idx in zip(probs, choices, strict=True):
        tb += p.b[idx]
        ta += p.a[idx]
        tr += p.r[idx]
        objs.append(p.obj[idx])
    return _Candidate(choices=tuple(int(c) for c in choices), b=tb, a=ta, r=tr, obj=math.fsum(objs))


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
    rounding: str = "ceil",
) -> tuple[tuple[int, ...], float] | None:
    """1D multiple-choice knapsack DP over disk cells.

    - `rounding="ceil"`: conservative inner approximation (`ceil(delta_B / cell_bytes)`),
      guaranteed disk-feasible (`sum(b) <= b_cap`).
    - `rounding="floor"`: relaxed outer approximation (`floor(delta_B / cell_bytes)`),
      guaranteed valid lower bound (`opt_floor <= opt_exact`) because every feasible assignment
      satisfies `sum(floor(d_i / C)) <= floor(sum(d_i) / C) <= floor(slack_B / C)`.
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
    rounding: str = "floor",
) -> tuple[_Candidate, float] | None:
    """Solve Lagrangian subproblem; `rounding='floor'` yields a guaranteed valid dual lower bound."""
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
    res = _solve_1d_dp(probs, costs, b_cap, cell_bytes, bounds=bounds, rounding=rounding)
    if res is None:
        return None
    choices, _dp_val = res
    cand = _eval_choices(probs, choices)
    # Exact integer (cand.a - a_cap) / (cand.r - r_cap) + fsum prevents float64 cancellation.
    terms: list[float] = [cand.obj]
    if a_cap is not None and lam_a != 0.0:
        terms.append(lam_a * float(cand.a - a_cap))
    if r_cap is not None and lam_r != 0.0:
        terms.append(lam_r * float(cand.r - r_cap))
    dual_lb = math.fsum(terms)
    return cand, dual_lb


def _greedy_repair(
    probs: Sequence[_SiteProblem],
    start: _Candidate,
    b_cap: int,
    a_cap: int | None,
    r_cap: int | None,
    *,
    bounds: Mapping[int, tuple[int, int]] | None = None,
) -> _Candidate | None:
    """Deterministically repair an infeasible candidate into `(B, A, R)` feasibility."""
    allowed_by_site = _allowed_indices(probs, bounds)
    cur = start
    max_iters = sum(len(al) for al in allowed_by_site) + 16
    for _ in range(max_iters):
        cur_v = _violation(cur, b_cap, a_cap, r_cap)
        if cur_v <= 0.0:
            return cur
        best_move: tuple[float, float, int, int, _Candidate] | None = None
        for i, p in enumerate(probs):
            cur_k = cur.choices[i]
            for k in allowed_by_site[i]:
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
    bounds: Mapping[int, tuple[int, int]] | None = None,
) -> _Candidate:
    """Deterministically improve a feasible candidate via single-site upgrades and 1-for-1 swaps."""
    allowed_by_site = _allowed_indices(probs, bounds)
    cur = start
    n_sites = len(probs)

    max_single_iters = sum(len(al) for al in allowed_by_site) + 16
    for _ in range(max_single_iters):
        best_single: tuple[float, int, int, _Candidate] | None = None
        for i, p in enumerate(probs):
            cur_k = cur.choices[i]
            for k in allowed_by_site[i]:
                if k == cur_k:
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
                new_ch = (*cur.choices[:i], k, *cur.choices[i + 1 :])
                nc = _eval_choices(probs, new_ch)
                if not _strictly_better(nc.obj, cur.obj):
                    continue
                key = (nc.obj, i, k, nc)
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
            for k in allowed_by_site[i]:
                if k == ck:
                    continue
                db = p.b[k] - p.b[ck]
                da = p.a[k] - p.a[ck]
                dr = p.r[k] - p.r[ck]
                do = p.obj[k] - p.obj[ck]
                if do < 0.0:
                    ups.append((i, k, db, da, dr, do))
                elif db < 0 or da < 0 or dr < 0:
                    downs.append((i, k, db, da, dr, do))
        if not ups or not downs:
            break
        ups.sort(key=lambda t: (t[5], t[0], t[1]))
        downs.sort(key=lambda t: (t[5], t[0], t[1]))

        best_swap: tuple[float, int, int, int, int, _Candidate] | None = None
        for i, ki, dbi, dai, dri, doi in ups[:64]:
            for j, kj, dbj, daj, drj, doj in downs[:64]:
                if i == j:
                    continue
                if doi + doj >= 0.0 or cur.b + dbi + dbj > b_cap:
                    continue
                if a_cap is not None and cur.a + dai + daj > a_cap:
                    continue
                if r_cap is not None and cur.r + dri + drj > r_cap:
                    continue
                new_ch = list(cur.choices)
                new_ch[i] = ki
                new_ch[j] = kj
                nc = _eval_choices(probs, new_ch)
                if not _strictly_better(nc.obj, cur.obj):
                    continue
                key = (nc.obj, i, ki, j, kj, nc)
                if best_swap is None or key[:5] < best_swap[:5]:
                    best_swap = key
        if best_swap is None:
            break
        cur = best_swap[5]
    return cur
