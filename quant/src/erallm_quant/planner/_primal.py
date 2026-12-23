"""Deterministic primal greedy repair and feasible local polish for joint allocation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction

from ._dp import (
    _allowed_indices,
    _Candidate,
    _eval_choices,
    _is_feasible,
    _safe_float_from_fraction,
    _site_exact_obj,
    _SiteProblem,
    _strictly_better,
    _violation,
)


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
            return _eval_choices(probs, cur.choices)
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
                nobj = cur.obj - p.obj[cur_k] + p.obj[k] if math.isfinite(cur.obj) else cur.obj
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
                delta_f = (
                    (nobj - cur.obj) if (math.isfinite(nobj) and math.isfinite(cur.obj)) else 0.0
                )
                ratio = max(0.0, delta_f) / dv
                key = (ratio, nobj if math.isfinite(nobj) else 0.0, i, k, nc)
                if best_move is None or key[:4] < best_move[:4]:
                    best_move = key
        if best_move is None:
            return None
        cur = best_move[4]
    return _eval_choices(probs, cur.choices) if _is_feasible(cur, b_cap, a_cap, r_cap) else None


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
        best_single: tuple[Fraction, int, int, _Candidate] | None = None
        for i, p in enumerate(probs):
            cur_k = cur.choices[i]
            cur_ok = p.obj[cur_k]
            cur_ex = _site_exact_obj(p, cur_k)
            for k in allowed_by_site[i]:
                if k == cur_k:
                    continue
                if math.isfinite(p.obj[k]) and math.isfinite(cur_ok) and p.obj[k] > cur_ok:
                    continue
                k_ex = _site_exact_obj(p, k)
                if k_ex >= cur_ex:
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
                new_exact = cur.exact_obj - cur_ex + k_ex
                if not _strictly_better(new_exact, cur.exact_obj):
                    continue
                new_ch = (*cur.choices[:i], k, *cur.choices[i + 1 :])
                nc = _Candidate(
                    choices=new_ch,
                    b=nb,
                    a=na,
                    r=nr,
                    obj=_safe_float_from_fraction(new_exact),
                    exact_obj=new_exact,
                )
                key = (nc.exact_obj, i, k, nc)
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

        best_swap: tuple[Fraction, int, int, int, int, _Candidate] | None = None
        for i, ki, dbi, dai, dri, doi in ups[:64]:
            pi = probs[i]
            cki = cur.choices[i]
            d_ex_i = _site_exact_obj(pi, ki) - _site_exact_obj(pi, cki)
            for j, kj, dbj, daj, drj, doj in downs[:64]:
                if i == j:
                    continue
                if (
                    math.isfinite(doi)
                    and math.isfinite(doj)
                    and doi + doj > 1e-12 * max(abs(doi), abs(doj), 1.0)
                ):
                    continue
                if cur.b + dbi + dbj > b_cap:
                    continue
                if a_cap is not None and cur.a + dai + daj > a_cap:
                    continue
                if r_cap is not None and cur.r + dri + drj > r_cap:
                    continue
                pj = probs[j]
                ckj = cur.choices[j]
                delta_ex = d_ex_i + (_site_exact_obj(pj, kj) - _site_exact_obj(pj, ckj))
                if delta_ex >= 0:
                    continue
                new_exact = cur.exact_obj + delta_ex
                new_ch = list(cur.choices)
                new_ch[i] = ki
                new_ch[j] = kj
                nc = _Candidate(
                    choices=tuple(new_ch),
                    b=cur.b + dbi + dbj,
                    a=cur.a + dai + daj,
                    r=cur.r + dri + drj,
                    obj=_safe_float_from_fraction(new_exact),
                    exact_obj=new_exact,
                )
                key = (nc.exact_obj, i, ki, j, kj, nc)
                if best_swap is None or key[:5] < best_swap[:5]:
                    best_swap = key
        if best_swap is None:
            break
        cur = best_swap[5]
    return cur
