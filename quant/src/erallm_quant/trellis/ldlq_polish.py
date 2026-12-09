"""Tile layout, LDLQ16/LDLQ2_16 quantization, and post-Viterbi scale polishing (ref + fast)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from erallm_quant import hessian
from erallm_quant._deps import require_torch

from .codec import (
    PERM,
    PERM_I,
    POLISH_KAPPA_MULT,
    POLISH_TIE_REL,
    TILE,
    TW,
    _check_finite_torch,
    polish_refine_steps,
)
from .regularize import _to_fp16_safe_torch


def tiles_rows(x: Any) -> Any:
    """`x [B, 16, n]` -> `[B * n/16, 256]` sequence order (`r * 16 + c`, then `PERM`)."""
    torch = require_torch()

    B, r, n = x.shape
    if r != TILE or n <= 0 or n % TILE != 0:
        raise ValueError(
            f"tiles_rows requires shape [B, 16, n] with n % 16 == 0, got {tuple(x.shape)}"
        )
    t = x.reshape(B, TILE, n // TILE, TILE).permute(0, 2, 1, 3).reshape(-1, TW)
    return t[:, torch.from_numpy(PERM).to(x.device)]


def untile_rows(t: Any, B: int, n: int) -> Any:
    torch = require_torch()

    t = t[:, torch.from_numpy(PERM_I).to(t.device)]
    return t.reshape(B, n // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(B, TILE, n)


def antidiag_schedule(tk: int, tn: int, dev: Any) -> list[tuple[Any, Any]]:
    """Anti-diagonals `a + c = s` from far corner `(tk + tn - 2)` down to `0`."""
    torch = require_torch()

    out = []
    for s in range(tk + tn - 2, -1, -1):
        a = torch.arange(max(0, s - (tn - 1)), min(tk - 1, s) + 1, device=dev)
        out.append((a, s - a))
    return out


def ldlq16(Wr: Any, Lp: Any | None, quant: Any, D: Any | None = None) -> dict[str, Any]:
    """One-sided reverse 16-row LDLQ along `k` (`Wr [B, k, n]`, `Lp [B, k, k] = L - I` or None)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Wr, Lp, D)
    _check_finite_torch(Wr, "Wr")
    if Lp is not None:
        _check_finite_torch(Lp, "Lp")
    with torch.no_grad():
        B, k, n = Wr.shape
        if k <= 0 or n <= 0 or k % TILE != 0 or n % TILE != 0:
            raise ValueError(f"ldlq16 requires k, n positive multiples of {TILE}, got ({k}, {n})")
        Q = torch.zeros_like(Wr)
        states = torch.empty((B, k // TILE, n // TILE, TW), dtype=torch.int32, device=Wr.device)
        eproj = 0.0
        for j in range(k, 0, -TILE):
            i = j - TILE
            x = Wr[:, i:j]
            if Lp is not None and j < k:
                x = x + Lp[:, j:, i:j].transpose(1, 2).to(Wr.dtype) @ (Wr[:, j:] - Q[:, j:])
            q, st = quant(tiles_rows(x))
            Q[:, i:j] = untile_rows(q.to(Wr.dtype), B, n)
            states[:, i // TILE] = st.reshape(B, n // TILE, TW).to(torch.int32)
            if D is not None:
                eta = (x - Q[:, i:j]).double()
                eproj += float(torch.einsum("bri,brs,bsi->", eta, D[:, i // TILE].double(), eta))
        return {"Q": Q, "states": states, "eproj": eproj}


def ldlq2_16(
    Wr: Any,
    Lk: Any,
    Ln: Any,
    quant: Any,
    Dk: Any | None = None,
    Dn: Any | None = None,
    order: str = "antidiag",
) -> dict[str, Any]:
    """Two-sided 16x16 YAQA LDLQ (`Wr [B, k, n]`, unit block-lower `Lk [B, k, k]`, `Ln [B, n, n]`)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Wr, Lk, Ln, Dk, Dn)
    _check_finite_torch(Wr, "Wr")
    _check_finite_torch(Lk, "Lk")
    _check_finite_torch(Ln, "Ln")
    if order not in ("antidiag", "rowmajor"):
        raise ValueError(f"unknown ldlq2_16 order {order!r}; expected 'antidiag' or 'rowmajor'")
    with torch.no_grad():
        B, k, n = Wr.shape
        if k <= 0 or n <= 0 or k % TILE != 0 or n % TILE != 0:
            raise ValueError(f"ldlq2_16 requires k, n positive multiples of {TILE}, got ({k}, {n})")
        tk, tn = k // TILE, n // TILE
        dev, dt = Wr.device, Wr.dtype
        Lk1, Ln1 = Lk.to(dt), Ln.to(dt)
        F = torch.zeros_like(Wr)
        Q = torch.zeros_like(Wr)
        states = torch.empty((B, tk, tn, TW), dtype=torch.int32, device=dev)
        W4, F4, Q4 = (x.view(B, tk, TILE, tn, TILE).permute(0, 1, 3, 2, 4) for x in (Wr, F, Q))
        ar16 = torch.arange(TILE, device=dev)
        perm, perm_i = torch.from_numpy(PERM).to(dev), torch.from_numpy(PERM_I).to(dev)
        if order == "antidiag":
            sched = antidiag_schedule(tk, tn, dev)
        else:
            sched = [
                (torch.tensor([a], device=dev), torch.tensor([c], device=dev))
                for a in range(tk - 1, -1, -1)
                for c in range(tn - 1, -1, -1)
            ]
        eproj = 0.0
        for a, c in sched:
            T = int(a.numel())
            X = W4[:, a, c] + F4[:, a, c]
            q, st = quant(X.reshape(-1, TW)[:, perm])
            q = q.to(dt)[:, perm_i].reshape(B, T, TILE, TILE)
            Q4[:, a, c] = q
            states[:, a, c] = st.reshape(B, T, TW).to(torch.int32)
            if Dk is not None:
                assert Dn is not None
                eta = (X - q).double()
                eproj += float(
                    torch.einsum(
                        "btij,btik,btkl,btjl->", eta, Dk[:, a].double(), eta, Dn[:, c].double()
                    )
                )
            dE = W4[:, a, c] - q
            rows = (a.unsqueeze(1) * TILE + ar16).flatten()
            cols = c.unsqueeze(1) * TILE + ar16
            k_hi, n_hi = int(a.max()) * TILE + TILE, int(c.max()) * TILE + TILE
            right = dE @ Ln1[:, cols, :n_hi]
            F[:, :k_hi, :n_hi] += Lk1[:, rows, :k_hi].transpose(1, 2) @ right.reshape(
                B, TILE * T, n_hi
            )
        return {"Q": Q, "states": states, "eproj": eproj}


def quantize_ldlq(
    wt_reg: Any,
    lk: Any,
    quant: Any,
    *,
    ln: Any | None = None,
    dk: Any | None = None,
    dn: Any | None = None,
    order: str = "antidiag",
) -> dict[str, Any]:
    return (
        ldlq2_16(wt_reg, lk, ln, quant, Dk=dk, Dn=dn, order=order)
        if ln is not None
        else ldlq16(wt_reg, lk, quant, D=dk)
    )


# =============================================================================
# 6. Post-Viterbi Scale Polish (Reference FP64 + Batched Fast FP32/FP64)
# =============================================================================
def polish_svh_rowwise_torch(
    W_nk: Any,
    Q_orig_nk: Any,
    suh_0: Any,
    svh_0: Any,
    H_n: Any,
    lam_v: float = 0.01,
    clamp_mult: tuple[float, float] = (0.5, 2.0),
) -> tuple[Any, dict[str, Any]]:
    """Closed-form per-row `svh` Hessian polish with exact post-FP16 monotone guard."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(W_nk, Q_orig_nk, suh_0, svh_0, H_n)
    W64 = W_nk.double()
    Q0 = (svh_0.double()[:, None] * Q_orig_nk.double()) * suh_0.double()[None, :]
    QH = Q0 @ H_n
    denom = (QH * Q0).sum(dim=1)
    numer = (QH * W64).sum(dim=1)
    valid = denom > 1e-30
    lv = float(lam_v)
    m_v = torch.where(
        valid,
        (numer + lv * denom) / ((1.0 + lv) * denom.clamp(min=1e-30)),
        torch.ones_like(svh_0, dtype=torch.float64),
    ).clamp(min=float(clamp_mult[0]), max=float(clamp_mult[1]))
    svh_cand = _to_fp16_safe_torch(svh_0.double() * m_v)

    E0 = Q0 - W64
    err0 = ((E0 @ H_n) * E0).sum(dim=1)
    Q1 = (svh_cand[:, None] * Q_orig_nk.double()) * suh_0.double()[None, :]
    E1 = Q1 - W64
    err1 = ((E1 @ H_n) * E1).sum(dim=1)
    accept = torch.isfinite(err1) & (err1 < err0 - 1e-18)
    svh_out = torch.where(accept, svh_cand, svh_0.double())
    err_fin = torch.where(accept, err1, err0)
    sum0 = float(err0.sum().item())
    sum1 = float(err_fin.sum().item())
    return svh_out, {
        "rows_accepted": int(accept.sum().item()),
        "total_rows": int(svh_0.numel()),
        "h_risk_ratio": round(sum1 / max(sum0, 1e-30), 6) if sum0 > 1e-30 else 1.0,
    }


def polish_stq_scales_post_viterbi_torch(
    W_nk: Any,
    Q_raw_kn: Any,
    suh_0: Any,
    svh_0: Any,
    H_orig: Any,
    had_rows_fn: Callable[..., Any] | None = None,
    had_cols_fn: Callable[..., Any] | None = None,
    *,
    out_fisher: Any | None = None,
    lam_v: float = 0.01,
    lam_u: float = 0.1,
    n_iter: int = 2,
    clamp_mult: tuple[float, float] = (0.5, 2.0),
    use_exact_fwht: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Exact FP64 alternating `(svh, suh)` Hessian scale polish with strict post-FP16 monotone guard."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(W_nk, Q_raw_kn, suh_0, svh_0, H_orig, out_fisher)
    _check_finite_torch(W_nk, "W_nk")
    _check_finite_torch(Q_raw_kn, "Q_raw_kn")
    _check_finite_torch(suh_0, "suh_0")
    _check_finite_torch(svh_0, "svh_0")

    hr_fn = (
        had_rows_fn
        if had_rows_fn is not None
        else (hessian.had_rows_exact if use_exact_fwht else hessian.had_rows)
    )
    hc_fn = (
        had_cols_fn
        if had_cols_fn is not None
        else (hessian.had_cols_exact if use_exact_fwht else hessian.had_cols)
    )

    W64 = W_nk.double()
    dev = W64.device
    k_in = int(W64.shape[1])
    su0 = suh_0.double()
    sv0 = svh_0.double()

    H64 = 0.5 * (
        H_orig.to(device=dev, dtype=torch.float64) + H_orig.to(device=dev, dtype=torch.float64).T
    )
    md_h = float(torch.diagonal(H64).mean().item())
    if not math.isfinite(md_h) or md_h <= 1e-30:
        return su0, sv0, {"accepted": "none", "h_risk_ratio": 1.0}
    H_n = H64 / md_h

    Q_orig = hc_fn(hr_fn(Q_raw_kn.double())).T.contiguous()

    f_w = None
    if out_fisher is not None:
        ft = torch.as_tensor(out_fisher, dtype=torch.float64, device=dev).clamp(min=0.0)
        fm = float(ft.mean().item())
        if math.isfinite(fm) and fm > 1e-30:
            f_w = ft / fm

    def _obj(su_v: Any, sv_v: Any) -> float:
        E = (sv_v[:, None] * Q_orig) * su_v[None, :] - W64
        row_e = ((E @ H_n) * E).sum(dim=1)
        if f_w is not None:
            return float((f_w * row_e).sum().item())
        return float(row_e.sum().item())

    j_base = _obj(su0, sv0)
    if not math.isfinite(j_base) or j_base <= 1e-30:
        return su0, sv0, {"accepted": "none", "h_risk_ratio": 1.0}

    sv_only_16, _ = polish_svh_rowwise_torch(
        W64, Q_orig, su0, sv0, H_n, lam_v=lam_v, clamp_mult=clamp_mult
    )
    j_sv_only = _obj(su0, sv_only_16)

    WH = W64 @ H_n
    eye_k = torch.eye(k_in, dtype=torch.float64, device=dev)
    su_cur = su0.clone()
    sv_cur = sv0.clone()
    lv = float(lam_v)
    lu = float(lam_u)
    lo_m, hi_m = float(clamp_mult[0]), float(clamp_mult[1])
    alt_ok = True

    for _ in range(max(1, int(n_iter))):
        Q_v0 = (sv0[:, None] * Q_orig) * su_cur[None, :]
        QH = Q_v0 @ H_n
        den = (QH * Q_v0).sum(dim=1)
        num = (QH * W64).sum(dim=1)
        mv = torch.where(
            den > 1e-30,
            (num + lv * den) / ((1.0 + lv) * den.clamp(min=1e-30)),
            torch.ones_like(sv0),
        ).clamp(min=lo_m, max=hi_m)
        sv_cur = sv0 * mv

        Q_u0 = (sv_cur[:, None] * Q_orig) * su0[None, :]
        Qf = (Q_u0 * f_w[:, None]) if f_w is not None else Q_u0
        G = (Qf.T @ Q_u0) * H_n
        G = 0.5 * (G + G.T)
        b_vec = (Qf * WH).sum(dim=0)
        mean_d = max(float(torch.diagonal(G).mean().item()), 1e-30)
        r_val = max(lu, 1e-12) * mean_d
        A_sys = G + r_val * eye_k
        rhs = b_vec + r_val
        try:
            mu = torch.linalg.solve(A_sys, rhs)
        except RuntimeError:
            alt_ok = False
            break
        if not bool(torch.isfinite(mu).all().item()):
            alt_ok = False
            break
        su_cur = su0 * mu.clamp(min=lo_m, max=hi_m)

    best_su, best_sv, best_j, best_tag = su0, sv0, j_base, "none"
    if math.isfinite(j_sv_only) and j_sv_only < best_j - 1e-15:
        best_su, best_sv, best_j, best_tag = su0, sv_only_16, j_sv_only, "svh_only"

    if alt_ok:
        su_alt_16 = _to_fp16_safe_torch(su_cur)
        sv_alt_16, _ = polish_svh_rowwise_torch(
            W64, Q_orig, su_alt_16, sv0, H_n, lam_v=lam_v, clamp_mult=clamp_mult
        )
        j_alt = _obj(su_alt_16, sv_alt_16)
        if math.isfinite(j_alt) and j_alt < best_j - 1e-15:
            best_su, best_sv, best_j, best_tag = su_alt_16, sv_alt_16, j_alt, "alt_su_svh"

    return (
        best_su,
        best_sv,
        {
            "accepted": best_tag,
            "h_risk_ratio": round(best_j / max(j_base, 1e-30), 6),
        },
    )


def polish_stq_scales_batched_fast(
    W_enk: Any,
    Q_raw_ekn: Any,
    suh_0: Any,
    svh_0: Any,
    H_orig: Any,
    had_rows_fn: Callable[..., Any] | None = None,
    had_cols_fn: Callable[..., Any] | None = None,
    *,
    out_fisher: Any | None = None,
    lam_v: float = 0.01,
    lam_u: float = 0.1,
    n_iter: int = 2,
    clamp_mult: tuple[float, float] = (0.5, 2.0),
    tie_rel: float = POLISH_TIE_REL,
    kappa_mult: float = POLISH_KAPPA_MULT,
    refine_steps: int | None = None,
) -> tuple[Any, Any, list[dict[str, Any]], dict[str, int]]:
    """Batched FP32/FP64-guarded post-Viterbi scale polish."""
    torch = require_torch()

    del tie_rel
    hessian._check_cuda_tf32_off(W_enk, Q_raw_ekn, suh_0, svh_0, H_orig, out_fisher)
    _check_finite_torch(W_enk, "W_enk")
    _check_finite_torch(Q_raw_ekn, "Q_raw_ekn")
    _check_finite_torch(suh_0, "suh_0")
    _check_finite_torch(svh_0, "svh_0")

    hr_fn = hessian.had_rows_exact if had_rows_fn is None else had_rows_fn
    hc_fn = hessian.had_cols_exact if had_cols_fn is None else had_cols_fn
    n_ref = polish_refine_steps() if refine_steps is None else int(refine_steps)

    f64, f32 = torch.float64, torch.float32
    W64 = W_enk.double()
    E, n, k = (int(s) for s in W64.shape)
    dev = W64.device
    su0 = suh_0.double()
    sv0 = svh_0.double()
    lv, lu = float(lam_v), float(lam_u)
    lo_m, hi_m = float(clamp_mult[0]), float(clamp_mult[1])
    stats = {"row_ties": 0, "cand_ties": 0, "solve_fallback": 0, "mid_ties": 0, "ref_escalate": 0}
    kappa = float(kappa_mult) * math.sqrt(k) * 2.0**-24 + 4.0 * 2.0**-24

    H_in = H_orig.to(device=dev)
    md_h = torch.diagonal(H_in, dim1=-2, dim2=-1).double().mean(-1)
    ok_h = torch.isfinite(md_h) & (md_h > 1e-30)
    md_safe = torch.where(ok_h, md_h, torch.ones_like(md_h))
    fin_h = torch.isfinite(H_in).flatten(1).all(-1)
    escalate: set[int] = set(torch.nonzero(ok_h & ~fin_h).flatten().tolist())
    H32 = torch.empty(H_in.shape, dtype=f32, device=dev)
    for e in range(E):
        if ok_h[e] and e not in escalate:
            He = H_in[e].double()
            H32[e] = ((0.5 * (He + He.T)) / float(md_safe[e].item())).float()
            del He
        else:
            H32[e].zero_()
    Habs = H32.abs()
    H_exact: dict[int, Any] = {}

    def _Hn(e: int) -> Any:
        if e not in H_exact:
            He = H_in[e].double()
            H_exact[e] = 0.5 * (He + He.T) / float(md_h[e].item())
        return H_exact[e]

    Q_orig = hc_fn(hr_fn(Q_raw_ekn.double())).transpose(1, 2).contiguous()

    f_w = torch.ones((E, n), dtype=f64, device=dev)
    if out_fisher is not None:
        ft = out_fisher.to(device=dev, dtype=f64).clamp(min=0.0)
        fm = ft.mean(-1)
        ok_f = torch.isfinite(fm) & (fm > 1e-30)
        f_w = torch.where(
            ok_f[:, None], ft / torch.where(ok_f, fm, torch.ones_like(fm))[:, None], f_w
        )

    def _rsum(A32: Any, B32: Any) -> Any:
        return (A32 * B32).sum(-1, dtype=f64)

    def _point(X: Any) -> dict[str, Any]:
        E0 = sv0[:, :, None] * X - W64
        X32, E32 = X.float(), E0.float()
        EH = torch.bmm(E32, H32)
        XH = torch.bmm(X32, H32)
        r0 = _rsum(EH, E32)
        p = _rsum(EH, X32)
        a = _rsum(XH, X32)
        Ea, Xa = E32.abs(), X32.abs()
        EHa = torch.bmm(Ea, Habs)
        abs_r0 = _rsum(EHa, Ea)
        abs_p = _rsum(EHa, Xa)
        del EHa
        abs_a = _rsum(torch.bmm(Xa, Habs), Xa)
        return {
            "X": X,
            "EH": EH,
            "XH": XH,
            "E32": E32,
            "X32": X32,
            "r0": r0,
            "p": p,
            "a": a,
            "dr0": kappa * abs_r0,
            "dp": kappa * abs_p,
            "da": kappa * abs_a,
        }

    def _mult(p: Any, a: Any) -> Any:
        den = sv0 * sv0 * a
        m = 1.0 - p / ((1.0 + lv) * (sv0 * a))
        return torch.where(den > 1e-30, m, torch.ones_like(sv0)).clamp(min=lo_m, max=hi_m)

    def _rows_exact(e: int, r: Any, sv_r: Any, su_e: Any) -> Any:
        Er = (sv_r[:, None] * Q_orig[e, r]) * su_e[None, :] - W64[e, r]
        return ((Er @ _Hn(e)) * Er).sum(-1)

    def _cand_exact(e: int, r: Any, su_e: Any) -> Any:
        Q0 = (sv0[e, r][:, None] * Q_orig[e, r]) * su_e[None, :]
        QH = Q0 @ _Hn(e)
        den = (QH * Q0).sum(1)
        num = (QH * W64[e, r]).sum(1)
        m = torch.where(
            den > 1e-30,
            (num + lv * den) / ((1.0 + lv) * den.clamp(min=1e-30)),
            torch.ones_like(den),
        )
        return _to_fp16_safe_torch(sv0[e, r] * m.clamp(min=lo_m, max=hi_m))

    def _svh_rowwise(P: dict[str, Any], su_e_all: Any) -> tuple[Any, Any, Any]:
        p_, a_, dp_, da_ = P["p"], P["a"], P["dp"], P["da"]
        sv_c = _to_fp16_safe_torch(sv0 * _mult(p_, a_))
        den = sv0 * sv0 * a_
        dden = 2.0 * sv0 * sv0 * da_
        m_raw = 1.0 - p_ / ((1.0 + lv) * (sv0 * a_))
        dm = (
            2.0
            * (dp_ + p_.abs() * da_ / a_.abs().clamp(min=1e-300))
            / ((1.0 + lv) * (sv0.abs() * a_.abs())).clamp(min=1e-300)
        )
        sure_valid = den - dden > 1e-30
        sv_lo = _to_fp16_safe_torch(sv0 * (m_raw - dm).clamp(min=lo_m, max=hi_m))
        sv_hi = _to_fp16_safe_torch(sv0 * (m_raw + dm).clamp(min=lo_m, max=hi_m))
        mid = (sure_valid & ~(sv_lo == sv_hi)) | ((den - 1e-30).abs() <= dden)
        mid &= torch.isfinite(p_) & torch.isfinite(a_)
        if bool(mid.any()):
            for e in torch.nonzero(mid.any(-1)).flatten().tolist():
                r = torch.nonzero(mid[e]).flatten()
                stats["mid_ties"] += int(r.numel())
                c_ex = _cand_exact(e, r, su_e_all[e])
                mid[e, r] = c_ex != sv_c[e, r]
                sv_c[e, r] = c_ex
        dlt = sv_c - sv0
        diff = dlt * (2.0 * p_ + dlt * a_)
        ddiff = dlt.abs() * (2.0 * dp_ + dlt.abs() * da_)
        fin = torch.isfinite(diff) & torch.isfinite(P["r0"])
        accept = fin & (diff + ddiff < -1e-18) & ~mid
        tie = (dlt != 0) & ~accept & ((diff - ddiff < -1e-18) | ~fin | mid)
        err_fin = P["r0"] + torch.where(accept, diff, torch.zeros_like(diff))
        derr = P["dr0"] + torch.where(accept, ddiff, torch.zeros_like(ddiff))
        if bool(tie.any()):
            for e in torch.nonzero(tie.any(-1)).flatten().tolist():
                r = torch.nonzero(tie[e]).flatten()
                stats["row_ties"] += int(r.numel())
                e0 = _rows_exact(e, r, sv0[e, r], su_e_all[e])
                e1 = _rows_exact(e, r, sv_c[e, r], su_e_all[e])
                acc_r = torch.isfinite(e1) & (e1 < e0 - 1e-18)
                accept[e, r] = acc_r
                err_fin[e, r] = torch.where(acc_r, e1, e0)
                derr[e, r] = 0.0
        sv_out = torch.where(accept, sv_c, sv0)
        return sv_out, err_fin, derr

    P0 = _point(Q_orig * su0[:, None, :])
    j_base = (f_w * P0["r0"]).sum(-1)
    dj_base = (f_w * P0["dr0"]).sum(-1)
    sv_only, err_sv, derr_sv = _svh_rowwise(P0, su0)
    d_sv = (f_w * (err_sv - P0["r0"])).sum(-1)
    dd_sv = (f_w * (derr_sv - P0["dr0"]).abs()).sum(-1)

    WH32 = sv0.float()[:, :, None] * P0["XH"] - P0["EH"]
    X0_32 = P0["X32"]
    eye32 = hessian._eye_like(k, f32, dev)
    su_cur = su0.clone()
    alt_ok = torch.ones(E, dtype=torch.bool, device=dev)
    p_it, a_it = P0["p"], P0["a"]
    n_it = max(1, int(n_iter))
    for it in range(n_it):
        sv_cur = sv0 * _mult(p_it, a_it)
        Y = X0_32 * (torch.sqrt(f_w) * sv_cur).float()[:, :, None]
        G = torch.bmm(Y.transpose(1, 2), Y)
        G.mul_(H32)
        del Y
        b_vec = (X0_32 * (f_w * sv_cur).float()[:, :, None] * WH32).sum(1, dtype=f64)
        mean_d = torch.diagonal(G, dim1=-2, dim2=-1).double().mean(-1).clamp(min=1e-30)
        r_val = max(lu, 1e-12) * mean_d
        G.add_(r_val.float()[:, None, None] * eye32)
        rhs = b_vec + r_val[:, None]
        C32, info = hessian.chol_ex(G)
        mu = torch.cholesky_solve(rhs.float().unsqueeze(-1), C32).squeeze(-1).double()
        A64 = G.double()
        for _ in range(n_ref):
            res = rhs - torch.bmm(A64, mu.unsqueeze(-1)).squeeze(-1)
            mu = mu + torch.cholesky_solve(res.float().unsqueeze(-1), C32).squeeze(-1).double()
        bad_chol = info != 0
        if bool(bad_chol.any()):
            for e in torch.nonzero(bad_chol).flatten().tolist():
                stats["solve_fallback"] += 1
                escalate.add(int(e))
                mu[e] = 1.0
        del A64, G, C32, rhs
        alt_ok &= torch.isfinite(mu).all(-1)
        mu = torch.where(alt_ok[:, None], mu, torch.ones_like(mu))
        su_cur = torch.where(alt_ok[:, None], su0 * mu.clamp(min=lo_m, max=hi_m), su_cur)
        if it < n_it - 1:
            Xc = (Q_orig * su_cur[:, None, :]).float()
            XHc = torch.bmm(Xc, H32)
            a_it = _rsum(XHc, Xc)
            bw = (XHc * W64.float()).sum(-1, dtype=f64)
            p_it = sv0 * a_it - bw
            del Xc, XHc

    su_alt = _to_fp16_safe_torch(su_cur)
    Pa = _point(Q_orig * su_alt[:, None, :])
    sv_alt, err_alt, derr_alt = _svh_rowwise(Pa, su_alt)
    j_alt = (f_w * err_alt).sum(-1)
    dj_alt = (f_w * derr_alt).sum(-1)
    del P0, Pa, WH32, X0_32

    jb, dsv, ja = j_base.tolist(), d_sv.tolist(), j_alt.tolist()
    djb, ddsv, dja = dj_base.tolist(), dd_sv.tolist(), dj_alt.tolist()
    aok = alt_ok.tolist()
    okh = ok_h.tolist()

    def _obj_exact(e: int, su_v: Any, sv_v: Any) -> float:
        Em = (sv_v[:, None] * Q_orig[e]) * su_v[None, :] - W64[e]
        return float((f_w[e] * ((Em @ _Hn(e)) * Em).sum(-1)).sum().item())

    su_out = su0.clone()
    sv_out = sv0.clone()
    infos: list[dict[str, Any]] = []
    for e in range(E):
        if not okh[e]:
            infos.append({"accepted": "none", "h_risk_ratio": 1.0})
            continue
        b0, s1, a2 = jb[e], jb[e] + dsv[e], ja[e]
        vals = [b0, s1] + ([a2] if aok[e] else [])
        decided = all(math.isfinite(x) for x in vals) and b0 > 1e-30 + djb[e]
        if decided:
            sel1 = dsv[e] < -1e-15
            decided = abs(dsv[e] + 1e-15) > ddsv[e]
            if decided and aok[e]:
                best = s1 if sel1 else b0
                dbest = (djb[e] + ddsv[e]) if sel1 else djb[e]
                decided = abs(a2 - (best - 1e-15)) > (dja[e] + dbest)
        if not decided:
            stats["cand_ties"] += 1
            b0 = _obj_exact(e, su0[e], sv0[e])
            s1 = _obj_exact(e, su0[e], sv_only[e])
            if aok[e]:
                a2 = _obj_exact(e, su_alt[e], sv_alt[e])
        if not math.isfinite(b0) or b0 <= 1e-30:
            infos.append({"accepted": "none", "h_risk_ratio": 1.0})
            continue
        best_tag, best_j = "none", b0
        if math.isfinite(s1) and s1 < best_j - 1e-15:
            best_tag, best_j = "svh_only", s1
        if aok[e] and math.isfinite(a2) and a2 < best_j - 1e-15:
            best_tag, best_j = "alt_su_svh", a2
        if best_tag == "svh_only":
            sv_out[e] = sv_only[e]
        elif best_tag == "alt_su_svh":
            su_out[e] = su_alt[e]
            sv_out[e] = sv_alt[e]
        infos.append({"accepted": best_tag, "h_risk_ratio": round(best_j / max(b0, 1e-30), 6)})

    for e in sorted(escalate):
        stats["ref_escalate"] += 1
        su_r, sv_r, inf_r = polish_stq_scales_post_viterbi_torch(
            W_enk[e],
            Q_raw_ekn[e],
            suh_0[e],
            svh_0[e],
            H_orig[e],
            hr_fn,
            hc_fn,
            out_fisher=(out_fisher[e] if out_fisher is not None else None),
            lam_v=lam_v,
            lam_u=lam_u,
            n_iter=n_iter,
            clamp_mult=clamp_mult,
        )
        su_out[e], sv_out[e], infos[e] = su_r.to(su_out.dtype), sv_r.to(sv_out.dtype), inf_r
    return su_out, sv_out, infos, stats


def polish_scales(
    w_orig: Any,
    q_raw: Any,
    suh: Any,
    svh: Any,
    h_in: Any,
    *,
    out_fisher: Any | None = None,
    lam_v: float = 0.01,
    lam_u: float = 0.1,
    n_iter: int = 2,
    clamp_mult: tuple[float, float] = (0.5, 2.0),
    impl: str = "ref",
) -> tuple[Any, Any, dict[str, Any]]:
    if impl not in ("ref", "fast"):
        raise ValueError(f"unknown impl {impl!r}; expected 'ref' or 'fast'")
    if impl == "fast":
        if int(w_orig.ndim) == 2:
            su_b, sv_b, infos, _ = polish_stq_scales_batched_fast(
                w_orig.unsqueeze(0),
                q_raw.unsqueeze(0),
                suh.unsqueeze(0),
                svh.unsqueeze(0),
                h_in.unsqueeze(0),
                out_fisher=(out_fisher.unsqueeze(0) if out_fisher is not None else None),
                lam_v=float(lam_v),
                lam_u=float(lam_u),
                n_iter=int(n_iter),
                clamp_mult=clamp_mult,
            )
            return su_b[0], sv_b[0], infos[0]
        su_b, sv_b, infos, stats = polish_stq_scales_batched_fast(
            w_orig,
            q_raw,
            suh,
            svh,
            h_in,
            out_fisher=out_fisher,
            lam_v=float(lam_v),
            lam_u=float(lam_u),
            n_iter=int(n_iter),
            clamp_mult=clamp_mult,
        )
        return su_b, sv_b, {"infos": infos, "stats": stats}
    return polish_stq_scales_post_viterbi_torch(
        w_orig,
        q_raw,
        suh,
        svh,
        h_in,
        hessian.had_rows,
        hessian.had_cols,
        out_fisher=out_fisher,
        lam_v=float(lam_v),
        lam_u=float(lam_u),
        n_iter=int(n_iter),
        clamp_mult=clamp_mult,
    )
