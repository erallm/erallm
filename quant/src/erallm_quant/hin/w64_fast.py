"""Fast batched `w64_pbunion` input Hessian solver and simplex-QP batch bridge."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from erallm_quant import hessian, kernels
from erallm_quant._deps import require_torch

from .w64_ref import (
    W64_DEFAULT_TAUS,
    W64_FALLBACK_COUNT,
    W64_LEV_MIN,
    W64_TAU_TIE_REL,
    compute_w64_pbunion_L_torch,
    woodbury_eig_clamped_solve,
)

_QP_CPP = kernels.QP_CPP_SRC


def _load_qp_ext() -> Any:
    if kernels.select_qp_backend(force_np=False) != "cpp_ext":
        return None
    return kernels.load_kernel("simplex_qp")


def _prep_qp(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Ms = 0.5 * (M + np.swapaxes(M, -1, -2))
    dg = np.diagonal(Ms, axis1=-2, axis2=-1)
    scale = np.maximum(dg.max(-1), 1e-30)
    Ms_n = Ms / scale[:, None, None]
    lip = np.maximum(np.linalg.eigvalsh(Ms_n)[:, -1], 1e-12)
    return np.ascontiguousarray(Ms_n), np.ascontiguousarray(lip)


def _project_simplex_batch_np(V: np.ndarray) -> np.ndarray:
    P, K = V.shape
    U = -np.sort(-V, axis=1)
    cs = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, K + 1, dtype=np.float64)[None, :]
    cond = U - cs / ind > 0.0
    rho = K - 1 - np.argmax(cond[:, ::-1], axis=1)
    theta = cs[np.arange(P), rho] / (rho + 1.0)
    Wp = np.maximum(V - theta[:, None], 0.0)
    s = Wp.sum(1)
    pos = s > 0.0
    out = np.full_like(Wp, 1.0 / K)
    out[pos] = Wp[pos] / s[pos, None]
    return out


def _simplex_qp_batch_np(
    Ms_n: np.ndarray, lip: np.ndarray, max_iter: int, tol: float
) -> np.ndarray:
    P, K = Ms_n.shape[0], Ms_n.shape[1]
    if K == 1:
        return np.ones((P, 1), dtype=np.float64)
    step = 1.0 / (2.0 * lip)
    best_k = np.argmin(np.diagonal(Ms_n, axis1=1, axis2=2), axis=1)
    x = np.zeros((P, K), dtype=np.float64)
    x[np.arange(P), best_k] = 1.0
    y = x.copy()
    t = np.ones(P, dtype=np.float64)
    active = np.ones(P, dtype=bool)
    for _ in range(int(max_iter)):
        if not active.any():
            break
        a = np.nonzero(active)[0]
        Ma = Ms_n[a]
        ya, xa, ta = y[a], x[a], t[a]
        grad = 2.0 * np.einsum("pij,pj->pi", Ma, ya)
        xn = _project_simplex_batch_np(ya - step[a, None] * grad)
        restart = np.einsum("pi,pi->p", ya - xn, xn - xa) > 0.0
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * ta * ta))
        y_mom = xn + ((ta - 1.0) / tn)[:, None] * (xn - xa)
        y[a] = np.where(restart[:, None], xn, y_mom)
        t[a] = np.where(restart, 1.0, tn)
        x[a] = xn
        gx = np.einsum("pij,pj->pi", Ma, xn)
        done = (np.einsum("pi,pi->p", xn, gx) - gx.min(1)) <= tol
        active[a[done]] = False
    return x


def solve_simplex_qp_batch(
    M_blk: np.ndarray, max_iter: int = 800, tol: float = 1e-12, force_np: bool = False
) -> np.ndarray:
    M_blk = np.asarray(M_blk, dtype=np.float64)
    if M_blk.shape[0] == 0:
        return np.zeros((0, M_blk.shape[1]), dtype=np.float64)
    if M_blk.shape[1] == 1:
        return np.ones((M_blk.shape[0], 1), dtype=np.float64)
    Ms_n, lip = _prep_qp(M_blk)
    ext = None if force_np else _load_qp_ext()
    if ext is not None:
        torch = require_torch()

        out = ext.simplex_qp_batch(
            torch.from_numpy(Ms_n), torch.from_numpy(lip), int(max_iter), float(tol)
        ).numpy()
        kernels.record_backend_usage("simplex_qp")
        return out
    return _simplex_qp_batch_np(Ms_n, lip, max_iter, tol)


def _woodbury_from_U_batched(
    U: Any,
    C_diag: Any,
    sqrt_w: Any,
    idx_k1: Any | None,
    groups_by_k: dict[int, Any],
    m: int,
    B: int,
    prior_only: Any,
) -> tuple[Any, Any, Any]:
    torch = require_torch()

    F_all, n = int(U.shape[0]), int(U.shape[1])
    dev = U.device
    bad_all = torch.zeros(F_all, dtype=torch.bool, device=dev)
    U_w_all = (U * sqrt_w[None, :, None]).reshape(F_all, n, m, B)
    R_w_all = torch.einsum("fnmb,fmcb->fnmc", U_w_all, C_diag)
    loo_idx = torch.nonzero(~prior_only).flatten()
    if int(loo_idx.numel()) == 0:
        return R_w_all, (R_w_all * R_w_all).sum(dim=(1, 2, 3)), bad_all
    U_w_blk = U_w_all[loo_idx]
    R_w_blk = R_w_all[loo_idx]
    F_n = int(loo_idx.numel())
    R_loo = R_w_blk.clone()
    bad_loo = torch.zeros(F_n, dtype=torch.bool, device=dev)
    if idx_k1 is not None and int(idx_k1.numel()) > 0:
        U1 = U_w_blk[:, idx_k1]
        U2 = (U1 * U1).sum(dim=3)
        h = torch.zeros_like(U2)
        if m > 1:
            h[:, :, 1:] = torch.cumsum(U2[:, :, :-1], dim=2)
        one_m_h = 1.0 - h
        bad_loo |= (one_m_h < W64_LEV_MIN).flatten(1).any(-1)
        denom = one_m_h.clamp(min=1e-12)
        R_loo[:, idx_k1] = R_w_blk[:, idx_k1] / denom[..., None]
        del U1, U2, h, denom, one_m_h
    for k, idx_mat in groups_by_k.items():
        G_k = int(idx_mat.shape[0])
        eye_k = torch.eye(k, dtype=torch.float64, device=dev)
        g_chunk = max(1, min(G_k, int(16_000_000 // max(F_n * m * k * k, 1))))
        for g0 in range(0, G_k, g_chunk):
            g1 = min(g0 + g_chunk, G_k)
            im = idx_mat[g0:g1]
            Ug = U_w_blk[:, im].permute(0, 1, 3, 2, 4)
            Rg = R_w_blk[:, im].permute(0, 1, 3, 2, 4)
            G_all = torch.matmul(Ug, Ug.transpose(-1, -2))
            H_all = torch.zeros_like(G_all)
            if m > 1:
                H_all[:, :, 1:] = torch.cumsum(G_all[:, :, :-1], dim=2)
            M_all = eye_k - H_all
            M_all = 0.5 * (M_all + M_all.transpose(-1, -2))
            L_all, info = torch.linalg.cholesky_ex(M_all)
            if bool((info != 0).any()):
                L2, info2 = torch.linalg.cholesky_ex(M_all + 1e-12 * eye_k)
                fail = info != 0
                L_all = torch.where(fail[..., None, None], L2, L_all)
                still = fail & (info2 != 0)
                if bool(still.any()):
                    bad_loo |= still.flatten(1).any(-1)
                    L_all = torch.where(still[..., None, None], eye_k, L_all)
            piv = torch.diagonal(L_all, dim1=-2, dim2=-1)
            bad_loo |= ((piv * piv) < W64_LEV_MIN).flatten(1).any(-1)
            R_loo[:, im] = torch.cholesky_solve(Rg, L_all).permute(0, 1, 3, 2, 4)
            del Ug, Rg, G_all, H_all, M_all, L_all
    R_out = R_w_all.clone()
    R_out[loo_idx] = R_loo
    bad_all[loo_idx] = bad_loo
    sq = (R_out * R_out).sum(dim=(1, 2, 3))
    return R_out, sq, bad_all


def _woodbury_from_U(
    U: Any,
    C_diag: Any,
    sqrt_w: Any,
    idx_k1: Any | None,
    groups_by_k: dict[int, Any],
    m: int,
    B: int,
    prior_only: bool,
) -> tuple[Any, float]:
    torch = require_torch()

    n = int(U.shape[0])
    dev = U.device
    U_w_blk = (U * sqrt_w[:, None]).reshape(n, m, B)
    R_w_blk = torch.einsum("nmb,mcb->nmc", U_w_blk, C_diag)
    if prior_only:
        return R_w_blk, float((R_w_blk * R_w_blk).sum().item())
    R_loo = torch.empty_like(R_w_blk)
    if idx_k1 is not None and int(idx_k1.numel()) > 0:
        U1 = U_w_blk[idx_k1]
        U2 = (U1 * U1).sum(dim=2)
        h = torch.zeros_like(U2)
        if m > 1:
            h[:, 1:] = torch.cumsum(U2[:, :-1], dim=1)
        denom = (1.0 - h).clamp(min=1e-12)
        R_loo[idx_k1] = R_w_blk[idx_k1] / denom[:, :, None]
    for k, idx_mat in groups_by_k.items():
        G_k = int(idx_mat.shape[0])
        eye_k = torch.eye(k, dtype=torch.float64, device=dev)
        g_chunk = max(1, min(G_k, int(8_000_000 // max(m * k * k, 1))))
        for g0 in range(0, G_k, g_chunk):
            g1 = min(g0 + g_chunk, G_k)
            im = idx_mat[g0:g1]
            Ug = U_w_blk[im].permute(0, 2, 1, 3)
            Rg = R_w_blk[im].permute(0, 2, 1, 3)
            G_all = torch.matmul(Ug, Ug.transpose(-1, -2))
            H_all = torch.zeros_like(G_all)
            if m > 1:
                H_all[:, 1:] = torch.cumsum(G_all[:, :-1], dim=1)
            M_all = eye_k - H_all
            M_all = 0.5 * (M_all + M_all.transpose(-1, -2))
            L_all, info = torch.linalg.cholesky_ex(M_all)
            fail = info != 0
            if bool(fail.any()):
                L2, info2 = torch.linalg.cholesky_ex(M_all + 1e-12 * eye_k)
                L_all = torch.where(fail[..., None, None], L2, L_all)
                fail = fail & (info2 != 0)
                if bool(fail.any()):
                    L_all = torch.where(fail[..., None, None], eye_k, L_all)
            Y = torch.cholesky_solve(Rg, L_all)
            if bool(fail.any()):
                Y[fail] = woodbury_eig_clamped_solve(M_all[fail], Rg[fail])
            R_loo[im] = Y.permute(0, 2, 1, 3)
            del Ug, Rg, G_all, H_all, M_all, L_all
    return R_loo, float((R_loo * R_loo).sum().item())


def compute_w64_pbunion_L_fast(
    X_rot: Any,
    w_tok: Any,
    Hp_rot: Any,
    window_ids: np.ndarray,
    taus: tuple[float, ...] = W64_DEFAULT_TAUS,
    B: int = 16,
    damp: float = 0.01,
    normalize: bool = True,
    H_emp_full_rot: Any | None = None,
    n_full: int = 0,
    wsum_full_raw: float = 0.0,
) -> tuple[Any, Any, float, float]:
    """Fast `compute_w64_pbunion_L_torch`: batched FP32 factors/solves with FP64 Woodbury LOO & fallback."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(X_rot, Hp_rot, H_emp_full_rot)

    X64 = X_rot.double()
    dev = X64.device
    w64 = torch.as_tensor(w_tok, dtype=torch.float64, device=dev).reshape(-1)
    Hp64 = 0.5 * (Hp_rot.double() + Hp_rot.double().T)
    n, d = int(X64.shape[0]), int(X64.shape[1])
    m = d // B
    eye = hessian._eye_like(d, torch.float64, dev)

    if normalize:
        md_p = max(float(torch.diagonal(Hp64).mean().item()), 1e-30)
        Hp_n = Hp64 / md_p
    else:
        Hp_n = Hp64

    wsum_raw = float(w64.sum().item()) if n > 0 else 0.0
    if n == 0 or wsum_raw <= 0.0:
        return compute_w64_pbunion_L_torch(
            X_rot,
            w_tok,
            Hp_rot,
            window_ids,
            taus=taus,
            B=B,
            damp=damp,
            normalize=normalize,
            H_emp_full_rot=H_emp_full_rot,
            n_full=n_full,
            wsum_full_raw=wsum_full_raw,
        )

    use_full_gram = (
        H_emp_full_rot is not None
        and int(n_full) > n
        and float(wsum_full_raw) >= wsum_raw * (1.0 - 1e-9)
        and float(wsum_full_raw) > 0.0
    )
    if use_full_gram:
        assert H_emp_full_rot is not None
        Hf64 = 0.5 * (H_emp_full_rot.double() + H_emp_full_rot.double().T)
        if normalize:
            w_scale = float(n_full) / float(wsum_full_raw)
            w_s = w64 * w_scale
            wsum = float(n_full)
            H_emp_scaled = Hf64 * w_scale
            diag_emp = torch.diagonal(H_emp_scaled) / wsum
            md_e = max(float(diag_emp.mean().item()), 1e-30)
            X_s = X64 / math.sqrt(md_e)
            H_emp = H_emp_scaled / md_e
        else:
            w_s, wsum, X_s, H_emp = w64, float(wsum_full_raw), X64, Hf64
        wsum_loo = max(float(w_s.sum().item()), 1e-30)
    else:
        if normalize:
            w_s = w64 * (float(n) / wsum_raw)
            wsum = float(n)
            diag_emp = (w_s[:, None] * (X64 * X64)).sum(dim=0) / wsum
            md_e = max(float(diag_emp.mean().item()), 1e-30)
            X_s = X64 / math.sqrt(md_e)
        else:
            w_s, wsum, X_s = w64, wsum_raw, X64
        H_emp = torch.zeros((d, d), dtype=torch.float64, device=dev)
        hessian.weighted_gram_rows_(H_emp, X_s, w_s)
        wsum_loo = wsum

    wids = np.asarray(window_ids, dtype=np.int64)
    if wids.shape != (n,):
        raise ValueError(f"window_ids shape {wids.shape} != ({n},)")
    order = np.argsort(wids, kind="stable")
    w_sorted = wids[order]
    change = np.flatnonzero(np.diff(w_sorted)) + 1
    raw_groups = [g for g in np.split(order, change) if g.size > 0]
    k1_list: list[int] = []
    buckets_k: dict[int, list[np.ndarray]] = {}
    for g in raw_groups:
        if int(g.size) == 1:
            k1_list.append(int(g[0]))
        else:
            buckets_k.setdefault(int(g.size), []).append(g)
    idx_k1 = torch.tensor(k1_list, dtype=torch.long, device=dev) if k1_list else None
    groups_by_k = {
        gk: torch.from_numpy(np.ascontiguousarray(np.stack(lst, axis=0), dtype=np.int64)).to(dev)
        for gk, lst in buckets_k.items()
    }
    sqrt_w = torch.sqrt(w_s.clamp(min=0.0))

    diag_emp_v = torch.diagonal(H_emp) / wsum
    md_d = max(float(diag_emp_v.mean().item()), 1e-30)
    diag_prior_vec = (diag_emp_v / md_d).clamp(min=1e-6)
    diag_prior_vec = diag_prior_vec / float(diag_prior_vec.mean().item())
    H_diag_prior = torch.diag(diag_prior_vec)
    hp_off = Hp_n - torch.diag(torch.diagonal(Hp_n))
    hp_is_diag = float(hp_off.abs().max().item()) < 1e-12

    cfgs: list[tuple[int, float, str]] = []
    for fam_idx in (0, 1):
        for tau in taus:
            tf = float(tau)
            if math.isinf(tf):
                if fam_idx == 1 and hp_is_diag:
                    continue
                cfgs.append((fam_idx, tf, "ident" if fam_idx == 1 else "prior"))
            else:
                cfgs.append((fam_idx, tf, "full"))

    A_list = []
    fac_pos: dict[int, int] = {}
    for ci, (fam_idx, tf, kind) in enumerate(cfgs):
        if kind == "ident":
            continue
        P_mat = Hp_n if fam_idx == 0 else H_diag_prior
        if kind == "prior":
            A = 0.5 * (P_mat + P_mat.T) + damp * eye
        else:
            scale = wsum + tf
            A = H_emp + tf * P_mat + (damp * scale) * eye
            A = 0.5 * (A + A.T)
        fac_pos[ci] = len(A_list)
        A_list.append(A)
    A_all = torch.stack(A_list, 0)
    del A_list
    C32, info = hessian.chol_ex(A_all.float())
    init_bad = info != 0
    if bool(init_bad.any()):
        for i in torch.nonzero(init_bad).flatten().tolist():
            C32[i] = hessian.chol_spd_torch(A_all[i]).float()

    X32T = X_s.float().T.contiguous()
    U_all = torch.linalg.solve_triangular(
        C32, X32T.unsqueeze(0).expand(C32.shape[0], d, n), upper=False
    )

    F_n = int(C32.shape[0])
    U_b = U_all.transpose(1, 2).double()
    del U_all
    C_diag_b = (
        C32.double()
        .reshape(F_n, m, B, m, B)
        .diagonal(dim1=1, dim2=3)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    prior_only_b = torch.tensor(
        [cfgs[ci][2] == "prior" for ci in sorted(fac_pos, key=lambda c: fac_pos[c])], device=dev
    )
    R_b, sq_b, bad_b = _woodbury_from_U_batched(
        U_b, C_diag_b, sqrt_w, idx_k1, groups_by_k, m, B, prior_only_b
    )
    del U_b, C_diag_b
    C64_redo: dict[int, Any] = {}
    pos2ci = {pos: ci for ci, pos in fac_pos.items()}
    exact_mats: dict[str, Any] = {}

    def _A_exact(f: int, a_all: Any, ex_mats: dict[str, Any]) -> Any:
        if use_full_gram:
            return a_all[f]
        if not ex_mats:
            He = (X_s * w_s[:, None]).T @ X_s
            dv = torch.diagonal(He) / wsum
            dp = (dv / max(float(dv.mean().item()), 1e-30)).clamp(min=1e-6)
            ex_mats["H_emp"] = He
            ex_mats["diag_prior"] = torch.diag(dp / float(dp.mean().item()))
        fam_idx, tf, kind = cfgs[pos2ci[f]]
        P_mat = Hp_n if fam_idx == 0 else ex_mats["diag_prior"]
        if kind == "prior":
            return 0.5 * (P_mat + P_mat.T) + damp * eye
        A = ex_mats["H_emp"] + tf * P_mat + (damp * (wsum + tf)) * eye
        return 0.5 * (A + A.T)

    def _redo(f: int, a_all: Any, ex_mats: dict[str, Any], c64_redo: dict[int, Any]) -> None:
        W64_FALLBACK_COUNT[0] += 1
        C64 = hessian.chol_spd_torch(_A_exact(f, a_all, ex_mats))
        U64 = torch.linalg.solve_triangular(C64, X_s.T, upper=False).T
        Cd64 = C64.reshape(m, B, m, B).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        R_f, sq_f = _woodbury_from_U(
            U64, Cd64, sqrt_w, idx_k1, groups_by_k, m, B, bool(prior_only_b[f])
        )
        R_b[f] = R_f
        sq_b[f] = sq_f
        c64_redo[f] = C64

    for f in torch.nonzero(bad_b | init_bad).flatten().tolist():
        _redo(f, A_all, exact_mats, C64_redo)
    fam0 = [
        (fac_pos[ci], ci)
        for ci, (fam_idx, _tf, kind) in enumerate(cfgs)
        if fam_idx == 0 and kind != "ident"
    ]
    if fam0:
        sq_now = sq_b.tolist()
        best_sq = min(sq_now[f] for f, _ in fam0)
        for f, _ in fam0:
            if f not in C64_redo and sq_now[f] <= best_sq * (1.0 + W64_TAU_TIE_REL) + 1e-300:
                cnt = sum(
                    1 for g, _ in fam0 if sq_now[g] <= best_sq * (1.0 + W64_TAU_TIE_REL) + 1e-300
                )
                if cnt >= 2:
                    _redo(f, A_all, exact_mats, C64_redo)
    del A_all, exact_mats
    sq_list = sq_b.tolist()
    Rs_list: list[Any] = []
    best_hp_risk = float("inf")
    best_tau_hp = math.inf
    for ci, (fam_idx, tf, kind) in enumerate(cfgs):
        if kind == "ident":
            R_k = (X_s * sqrt_w[:, None]).reshape(n, m, B)
            sq_k = float((R_k * R_k).sum().item())
        else:
            R_k = R_b[fac_pos[ci]]
            sq_k = float(sq_list[fac_pos[ci]])
        if fam_idx == 0:
            rk_val = sq_k / wsum_loo
            if rk_val < best_hp_risk:
                best_hp_risk, best_tau_hp = rk_val, tf
        Rs_list.append(R_k)

    K = len(cfgs)
    R_flat = torch.stack(Rs_list, dim=0).permute(2, 0, 1, 3).reshape(m, K, n * B)
    M_blk = (torch.bmm(R_flat, R_flat.transpose(1, 2)) / wsum_loo).detach().cpu().numpy()
    del Rs_list, R_flat

    alphas = np.zeros((m, K), dtype=np.float64)
    alphas[0, 0] = 1.0
    if m > 1:
        alphas[1:] = solve_simplex_qp_batch(M_blk[1:])
    loo_risk = float(M_blk[0, 0, 0]) + float(
        np.einsum("bi,bij,bj->", alphas[1:], M_blk[1:], alphas[1:])
    )

    active_k = [kk for kk in range(K) if float(np.max(alphas[:, kk])) > 1e-12]
    fac_active = [kk for kk in active_k if cfgs[kk][2] != "ident"]
    T_star = torch.zeros((d, d), dtype=torch.float64, device=dev)
    row_w = torch.from_numpy(np.repeat(alphas, B, axis=0)).to(dev)
    row_w = torch.where(row_w > 1e-12, row_w, torch.zeros_like(row_w))
    fac32 = [kk for kk in fac_active if fac_pos[kk] not in C64_redo]
    if fac32:
        T_fac = hessian.block_T_from_chol_batched(C32[[fac_pos[kk] for kk in fac32]], B)
        for j, kk in enumerate(fac32):
            T_star.add_(T_fac[j].double() * row_w[:, kk : kk + 1])
        del T_fac
    for kk in fac_active:
        if fac_pos[kk] in C64_redo:
            T_star.add_(
                hessian.block_T_from_chol_batched(C64_redo[fac_pos[kk]].unsqueeze(0), B)[0]
                * row_w[:, kk : kk + 1]
            )
    del C64_redo
    for kk in active_k:
        if cfgs[kk][2] == "ident":
            T_star.add_(eye * row_w[:, kk : kk + 1])
    del C32
    L_star = torch.linalg.solve_triangular(T_star.float(), eye.float(), upper=False).double()
    return T_star, L_star, loo_risk, best_tau_hp
