"""LOOST input Hessian solver (`compute_loost_L`, `prepare_loost_expert_data`) and `build_input_ldl` dispatcher."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from erallm_quant import hessian
from erallm_quant._deps import require_torch, require_torch_nn_functional

from .w64_fast import compute_w64_pbunion_L_fast
from .w64_ref import (
    LOOST_BLOCK_B,
    LOOST_DAMP,
    LOOST_MAX_TOK,
    LOOST_TAUS,
    W64_DEFAULT_TAUS,
    HinFactor,
    compute_w64_pbunion_L_torch,
)


def solve_simplex_qp(M: np.ndarray, n_iters: int = 500) -> np.ndarray:
    """Solve `min_{a in Delta_K} a^T M a` via away-step Frank-Wolfe."""
    M = np.asarray(M, dtype=np.float64)
    K = int(M.shape[0])
    if M.shape != (K, K) or K < 1:
        raise ValueError(f"M must be square non-empty, got {M.shape}")
    M = 0.5 * (M + M.T)
    best = int(np.argmin(np.diag(M)))
    a = np.zeros(K, dtype=np.float64)
    a[best] = 1.0
    if K == 1:
        return a

    for _ in range(n_iters):
        g = M @ a
        j_fw = int(np.argmin(g))
        d_fw = -a
        d_fw[j_fw] += 1.0
        gap_fw = float(-(g @ d_fw))
        scale = max(abs(float(a @ g)), 1.0)
        if gap_fw <= 1e-14 * scale:
            break

        active = np.flatnonzero(a > 1e-15)
        if active.size > 1:
            j_aw = int(active[int(np.argmax(g[active]))])
            d_aw = a.copy()
            d_aw[j_aw] -= 1.0
            gap_aw = float(-(g @ d_aw))
        else:
            j_aw = -1
            d_aw = d_fw
            gap_aw = -1.0

        if gap_fw >= gap_aw or active.size <= 1 or a[j_aw] >= 1.0 - 1e-15:
            d, num, max_step = d_fw, gap_fw, 1.0
        else:
            d, num, max_step = d_aw, gap_aw, float(a[j_aw] / (1.0 - a[j_aw]))

        den = float(d @ (M @ d))
        if den <= 1e-30:
            step = max_step
        else:
            step = min(max_step, max(0.0, num / den))
        if step <= 0.0:
            break
        a = a + step * d
        a[a < 1e-15] = 0.0
        s = float(a.sum())
        if s > 0.0:
            a /= s
    return a


def stratified_subsample_indices(n_e: int, max_tok: int = LOOST_MAX_TOK) -> np.ndarray:
    if n_e <= 0:
        return np.empty(0, dtype=np.int64)
    if n_e <= max_tok:
        return np.arange(n_e, dtype=np.int64)
    return np.linspace(0, n_e - 1, max_tok, dtype=np.int64)


def router_w_tok(w_e: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_e, dtype=np.float64).reshape(-1)
    n_e = int(arr.size)
    if n_e == 0:
        return np.empty(0, dtype=np.float64)
    w2 = arr * arr
    s = float(w2.sum())
    if not math.isfinite(s) or s <= 1e-30:
        return np.ones(n_e, dtype=np.float64)
    return float(n_e) * (w2 / s)


def _safe_cholesky_batch(A_all: Any) -> Any:
    torch = require_torch()

    C, info = torch.linalg.cholesky_ex(A_all)
    if int(info.max().item()) == 0:
        return C
    d = int(A_all.shape[-1])
    eye = torch.eye(d, dtype=torch.float64, device=A_all.device)
    md = torch.diagonal(A_all, dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-30)
    for eps in (1e-8, 1e-6, 1e-4, 1e-2):
        C, info = torch.linalg.cholesky_ex(A_all + (eps * md)[:, None, None] * eye[None])
        if int(info.max().item()) == 0:
            return C
    raise RuntimeError("ExactBlockLOO: Cholesky failed even after diagonal escalation")


def _L_and_T_from_chol(C: Any, B: int) -> tuple[Any, Any]:
    torch = require_torch()

    d = int(C.shape[0])
    m = d // B
    dev = C.device
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    eye_B = torch.eye(B, dtype=torch.float64, device=dev).expand(m, B, B)
    C_diag = C.view(m, B, m, B).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    C_diag_inv = torch.linalg.solve_triangular(C_diag, eye_B, upper=False)
    L = torch.einsum("rmc,mck->rmk", C.view(d, m, B), C_diag_inv).reshape(d, d)
    Cinv = torch.linalg.solve_triangular(C, eye_d, upper=False)
    T = torch.bmm(C_diag, Cinv.view(m, B, d)).reshape(d, d)
    return L, T


def exact_block_loo_from_rotated(
    H_emp_s: Any,
    X_loo_s: Any,
    w_loo: Any,
    wsum: float,
    Hp_s: Any,
    taus: tuple[float, ...] = LOOST_TAUS,
    B: int = LOOST_BLOCK_B,
    damp: float = LOOST_DAMP,
    return_details: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Exact Block-Cholesky LOO stacking (Lean Theorem 4) on already-rotated, unit-normalized tensors."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Hp_s, H_emp_s, X_loo_s)
    d = int(Hp_s.shape[0])
    if d % B != 0:
        raise ValueError(f"dim {d} not divisible by block size {B}")
    m = d // B
    K = len(taus)
    n_loo = int(X_loo_s.shape[0])
    dev = Hp_s.device
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    A_list = []
    is_inf: list[bool] = []
    for tau in taus:
        if math.isinf(tau):
            Ak = Hp_s + damp * eye_d
            is_inf.append(True)
        else:
            Ak = H_emp_s + float(tau) * Hp_s + (float(damp) * (float(wsum) + float(tau))) * eye_d
            is_inf.append(False)
        A_list.append(0.5 * (Ak + Ak.T))
    A_all = torch.stack(A_list, dim=0)
    C_all = _safe_cholesky_batch(A_all)
    del A_all, A_list

    U_all = torch.linalg.solve_triangular(
        C_all, X_loo_s.T.unsqueeze(0).expand(K, d, n_loo), upper=False
    ).transpose(-1, -2)

    C_diag = C_all.view(K, m, B, m, B).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).contiguous()
    U_blk = U_all.view(K, n_loo, m, B)
    R_blk = torch.einsum("knmb,kmrb->knmr", U_blk, C_diag)

    U2 = U_blk.square().sum(dim=-1)
    cum = torch.zeros_like(U2)
    if m > 1:
        cum[:, :, 1:] = torch.cumsum(U2[:, :, :-1], dim=-1)
    is_fin = torch.tensor(
        [0.0 if f else 1.0 for f in is_inf], dtype=torch.float64, device=dev
    ).view(K, 1, 1)
    denom = 1.0 - is_fin * w_loo.view(1, n_loo, 1) * cum
    min_den = float(denom.min().item())
    if not math.isfinite(min_den) or min_den <= 0.0:
        raise FloatingPointError(f"ExactBlockLOO non-positive leverage denom: min={min_den}")

    R_loo = (R_blk / denom.unsqueeze(-1)).reshape(K, n_loo, d)
    w_loo_sum = max(float(w_loo.sum().item()), 1e-30)
    Rw = (R_loo * torch.sqrt(w_loo).view(1, n_loo, 1)).reshape(K, n_loo * d)
    M_g_t = (Rw @ Rw.T) / w_loo_sum
    M_g = M_g_t.cpu().numpy()
    M_g = 0.5 * (M_g + M_g.T)
    loo_tots = np.diag(M_g).copy()
    alpha = solve_simplex_qp(M_g)
    del U_all, U_blk, R_blk, U2, cum, denom, Rw, M_g_t

    active = [k for k in range(K) if float(alpha[k]) > 1e-12]
    if not active:
        active = [int(np.argmin(loo_tots))]
    a_sum = sum(float(alpha[k]) for k in active)
    T_st = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for k in active:
        ak = float(alpha[k]) / a_sum
        Cinv_k = torch.linalg.solve_triangular(C_all[k], eye_d, upper=False)
        T_k = torch.bmm(C_diag[k], Cinv_k.view(m, B, d)).reshape(d, d)
        T_st.add_(T_k, alpha=ak)
        del Cinv_k, T_k

    L_st = torch.linalg.solve_triangular(T_st, eye_d, upper=False)
    info: dict[str, Any] = {
        "alpha": alpha,
        "loo_tots": loo_tots,
        "loo_stacked": float(alpha @ (M_g @ alpha)),
        "min_denom": min_den,
        "n_active": len(active),
        "cold_prior_only": False,
    }
    if return_details:
        info["T_st"] = T_st
        info["R_loo"] = R_loo
        info["M_g"] = M_g
    else:
        del T_st, R_loo
    del C_all, C_diag
    return L_st, info


def compute_loost_L(
    H_emp_orig: Any,
    X_loo_orig: Any,
    w_loo: Any,
    wsum: float,
    Hp_orig: Any,
    suh: Any,
    S_mod: Any | None = None,
    taus: tuple[float, ...] = LOOST_TAUS,
    B: int = LOOST_BLOCK_B,
    damp: float = LOOST_DAMP,
    return_details: bool = False,
    *,
    use_exact_fwht: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compute exact `LOO_st` unit block-lower `L_st [d, d]` (FP64) in rotated `suh` basis."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(Hp_orig, H_emp_orig, X_loo_orig)
    if S_mod is None:
        rot_fn = hessian.rotate_h_exact if use_exact_fwht else hessian.rotate_h
        had_fn = hessian.had_cols_exact if use_exact_fwht else hessian.had_cols
    else:
        rot_fn = S_mod.rotate_h
        had_fn = S_mod.had_cols

    d = int(Hp_orig.shape[0])
    dev = Hp_orig.device
    suh_d = suh.double()

    Hp_rot = rot_fn(Hp_orig.double(), suh_d)
    Hp_rot = 0.5 * (Hp_rot + Hp_rot.T)
    md_p = float(torch.diagonal(Hp_rot).mean().item())
    if not math.isfinite(md_p) or md_p <= 1e-30:
        Hp_s = torch.eye(d, dtype=torch.float64, device=dev)
    else:
        Hp_s = Hp_rot / md_p
    del Hp_rot

    def _pure_prior() -> tuple[Any, dict[str, Any]]:
        A_inf = Hp_s + float(damp) * torch.eye(d, dtype=torch.float64, device=dev)
        A_inf = 0.5 * (A_inf + A_inf.T)
        C_inf = _safe_cholesky_batch(A_inf.unsqueeze(0))[0]
        L_inf, T_inf = _L_and_T_from_chol(C_inf, B)
        alpha = np.zeros(len(taus), dtype=np.float64)
        inf_idx = next((i for i, t in enumerate(taus) if math.isinf(t)), len(taus) - 1)
        alpha[inf_idx] = 1.0
        info: dict[str, Any] = {
            "alpha": alpha,
            "loo_tots": None,
            "loo_stacked": None,
            "min_denom": 1.0,
            "n_active": 1,
            "cold_prior_only": True,
        }
        if return_details:
            info["T_st"] = T_inf
        return L_inf, info

    if (
        H_emp_orig is None
        or X_loo_orig is None
        or w_loo is None
        or wsum <= 0.0
        or int(X_loo_orig.shape[0]) == 0
    ):
        return _pure_prior()

    H_emp_rot = rot_fn(H_emp_orig.double(), suh_d)
    H_emp_rot = 0.5 * (H_emp_rot + H_emp_rot.T)
    md_e = float(torch.diagonal(H_emp_rot).mean().item()) / float(wsum)
    if not math.isfinite(md_e) or md_e <= 1e-30:
        return _pure_prior()

    H_emp_s = H_emp_rot / md_e
    del H_emp_rot
    X_loo_rot = had_fn(X_loo_orig.double() * suh_d[None, :])
    X_loo_s = X_loo_rot / math.sqrt(md_e)
    del X_loo_rot
    return exact_block_loo_from_rotated(
        H_emp_s,
        X_loo_s,
        w_loo.double(),
        float(wsum),
        Hp_s,
        taus=taus,
        B=B,
        damp=damp,
        return_details=return_details,
    )


def prepare_loost_expert_data(
    idx: np.ndarray,
    wts: np.ndarray,
    mm_h: Any,
    Wgu_e: Any,
    X_prior: Any,
    dev: Any,
    max_tok: int = LOOST_MAX_TOK,
    acc_chunk: int = 16384,
) -> dict[str, Any]:
    """Build per-expert original-basis empirical Hessians, LOO subsample, and Hp_dn."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(dev, Wgu_e, X_prior)
    d_gu = int(mm_h.shape[1])
    d_dn = int(Wgu_e.shape[0]) // 2

    def mid_of(X: Any) -> Any:
        gu = (X.to(Wgu_e.dtype) @ Wgu_e.T).float()
        return F.silu(gu[:, :d_dn]) * gu[:, d_dn:]

    with torch.no_grad():
        mp = mid_of(X_prior.float())
        Hp_dn = (mp.double().T @ mp.double()) / float(mp.shape[0])
        del mp

        n_e = int(idx.size)
        if n_e == 0:
            return {
                "n_e": 0,
                "wsum": 0.0,
                "H_emp_gu": None,
                "H_emp_dn": None,
                "X_loo_gu": None,
                "X_loo_dn": None,
                "w_loo": None,
                "Hp_dn": Hp_dn,
            }

        w_tok = router_w_tok(wts)
        wsum = float(w_tok.sum())
        H_emp_gu = torch.zeros((d_gu, d_gu), dtype=torch.float64, device=dev)
        H_emp_dn = torch.zeros((d_dn, d_dn), dtype=torch.float64, device=dev)
        for c0 in range(0, n_e, acc_chunk):
            c1 = min(c0 + acc_chunk, n_e)
            X_c = mm_h[torch.from_numpy(idx[c0:c1])].to(dev).float()
            mid_c = mid_of(X_c)
            wt_c = torch.from_numpy(w_tok[c0:c1]).to(dev, dtype=torch.float64)
            Xd = X_c.double()
            md = mid_c.double()
            H_emp_gu.addmm_((Xd * wt_c[:, None]).T, Xd)
            H_emp_dn.addmm_((md * wt_c[:, None]).T, md)
            del X_c, mid_c, wt_c, Xd, md

        pick = stratified_subsample_indices(n_e, int(max_tok))
        X_loo_gu = mm_h[torch.from_numpy(idx[pick])].to(dev).float()
        X_loo_dn = mid_of(X_loo_gu)
        w_loo = torch.from_numpy(w_tok[pick]).to(dev, dtype=torch.float64)
        return {
            "n_e": n_e,
            "wsum": wsum,
            "H_emp_gu": H_emp_gu,
            "H_emp_dn": H_emp_dn,
            "X_loo_gu": X_loo_gu,
            "X_loo_dn": X_loo_dn,
            "w_loo": w_loo,
            "Hp_dn": Hp_dn,
        }


# =============================================================================
# 4. Clean Lever Slot Dispatcher (`build_input_ldl`)
# =============================================================================
def build_input_ldl(
    mode: str,
    x_e: Any,
    w2_e: Any,
    hp_prior: Any,
    suh: Any,
    *,
    window_ids: np.ndarray | None = None,
    cold_thresh: int = 8192,
    tau_shg: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    impl: str = "fast",
    n_full: int | None = None,
    h_emp_full: Any | None = None,
    wsum_full_raw: float | None = None,
    B: int = 16,
    taus: tuple[float, ...] | None = None,
    S_mod: Any | None = None,
) -> HinFactor:
    """Dispatch hot vs cold input Hessian LDL factor (`shg`, `w64_pbunion[_cold]`, `loost_{all,cold}`)."""
    torch = require_torch()

    valid_modes = ("shg", "w64_pbunion", "w64_pbunion_cold", "loost_all", "loost_cold")
    if mode not in valid_modes:
        raise ValueError(f"unsupported hin mode={mode!r}; expected one of {valid_modes}")
    if impl not in ("fast", "ref"):
        raise ValueError(f"unsupported impl={impl!r}; expected 'fast' or 'ref'")

    hessian._check_cuda_tf32_off(hp_prior, x_e, h_emp_full)
    if S_mod is None:
        rot_fn = hessian.rotate_h_exact if impl == "fast" else hessian.rotate_h
        had_fn = hessian.had_cols_exact if impl == "fast" else hessian.had_cols
    else:
        rot_fn = S_mod.rotate_h
        had_fn = S_mod.had_cols

    n_sub = 0 if x_e is None else int(x_e.shape[0])
    n_e = int(n_full) if n_full is not None else n_sub
    use_w64 = (mode == "w64_pbunion") or (mode == "w64_pbunion_cold" and n_e < int(cold_thresh))
    use_loost = (mode == "loost_all") or (mode == "loost_cold" and n_e < int(cold_thresh))

    hp64 = hp_prior.double()
    suh64 = suh.double()

    if use_w64:
        wids = (
            np.zeros((0,), dtype=np.int64) if n_sub == 0 else np.asarray(window_ids, dtype=np.int64)
        )
        if n_sub > 0 and window_ids is None:
            raise ValueError("window_ids is required for w64_pbunion modes when x_e is non-empty")
        x64 = (
            x_e.double()
            if x_e is not None
            else torch.empty((0, int(hp64.shape[0])), dtype=torch.float64, device=hp64.device)
        )
        w2_t = (
            torch.as_tensor(w2_e, dtype=torch.float64, device=hp64.device).reshape(-1)
            if w2_e is not None
            else torch.empty((0,), dtype=torch.float64, device=hp64.device)
        )
        x_rot = had_fn(x64 * suh64[None, :]) if n_sub > 0 else x64
        hp_rot = rot_fn(hp64.unsqueeze(0), suh64.unsqueeze(0))[0]
        h_emp_rot = (
            rot_fn(h_emp_full.double().unsqueeze(0), suh64.unsqueeze(0))[0]
            if (h_emp_full is not None and n_e > n_sub)
            else None
        )
        wsum_full = (
            float(wsum_full_raw)
            if wsum_full_raw is not None
            else (float(w2_t.sum().item()) if n_sub > 0 else 0.0)
        )
        fn = compute_w64_pbunion_L_fast if impl == "fast" else compute_w64_pbunion_L_torch
        _, l_in, _, best_tau = fn(
            x_rot,
            w2_t,
            hp_rot,
            wids,
            taus=(W64_DEFAULT_TAUS if taus is None else taus),
            B=int(B),
            damp=float(damp),
            H_emp_full_rot=h_emp_rot,
            n_full=n_e,
            wsum_full_raw=wsum_full,
        )
        if h_emp_full is not None:
            h_emp_use = h_emp_full.double()
        elif n_sub > 0:
            h_emp_use = (x64 * w2_t[:, None]).T @ x64
        else:
            h_emp_use = None
        if math.isinf(best_tau) or h_emp_use is None:
            h_polish = hessian.damped_h(hessian.nrm_h(hp64), float(damp))
        else:
            h_polish = hessian.damped_h(
                hessian.shrink_h(h_emp_use, n_e, hp64, best_tau), float(damp)
            )
        return HinFactor(l_in=l_in, h_polish=h_polish, best_tau=float(best_tau), mode=mode)

    if use_loost:
        x64 = x_e.double() if (x_e is not None and n_sub > 0) else None
        w2_t = (
            torch.as_tensor(w2_e, dtype=torch.float64, device=hp64.device).reshape(-1)
            if (w2_e is not None and n_sub > 0)
            else None
        )
        if h_emp_full is not None:
            h_emp_use = h_emp_full.double()
        elif x64 is not None and w2_t is not None:
            h_emp_use = (x64 * w2_t[:, None]).T @ x64
        else:
            h_emp_use = None
        wsum = (
            float(wsum_full_raw)
            if wsum_full_raw is not None
            else (float(w2_t.sum().item()) if w2_t is not None else 0.0)
        )
        l_in, _ = compute_loost_L(
            h_emp_use,
            x64,
            w2_t,
            wsum,
            hp64,
            suh64,
            S_mod=S_mod,
            taus=(LOOST_TAUS if taus is None else taus),
            B=int(B),
            damp=float(damp),
            use_exact_fwht=(impl == "fast"),
        )
        h_polish = hessian.damped_h(
            hessian.shrink_h(h_emp_use, n_e, hp64, float(tau_shg)), float(damp)
        )
        return HinFactor(l_in=l_in, h_polish=h_polish, best_tau=float(tau_shg), mode=mode)

    # Hot expert (n_e >= cold_thresh) or explicit mode == "shg"
    if h_emp_full is not None:
        h_emp_use = h_emp_full.double()
    elif x_e is not None and n_sub > 0:
        x64 = x_e.double()
        w2_t = torch.as_tensor(w2_e, dtype=torch.float64, device=hp64.device).reshape(-1)
        h_emp_use = (x64 * w2_t[:, None]).T @ x64
    else:
        h_emp_use = None
    h_polish = hessian.damped_h(hessian.shrink_h(h_emp_use, n_e, hp64, float(tau_shg)), float(damp))
    h_rot = rot_fn(h_polish.unsqueeze(0), suh64.unsqueeze(0))
    use_fp32 = (impl == "fast") and hessian.ldl16_fp32_enabled()
    l_in = hessian.ldl16_batched_fp64(h_rot, fp32_chol=use_fp32)[0]
    return HinFactor(l_in=l_in, h_polish=h_polish, best_tau=float(tau_shg), mode="shg")
