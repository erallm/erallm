"""Reference `w64_pbunion` input Hessian solver and `HinFactor` dataclass."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from erallm_quant import hessian
from erallm_quant._deps import require_torch

W64_DEFAULT_TAUS: tuple[float, ...] = (
    4.0,
    16.0,
    64.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
    16384.0,
    math.inf,
)
W64_FAST_TAUS: tuple[float, ...] = W64_DEFAULT_TAUS
W64_TAU_TIE_REL = 1e-4
W64_LEV_MIN = 1e-3
W64_FALLBACK_COUNT = [0]

LOOST_TAUS: tuple[float, ...] = (16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, math.inf)
LOOST_BLOCK_B = 16
LOOST_DAMP = 0.01
LOOST_MAX_TOK = 2048


@dataclass(frozen=True)
class HinFactor:
    l_in: Any
    h_polish: Any
    best_tau: float
    mode: str


# =============================================================================
# 1. W64-pbUnion Ref (FP64 Group-Woodbury LOO + Simplex QP)
# =============================================================================
def _project_simplex_np(v: np.ndarray) -> np.ndarray:
    K = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, K + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = float(w.sum())
    return w / s if s > 0.0 else np.full(K, 1.0 / K, dtype=np.float64)


def _solve_simplex_qp_np(M: np.ndarray, max_iter: int = 800, tol: float = 1e-12) -> np.ndarray:
    """Minimize `alpha^T M alpha` over `alpha in Delta_K` via Nesterov APG with adaptive restart."""
    Ms = 0.5 * (M + M.T)
    K = Ms.shape[0]
    if K == 1:
        return np.ones(1, dtype=np.float64)
    scale = max(float(np.max(np.diag(Ms))), 1e-30)
    Ms_n = Ms / scale
    L_lip = max(float(np.linalg.eigvalsh(Ms_n)[-1]), 1e-12)
    step = 1.0 / (2.0 * L_lip)
    best_k = int(np.argmin(np.diag(Ms_n)))
    x = np.zeros(K, dtype=np.float64)
    x[best_k] = 1.0
    y = x.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (Ms_n @ y)
        x_next = _project_simplex_np(y - step * grad)
        if float(np.dot(y - x_next, x_next - x)) > 0.0:
            t = 1.0
            y = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        x = x_next
        g_x = Ms_n @ x
        if float(x @ g_x) - float(np.min(g_x)) <= tol:
            break
    return x


def subsample_w64_windows(
    idx: np.ndarray,
    wts: np.ndarray,
    max_tok: int = 2048,
    win_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample `(idx, wts)` to `<= max_tok` tokens while keeping contiguous `W64` windows intact."""
    n = int(idx.size)
    if n == 0:
        empty_i = np.empty((0,), dtype=np.int64)
        return empty_i, np.empty((0,), dtype=np.float32), empty_i
    wids = idx // int(win_size)
    if n <= int(max_tok):
        return idx, wts, wids
    order = np.argsort(wids, kind="stable")
    idx_s = idx[order]
    wts_s = wts[order]
    wid_s = wids[order]
    change = np.flatnonzero(np.diff(wid_s)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    n_win = int(starts.size)
    avg_k = float(n) / float(n_win)
    want_w = max(1, min(n_win, round(float(max_tok) / max(avg_k, 1.0))))
    sel_w = np.unique(np.linspace(0, n_win - 1, want_w, dtype=np.int64))
    picked_pos: list[np.ndarray] = []
    tot = 0
    for wi in sel_w.tolist():
        s0, s1 = int(starts[wi]), int(ends[wi])
        sz = s1 - s0
        if tot == 0 and sz > int(max_tok):
            picked_pos.append(np.arange(s0, s0 + int(max_tok), dtype=np.int64))
            tot = int(max_tok)
            break
        if tot + sz > int(max_tok):
            break
        picked_pos.append(np.arange(s0, s1, dtype=np.int64))
        tot += sz
    pos_all = np.concatenate(picked_pos, axis=0)
    return idx_s[pos_all], wts_s[pos_all], wid_s[pos_all]


def woodbury_eig_clamped_solve(M: Any, R: Any, floor: float = 1e-12) -> Any:
    """`M^{-1} R` for symmetric `M [..., k, k]` with eigenvalues clamped at `floor`."""
    torch = require_torch()

    lam, V = torch.linalg.eigh(M)
    return V @ ((V.transpose(-1, -2) @ R) / lam.clamp(min=floor)[..., None])


def _group_woodbury_loo_residuals_torch(
    C: Any,
    X_s: Any,
    sqrt_w: Any,
    idx_k1: Any | None,
    groups_by_k: dict[int, Any],
    B: int = 16,
    is_prior_only: bool = False,
) -> tuple[Any, float]:
    """Single-Cholesky exact rank-k Group-Woodbury LOO weighted residual tensor `R_loo [n, m, B]`."""
    torch = require_torch()

    n, d = int(X_s.shape[0]), int(X_s.shape[1])
    m = d // B
    dev = C.device
    U = torch.linalg.solve_triangular(C, X_s.T, upper=False).T
    U_w_blk = (U * sqrt_w[:, None]).reshape(n, m, B)
    C_diag = C.reshape(m, B, m, B).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    R_w_blk = torch.einsum("nmb,mcb->nmc", U_w_blk, C_diag)

    if is_prior_only:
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
            try:
                L_all = torch.linalg.cholesky(M_all)
            except RuntimeError:
                L_all = None
                with contextlib.suppress(RuntimeError):
                    L_all = torch.linalg.cholesky(M_all + 1e-12 * eye_k)
            if L_all is not None:
                Y_all = torch.cholesky_solve(Rg, L_all)
            else:
                Y_all = woodbury_eig_clamped_solve(M_all, Rg)
            R_loo[im] = Y_all.permute(0, 2, 1, 3)
            del Ug, Rg, G_all, H_all, M_all, L_all, Y_all

    return R_loo, float((R_loo * R_loo).sum().item())


def compute_w64_pbunion_L_torch(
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
    """FP64 exact `W64-pbUnion` (`TwoSidedMinimaxOpt` + `GroupedWoodburyLOO`)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(X_rot, Hp_rot, H_emp_full_rot)

    X64 = X_rot.double()
    dev = X64.device
    w64 = torch.as_tensor(w_tok, dtype=torch.float64, device=dev).reshape(-1)
    Hp64 = 0.5 * (Hp_rot.double() + Hp_rot.double().T)
    n, d = int(X64.shape[0]), int(X64.shape[1])
    m = d // B
    eye = torch.eye(d, dtype=torch.float64, device=dev)

    if normalize:
        md_p = max(float(torch.diagonal(Hp64).mean().item()), 1e-30)
        Hp_n = Hp64 / md_p
    else:
        Hp_n = Hp64

    wsum_raw = float(w64.sum().item()) if n > 0 else 0.0
    if n == 0 or wsum_raw <= 0.0:
        Hp_d = 0.5 * (Hp_n + Hp_n.T) + damp * eye
        C = hessian.chol_spd_torch(Hp_d)
        return (
            hessian.block_ldl_T_from_chol_torch(C, B),
            hessian.block_ldl_L_from_chol_torch(C, B),
            float("nan"),
            math.inf,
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
            w_s = w64
            wsum = float(wsum_full_raw)
            X_s = X64
            H_emp = Hf64
        wsum_loo = max(float(w_s.sum().item()), 1e-30)
    else:
        if normalize:
            w_s = w64 * (float(n) / wsum_raw)
            wsum = float(n)
            diag_emp = (w_s[:, None] * (X64 * X64)).sum(dim=0) / wsum
            md_e = max(float(diag_emp.mean().item()), 1e-30)
            X_s = X64 / math.sqrt(md_e)
        else:
            w_s = w64
            wsum = wsum_raw
            X_s = X64
        H_emp = (X_s * w_s[:, None]).T @ X_s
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
        gk = int(g.size)
        if gk == 1:
            k1_list.append(int(g[0]))
        else:
            buckets_k.setdefault(gk, []).append(g)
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

    Rs_list: list[Any] = []
    Cs_list: list[Any | None] = []
    best_hp_risk = float("inf")
    best_tau_hp = math.inf

    for fam_idx, P_mat in enumerate((Hp_n, H_diag_prior)):
        P_d = 0.5 * (P_mat + P_mat.T) + damp * eye
        for tau in taus:
            tau_f = float(tau)
            if math.isinf(tau_f):
                if fam_idx == 1 and hp_is_diag:
                    continue
                if fam_idx == 1:
                    Cs_list.append(None)
                    R_k = (X_s * sqrt_w[:, None]).reshape(n, m, B)
                    sq_k = float((R_k * R_k).sum().item())
                else:
                    C = hessian.chol_spd_torch(P_d)
                    Cs_list.append(C)
                    R_k, sq_k = _group_woodbury_loo_residuals_torch(
                        C, X_s, sqrt_w, idx_k1, groups_by_k, B=B, is_prior_only=True
                    )
            else:
                scale = wsum + tau_f
                A_full = H_emp + tau_f * P_mat + (damp * scale) * eye
                A_full = 0.5 * (A_full + A_full.T)
                C = hessian.chol_spd_torch(A_full)
                Cs_list.append(C)
                R_k, sq_k = _group_woodbury_loo_residuals_torch(
                    C, X_s, sqrt_w, idx_k1, groups_by_k, B=B, is_prior_only=False
                )
            if fam_idx == 0:
                rk_val = sq_k / wsum_loo
                if rk_val < best_hp_risk:
                    best_hp_risk = rk_val
                    best_tau_hp = tau_f
            Rs_list.append(R_k)

    K = len(Cs_list)
    R_flat = torch.stack(Rs_list, dim=0).permute(2, 0, 1, 3).reshape(m, K, n * B)
    M_blk = (torch.bmm(R_flat, R_flat.transpose(1, 2)) / wsum_loo).detach().cpu().numpy()
    del Rs_list, R_flat

    alphas = np.zeros((m, K), dtype=np.float64)
    alphas[0, 0] = 1.0
    loo_risk = float(M_blk[0, 0, 0])
    for b in range(1, m):
        ab = _solve_simplex_qp_np(M_blk[b])
        alphas[b] = ab
        loo_risk += float(ab @ M_blk[b] @ ab)

    active_k = [k for k in range(K) if float(np.max(alphas[:, k])) > 1e-12]
    T_cache: dict[int, Any] = {}
    for k in active_k:
        Ck = Cs_list[k]
        T_cache[k] = eye if Ck is None else hessian.block_ldl_T_from_chol_torch(Ck, B)
    del Cs_list

    T_star = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for b in range(m):
        s, e = b * B, (b + 1) * B
        blk = torch.zeros((B, e), dtype=torch.float64, device=dev)
        for k in active_k:
            wk = float(alphas[b, k])
            if wk > 1e-12:
                blk.add_(T_cache[k][s:e, :e], alpha=wk)
        T_star[s:e, :e] = blk

    L_star = torch.linalg.solve_triangular(T_star, eye, upper=False)
    return T_star, L_star, loo_risk, best_tau_hp
