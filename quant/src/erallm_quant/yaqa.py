"""In-process Fisher output Hessian H_O and SafeYAQA 2-sided LDLQ selector (ref + batched fast).

Pure in-process implementation with zero external pipeline wrappers.
Torch is imported lazily so this module remains CPU-importable under numpy-only environments.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import hessian
from erallm_quant._deps import require_torch, require_torch_nn_functional

DEFAULT_N_EXP = 256
SAFE_YAQA_TIE_ABS = 1e-4


@dataclass(frozen=True)
class YaqaResult:
    l_out: Any
    alpha: float
    cv_ratio: float
    safe_cv: bool


def sy_final_fp32_enabled() -> bool:
    return os.environ.get("W3_FAST_SY_FINAL_FP32", "1") == "1"


def load_fisher_layer_for_wave3(
    npz_path: str | Path,
    torch_mod: Any,
    n_exp: int = DEFAULT_N_EXP,
) -> dict[str, Any]:
    """Load `fisher_experts_L{l:02d}.npz` into exact dict expected by Wave-3 expert quantization."""
    with np.load(npz_path) as z:
        mm_u16 = np.ascontiguousarray(z["mm_bf16_u16"], dtype=np.uint16)
        g_u16 = np.ascontiguousarray(z["g_bf16_u16"], dtype=np.uint16)
        r_inds = np.ascontiguousarray(z["r_inds"], dtype=np.int64)
        r_scores = np.ascontiguousarray(z["r_scores"], dtype=np.float32)
    mm_t = torch_mod.from_numpy(mm_u16.view(np.int16)).view(torch_mod.bfloat16)
    g_t = torch_mod.from_numpy(g_u16.view(np.int16)).view(torch_mod.bfloat16)
    n_tok, topk = r_inds.shape
    flat_e = r_inds.reshape(-1)
    flat_t = np.repeat(np.arange(n_tok, dtype=np.int64), topk)
    flat_w = r_scores.reshape(-1)
    order = np.argsort(flat_e, kind="mergesort")
    se, st, sw = flat_e[order], flat_t[order], flat_w[order]
    counts = np.bincount(se, minlength=int(n_exp))
    offs = np.zeros(int(n_exp) + 1, dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    r_idx_list = [st[offs[e] : offs[e + 1]].copy() for e in range(int(n_exp))]
    r_w_list = [sw[offs[e] : offs[e + 1]].copy() for e in range(int(n_exp))]
    return {"mm": mm_t, "g": g_t, "r_idx": r_idx_list, "r_w": r_w_list}


def load_layer_fisher(
    fisher_dir: str | Path,
    layer_idx: int,
    torch_mod: Any,
    *,
    n_exp: int = DEFAULT_N_EXP,
) -> dict[str, Any]:
    """Locate and load `fisher_experts_L{layer_idx:02d}.npz` under `fisher_dir` (or `fisher_dir/experts`)."""
    base = Path(fisher_dir)
    fname = f"fisher_experts_L{int(layer_idx):02d}.npz"
    cand = base / "experts" / fname
    if not cand.is_file():
        cand = base / fname
    if not cand.is_file():
        raise FileNotFoundError(f"missing fisher layer npz: {base / 'experts' / fname}")
    return load_fisher_layer_for_wave3(cand, torch_mod, n_exp=int(n_exp))


def _dsilu(z: Any) -> Any:
    torch = require_torch()

    s = torch.sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def expert_h_out_fisher_q4(
    mm_f: Any,
    g_f: Any,
    idx_f: np.ndarray,
    wts_f: np.ndarray,
    Wgu_e: Any,
    Wdn_e: Any,
    Xp_f: Any,
    Gp_f: Any,
    HO_dn_prior: Any,
    tau: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    acc_chunk: int = 8192,
    return_cv_splits: bool = False,
    seq_len: int = 511,
    Xp_f0: Any | None = None,
    Gp_f0: Any | None = None,
    HO_dn_prior_0: Any | None = None,
    Xp_f1: Any | None = None,
    Gp_f1: Any | None = None,
    HO_dn_prior_1: Any | None = None,
    fp32_gram: bool = False,
) -> dict[str, Any]:
    """Dimension-generic true-Fisher output Hessians `H_O` (`[I, I]` for gate/up, `[D, D]` for down)."""
    torch = require_torch()
    F = require_torch_nn_functional()

    hessian._check_cuda_tf32_off(Wgu_e, Wdn_e, HO_dn_prior)
    dev = Wgu_e.device
    d_hid = int(Wdn_e.shape[0])
    d_inter = int(Wgu_e.shape[0]) // 2
    Wd_f32 = Wdn_e.float()
    n_f = int(idx_f.size)

    def _chain_jacobians(X: Any, G: Any) -> tuple[Any, Any]:
        gu = (X.to(Wgu_e.dtype) @ Wgu_e.T).float()
        zg, zu = gu[:, :d_inter], gu[:, d_inter:]
        gm = G.float() @ Wd_f32
        Jg = (_dsilu(zg) * zu * gm).double()
        Ju = (F.silu(zg) * gm).double()
        return Jg, Ju

    def _pgram(J: Any) -> Any:
        if fp32_gram:
            return hessian.gram32_acc_(
                torch.zeros((J.shape[1], J.shape[1]), dtype=torch.float64, device=dev), J.float()
            )
        return J.T @ J

    def _acc(Hacc: Any, J: Any, w: Any) -> None:
        if fp32_gram:
            hessian.gram32_acc_(Hacc, (J * w).float(), J.float())
        else:
            Hacc.addmm_((J * w).T, J)

    with torch.no_grad():
        Jg_p, Ju_p = _chain_jacobians(Xp_f, Gp_f)
        inv_p = 1.0 / max(float(Xp_f.shape[0]), 1.0)
        pg = _pgram(Jg_p) * inv_p
        pu = _pgram(Ju_p) * inv_p
        del Jg_p, Ju_p

        pg_0 = pg_1 = pu_0 = pu_1 = None
        if return_cv_splits:
            if Xp_f0 is not None and Gp_f0 is not None and int(Xp_f0.shape[0]) > 0:
                Jg_p0, Ju_p0 = _chain_jacobians(Xp_f0, Gp_f0)
                inv_p0 = 1.0 / max(float(Xp_f0.shape[0]), 1.0)
                pg_0 = _pgram(Jg_p0) * inv_p0
                pu_0 = _pgram(Ju_p0) * inv_p0
                del Jg_p0, Ju_p0
            if Xp_f1 is not None and Gp_f1 is not None and int(Xp_f1.shape[0]) > 0:
                Jg_p1, Ju_p1 = _chain_jacobians(Xp_f1, Gp_f1)
                inv_p1 = 1.0 / max(float(Xp_f1.shape[0]), 1.0)
                pg_1 = _pgram(Jg_p1) * inv_p1
                pu_1 = _pgram(Ju_p1) * inv_p1
                del Jg_p1, Ju_p1

        og_0 = og_1 = ou_0 = ou_1 = od_0 = od_1 = None
        n_f0 = n_f1 = 0
        if n_f > 0:
            og = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
            ou = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
            od = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev)
            if return_cv_splits:
                og_0 = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
                og_1 = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
                ou_0 = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
                ou_1 = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev)
                od_0 = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev)
                od_1 = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev)
            for c0 in range(0, n_f, acc_chunk):
                c1 = min(c0 + acc_chunk, n_f)
                idx_sl = idx_f[c0:c1]
                ti = torch.from_numpy(idx_sl)
                X = mm_f[ti].to(dev)
                G = g_f[ti].to(dev)
                w2 = torch.from_numpy(wts_f[c0:c1]).to(dev, dtype=torch.float32).square().double()
                Jg, Ju = _chain_jacobians(X, G)
                Gd = G.double()
                if return_cv_splits:
                    ev_np = ((idx_sl // max(int(seq_len), 1)) & 1) == 0
                    ev_t = torch.from_numpy(ev_np).to(dev)
                    od_t = ~ev_t
                    n0_c = int(ev_np.sum())
                    n1_c = int(idx_sl.size) - n0_c
                    n_f0 += n0_c
                    n_f1 += n1_c
                    if n0_c > 0:
                        w0 = w2[ev_t, None]
                        Jg0, Ju0, Gd0 = Jg[ev_t], Ju[ev_t], Gd[ev_t]
                        _acc(og_0, Jg0, w0)
                        _acc(ou_0, Ju0, w0)
                        _acc(od_0, Gd0, w0)
                        del w0, Jg0, Ju0, Gd0
                    if n1_c > 0:
                        w1 = w2[od_t, None]
                        Jg1, Ju1, Gd1 = Jg[od_t], Ju[od_t], Gd[od_t]
                        _acc(og_1, Jg1, w1)
                        _acc(ou_1, Ju1, w1)
                        _acc(od_1, Gd1, w1)
                        del w1, Jg1, Ju1, Gd1
                    del ev_t, od_t
                else:
                    ww = w2[:, None]
                    _acc(og, Jg, ww)
                    _acc(ou, Ju, ww)
                    _acc(od, Gd, ww)
                    del ww
                del ti, X, G, w2, Jg, Ju, Gd
            if return_cv_splits:
                assert (
                    og_0 is not None
                    and og_1 is not None
                    and ou_0 is not None
                    and ou_1 is not None
                    and od_0 is not None
                    and od_1 is not None
                )
                og = og_0 + og_1
                ou = ou_0 + ou_1
                od = od_0 + od_1
        else:
            og = ou = od = None

        sh_g = hessian.shrink_h(og, n_f, pg, tau)
        sh_u = hessian.shrink_h(ou, n_f, pu, tau)
        sh_d = hessian.shrink_h(od, n_f, HO_dn_prior, tau)

        out: dict[str, Any] = {
            "n_f": n_f,
            "HO_g": hessian.damped_h(sh_g, damp),
            "HO_u": hessian.damped_h(sh_u, damp),
            "HO_d": hessian.damped_h(sh_d, damp),
            "diag_g": torch.diagonal(sh_g).clamp(min=0.0).clone(),
            "diag_u": torch.diagonal(sh_u).clamp(min=0.0).clone(),
            "diag_d": torch.diagonal(sh_d).clamp(min=0.0).clone(),
        }
        if return_cv_splits:
            out["cv"] = {
                "n_f0": n_f0,
                "n_f1": n_f1,
                "og_0": og_0,
                "og_1": og_1,
                "pg": pg,
                "pg_0": pg_0 if pg_0 is not None else pg,
                "pg_1": pg_1 if pg_1 is not None else pg,
                "ou_0": ou_0,
                "ou_1": ou_1,
                "pu": pu,
                "pu_0": pu_0 if pu_0 is not None else pu,
                "pu_1": pu_1 if pu_1 is not None else pu,
                "od_0": od_0,
                "od_1": od_1,
                "pd": HO_dn_prior,
                "pd_0": HO_dn_prior_0 if HO_dn_prior_0 is not None else HO_dn_prior,
                "pd_1": HO_dn_prior_1 if HO_dn_prior_1 is not None else HO_dn_prior,
            }
        return out


def safe_yaqa_select_lo_torch(
    H_o_even_emp: Any | None,
    H_o_odd_emp: Any | None,
    n_even: int,
    n_odd: int,
    H_o_prior: Any,
    svh: Any,
    S_mod: Any | None = None,
    tau: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    min_fold_tok: int = 16,
    H_o_prior_0: Any | None = None,
    H_o_prior_1: Any | None = None,
    svh_0: Any | None = None,
    svh_1: Any | None = None,
    *,
    use_exact_fwht: bool = False,
) -> tuple[Any, float, float]:
    """LeanQuant Theorem 6 2-fold CV identity-shrinkage guard (exact FP64 reference path)."""
    torch = require_torch()

    hessian._check_cuda_tf32_off(H_o_prior, H_o_even_emp, H_o_odd_emp)
    if S_mod is None:
        rot_fn = hessian.rotate_h_exact if use_exact_fwht else hessian.rotate_h
    else:
        rot_fn = S_mod.rotate_h
    d = int(H_o_prior.shape[0])
    dev = H_o_prior.device
    eye = torch.eye(d, dtype=torch.float64, device=dev)

    if (
        H_o_even_emp is None
        or H_o_odd_emp is None
        or n_even < int(min_fold_tok)
        or n_odd < int(min_fold_tok)
    ):
        return eye, 0.0, 1.0

    p0 = H_o_prior_0 if H_o_prior_0 is not None else H_o_prior
    p1 = H_o_prior_1 if H_o_prior_1 is not None else H_o_prior
    s0 = svh_0 if svh_0 is not None else svh
    s1 = svh_1 if svh_1 is not None else svh

    H_val_1_s0 = rot_fn(H_o_odd_emp.unsqueeze(0), s0.unsqueeze(0))[0]
    tr_1_s0 = float(torch.diagonal(H_val_1_s0).sum().item())
    H_val_0_s1 = rot_fn(H_o_even_emp.unsqueeze(0), s1.unsqueeze(0))[0]
    tr_0_s1 = float(torch.diagonal(H_val_0_s1).sum().item())
    H_val_0_fin = rot_fn(H_o_even_emp.unsqueeze(0), svh.unsqueeze(0))[0]
    H_val_1_fin = rot_fn(H_o_odd_emp.unsqueeze(0), svh.unsqueeze(0))[0]
    tr_0_fin = float(torch.diagonal(H_val_0_fin).sum().item())
    tr_1_fin = float(torch.diagonal(H_val_1_fin).sum().item())
    if tr_1_s0 <= 1e-30 or tr_0_s1 <= 1e-30 or tr_0_fin <= 1e-30 or tr_1_fin <= 1e-30:
        return eye, 0.0, 1.0

    H_tr_0_rot = hessian.nrm_h(
        rot_fn(
            hessian.damped_h(hessian.shrink_h(H_o_even_emp, n_even, p0, tau), damp).unsqueeze(0),
            s0.unsqueeze(0),
        )[0]
    )
    H_tr_1_rot = hessian.nrm_h(
        rot_fn(
            hessian.damped_h(hessian.shrink_h(H_o_odd_emp, n_odd, p1, tau), damp).unsqueeze(0),
            s1.unsqueeze(0),
        )[0]
    )

    H_full_shg = hessian.damped_h(
        hessian.shrink_h(H_o_even_emp + H_o_odd_emp, n_even + n_odd, H_o_prior, tau), damp
    )
    H_full_rot = hessian.nrm_h(rot_fn(H_full_shg.unsqueeze(0), svh.unsqueeze(0))[0])

    best_alpha = 0.0
    best_cv = 1.0
    best_L_fin = eye
    for a in alphas:
        af = float(a)
        if af <= 0.0:
            continue
        A0 = (1.0 - af) * eye + af * H_tr_0_rot
        A1 = (1.0 - af) * eye + af * H_tr_1_rot
        try:
            T0 = hessian.block_ldl_T_from_chol_torch(hessian.chol_spd_torch(A0), B=16)
            T1 = hessian.block_ldl_T_from_chol_torch(hessian.chol_spd_torch(A1), B=16)
        except RuntimeError:
            continue
        r_on_1 = float(((T0 @ H_val_1_s0) * T0).sum().item()) / tr_1_s0
        r_on_0 = float(((T1 @ H_val_0_s1) * T1).sum().item()) / tr_0_s1
        if not (
            math.isfinite(r_on_0)
            and math.isfinite(r_on_1)
            and r_on_0 < 1.0 - 1e-6
            and r_on_1 < 1.0 - 1e-6
        ):
            continue
        A_fin = (1.0 - af) * eye + af * H_full_rot
        try:
            C_fin = hessian.chol_spd_torch(A_fin)
            T_fin = hessian.block_ldl_T_from_chol_torch(C_fin, B=16)
            L_fin = hessian.block_ldl_L_from_chol_torch(C_fin, B=16)
        except RuntimeError:
            continue
        rf_0 = float(((T_fin @ H_val_0_fin) * T_fin).sum().item()) / tr_0_fin
        rf_1 = float(((T_fin @ H_val_1_fin) * T_fin).sum().item()) / tr_1_fin
        if not (
            math.isfinite(rf_0) and math.isfinite(rf_1) and rf_0 < 1.0 - 1e-6 and rf_1 < 1.0 - 1e-6
        ):
            continue
        cv_r = 0.5 * (r_on_0 + r_on_1)
        if cv_r < best_cv:
            best_cv = cv_r
            best_alpha = af
            best_L_fin = L_fin

    if best_alpha <= 0.0:
        return eye, 0.0, 1.0
    return best_L_fin, best_alpha, best_cv


def safe_yaqa_select_lo_batched_fast(
    items: list[dict[str, Any]],
    S_mod: Any | None = None,
    *,
    tau: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    min_fold_tok: int = 16,
    tie_abs: float = SAFE_YAQA_TIE_ABS,
    sy_final_fp32: bool | None = None,
) -> tuple[list[tuple[Any, float, float]], dict[str, int]]:
    """Batched FP32-screened SafeYAQA selector with exact FP64 fallback on boundary/Cholesky ties."""
    torch = require_torch()

    if items:
        hessian._check_cuda_tf32_off(items[0]["H_o_prior"])
    rot_fn = hessian.rotate_h_exact if S_mod is None else S_mod.rotate_h
    use_final_fp32 = sy_final_fp32_enabled() if sy_final_fp32 is None else bool(sy_final_fp32)

    E = len(items)
    stats = {"fp64_fallback": 0, "chol32_fail": 0, "accepted": 0, "final_fp64": 0}
    out: list[tuple[Any, float, float] | None] = [None] * E
    d = int(items[0]["H_o_prior"].shape[0])
    dev = items[0]["H_o_prior"].device
    eye64 = hessian._eye_like(d, torch.float64, dev)
    thr = 1.0 - 1e-6

    elig: list[int] = []
    for b, it in enumerate(items):
        if (
            it["H_o_even_emp"] is None
            or it["H_o_odd_emp"] is None
            or it["n_even"] < int(min_fold_tok)
            or it["n_odd"] < int(min_fold_tok)
        ):
            out[b] = (eye64, 0.0, 1.0)
        else:
            elig.append(b)
    if not elig:
        return [o for o in out if o is not None], stats

    def _stk(key: str, alt: str | None = None) -> Any:
        ts = [(items[b][key] if items[b][key] is not None else items[b][alt]) for b in elig]  # type: ignore[index]
        if len(ts) > 1 and all(t is ts[0] for t in ts):
            return ts[0]
        return torch.stack(ts, 0)

    Ho_e = _stk("H_o_even_emp")
    Ho_o = _stk("H_o_odd_emp")
    P = _stk("H_o_prior")
    P0 = _stk("H_o_prior_0", "H_o_prior")
    P1 = _stk("H_o_prior_1", "H_o_prior")
    s = _stk("svh")
    s0 = _stk("svh_0", "svh")
    s1 = _stk("svh_1", "svh")
    n_e = torch.tensor([float(items[b]["n_even"]) for b in elig], dtype=torch.float64, device=dev)
    n_o = torch.tensor([float(items[b]["n_odd"]) for b in elig], dtype=torch.float64, device=dev)

    Ho_e32, Ho_o32 = Ho_e.float(), Ho_o.float()
    s32, s0_32, s1_32 = s.float(), s0.float(), s1.float()
    Hv = [rot_fn(Ho_o32, s0_32), rot_fn(Ho_e32, s1_32), rot_fn(Ho_e32, s32), rot_fn(Ho_o32, s32)]
    del Ho_e32, Ho_o32
    tr = torch.stack(
        [
            (torch.diagonal(Ho_o, dim1=-2, dim2=-1) * s0 * s0).sum(-1),
            (torch.diagonal(Ho_e, dim1=-2, dim2=-1) * s1 * s1).sum(-1),
            (torch.diagonal(Ho_e, dim1=-2, dim2=-1) * s * s).sum(-1),
            (torch.diagonal(Ho_o, dim1=-2, dim2=-1) * s * s).sum(-1),
        ],
        1,
    )
    tr_ok = (tr > 1e-30).all(-1)

    def _nrm32(X32: Any) -> Any:
        md = torch.diagonal(X32, dim1=-2, dim2=-1).double().mean(-1).clamp(min=1e-300)
        return X32 * (1.0 / md).float()[..., None, None]

    H_tr0 = _nrm32(
        rot_fn(hessian.damped_h(hessian.shrink_h_batched(Ho_e, n_e, P0, tau), damp).float(), s0_32)
    )
    H_tr1 = _nrm32(
        rot_fn(hessian.damped_h(hessian.shrink_h_batched(Ho_o, n_o, P1, tau), damp).float(), s1_32)
    )
    H_full = hessian.nrm_h(
        rot_fn(hessian.damped_h(hessian.shrink_h_batched(Ho_e + Ho_o, n_e + n_o, P, tau), damp), s)
    )
    del Ho_e, Ho_o, P, P0, P1
    eye32 = hessian._eye_like(d, torch.float32, dev)
    pos_alphas = [float(a) for a in alphas if float(a) > 0.0]
    ratios = torch.empty((len(elig), len(pos_alphas), 4), dtype=torch.float64, device=dev)
    chol_bad = torch.zeros((len(elig),), dtype=torch.bool, device=dev)

    def _ratio(T: Any, Hval: Any, trv: Any) -> Any:
        return (torch.bmm(T, Hval).double() * T.double()).sum((-1, -2)) / trv

    for ai, af in enumerate(pos_alphas):
        T_list = []
        for Hs in (H_tr0, H_tr1, H_full):
            A = ((1.0 - af) * (eye32 if Hs.dtype == torch.float32 else eye64) + af * Hs).float()
            A = 0.5 * (A + A.transpose(-1, -2))
            Cc, info = hessian.chol_ex(A)
            chol_bad |= info != 0
            T_list.append(hessian.block_T_from_chol_batched(Cc, 16))
            del A, Cc
        T0, T1, Tf = T_list
        ratios[:, ai, 0] = _ratio(T0, Hv[0], tr[:, 0])
        ratios[:, ai, 1] = _ratio(T1, Hv[1], tr[:, 1])
        ratios[:, ai, 2] = _ratio(Tf, Hv[2], tr[:, 2])
        ratios[:, ai, 3] = _ratio(Tf, Hv[3], tr[:, 3])
        del T_list, T0, T1, Tf
    del Hv

    R = ratios.cpu().numpy()
    trok = tr_ok.cpu().tolist()
    cbad = chol_bad.cpu().tolist()
    chosen: list[tuple[int, float, float]] = []
    fb_pos: list[int] = []
    for p, b in enumerate(elig):
        if not trok[p]:
            out[b] = (eye64, 0.0, 1.0)
            continue
        if cbad[p]:
            stats["chol32_fail"] += 1
            fb_pos.append(p)
            continue
        r = R[p]
        if not np.isfinite(r).all() or bool((np.abs(r - thr) < tie_abs).any()):
            fb_pos.append(p)
            continue
        best_a, best_cv = 0.0, 1.0
        cvs = [1.0]
        for ai, af in enumerate(pos_alphas):
            r_on_1, r_on_0, rf_0, rf_1 = (float(x) for x in r[ai])
            if not (r_on_0 < thr and r_on_1 < thr):
                continue
            if not (rf_0 < thr and rf_1 < thr):
                continue
            cv_r = 0.5 * (r_on_0 + r_on_1)
            cvs.append(cv_r)
            if cv_r < best_cv:
                best_cv, best_a = cv_r, af
        cs = sorted(cvs)
        if len(cs) >= 2 and (cs[1] - cs[0]) < tie_abs:
            fb_pos.append(p)
            continue
        if best_a <= 0.0:
            out[b] = (eye64, 0.0, 1.0)
        else:
            chosen.append((p, best_a, best_cv))

    if chosen:
        pos = torch.tensor([c[0] for c in chosen], dtype=torch.long, device=dev)
        al = torch.tensor([c[1] for c in chosen], dtype=torch.float64, device=dev)[:, None, None]
        A_fin = (1.0 - al) * eye64 + al * H_full[pos]
        if use_final_fp32:
            A32 = A_fin.float()
            C_fin, info_f = hessian.chol_ex(0.5 * (A32 + A32.transpose(-1, -2)))
            del A32
            L_fin = hessian.block_L_from_chol_batched(C_fin, 16).double()
            for j in torch.nonzero(info_f != 0).flatten().tolist():
                stats["final_fp64"] += 1
                C64 = hessian.chol_spd_torch(0.5 * (A_fin[j] + A_fin[j].T))
                L_fin[j] = hessian.block_L_from_chol_batched(C64.unsqueeze(0), 16)[0]
        else:
            C_fin, _ = hessian.chol_spd_batched(A_fin)
            L_fin = hessian.block_L_from_chol_batched(C_fin, 16)
        for j, (p, af, cv) in enumerate(chosen):
            out[elig[p]] = (L_fin[j], af, cv)
            stats["accepted"] += 1
        del A_fin, C_fin, L_fin

    for p in fb_pos:
        b = elig[p]
        it = items[b]
        stats["fp64_fallback"] += 1
        L_o, a_b, cv_b = safe_yaqa_select_lo_torch(
            it["H_o_even_emp"],
            it["H_o_odd_emp"],
            it["n_even"],
            it["n_odd"],
            it["H_o_prior"],
            it["svh"],
            S_mod,
            tau=tau,
            damp=damp,
            alphas=alphas,
            min_fold_tok=min_fold_tok,
            H_o_prior_0=it["H_o_prior_0"],
            H_o_prior_1=it["H_o_prior_1"],
            svh_0=it["svh_0"],
            svh_1=it["svh_1"],
            use_exact_fwht=(S_mod is None),
        )
        if a_b > 0.0:
            stats["accepted"] += 1
        out[b] = (L_o, a_b, cv_b)
    return [o for o in out if o is not None], stats


def compute_output_hessian(
    fisher_layer: dict[str, Any],
    wgu_e: Any,
    wdn_e: Any,
    *,
    expert_idx: int,
    xp_f: Any,
    gp_f: Any,
    ho_dn_prior: Any,
    tau: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    acc_chunk: int = 8192,
    return_cv_splits: bool = True,
    seq_len: int = 511,
    xp_f0: Any | None = None,
    gp_f0: Any | None = None,
    ho_dn_prior_0: Any | None = None,
    xp_f1: Any | None = None,
    gp_f1: Any | None = None,
    ho_dn_prior_1: Any | None = None,
    fp32_gram: bool = False,
) -> dict[str, Any]:
    """High-level wrapper over `expert_h_out_fisher_q4` using a `load_layer_fisher` dict."""
    return expert_h_out_fisher_q4(
        fisher_layer["mm"],
        fisher_layer["g"],
        fisher_layer["r_idx"][int(expert_idx)],
        fisher_layer["r_w"][int(expert_idx)],
        wgu_e,
        wdn_e,
        xp_f,
        gp_f,
        ho_dn_prior,
        tau=float(tau),
        damp=float(damp),
        acc_chunk=int(acc_chunk),
        return_cv_splits=bool(return_cv_splits),
        seq_len=int(seq_len),
        Xp_f0=xp_f0,
        Gp_f0=gp_f0,
        HO_dn_prior_0=ho_dn_prior_0,
        Xp_f1=xp_f1,
        Gp_f1=gp_f1,
        HO_dn_prior_1=ho_dn_prior_1,
        fp32_gram=bool(fp32_gram),
    )


def select_output_ldl(
    h_out_data: dict[str, Any],
    svh: Any,
    *,
    proj: str = "d",
    safe_cv: bool = True,
    impl: str = "fast",
    tau: float = hessian.DEFAULT_TAU_SHG,
    damp: float = hessian.DEFAULT_DAMP,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    min_fold_tok: int = 16,
    svh_0: Any | None = None,
    svh_1: Any | None = None,
    S_mod: Any | None = None,
) -> YaqaResult:
    """High-level output LDL selector (`safe_cv=True` SafeYAQA ref/fast, or `safe_cv=False` unguarded YAQA)."""
    if proj not in ("g", "u", "d"):
        raise ValueError(f"proj must be 'g', 'u', or 'd', got {proj!r}")
    if impl not in ("fast", "ref"):
        raise ValueError(f"impl must be 'fast' or 'ref', got {impl!r}")
    if not safe_cv:
        if S_mod is None:
            rot_fn = hessian.rotate_h_exact if impl == "fast" else hessian.rotate_h
        else:
            rot_fn = S_mod.rotate_h
        ho_rot = rot_fn(h_out_data[f"HO_{proj}"].unsqueeze(0), svh.unsqueeze(0))
        l_out = hessian.ldl16_batched_fp64(ho_rot, fp32_chol=False)[0]
        return YaqaResult(l_out=l_out, alpha=1.0, cv_ratio=float("nan"), safe_cv=False)

    cv = h_out_data["cv"]
    if impl == "fast":
        item = {
            "H_o_even_emp": cv[f"o{proj}_0"],
            "H_o_odd_emp": cv[f"o{proj}_1"],
            "n_even": cv["n_f0"],
            "n_odd": cv["n_f1"],
            "H_o_prior": cv[f"p{proj}"],
            "svh": svh,
            "H_o_prior_0": cv[f"p{proj}_0"],
            "H_o_prior_1": cv[f"p{proj}_1"],
            "svh_0": svh_0,
            "svh_1": svh_1,
        }
        res_list, _ = safe_yaqa_select_lo_batched_fast(
            [item],
            S_mod=S_mod,
            tau=float(tau),
            damp=float(damp),
            alphas=alphas,
            min_fold_tok=int(min_fold_tok),
        )
        l_out, alpha, cv_r = res_list[0]
        return YaqaResult(l_out=l_out, alpha=float(alpha), cv_ratio=float(cv_r), safe_cv=True)

    l_out, alpha, cv_r = safe_yaqa_select_lo_torch(
        cv[f"o{proj}_0"],
        cv[f"o{proj}_1"],
        cv["n_f0"],
        cv["n_f1"],
        cv[f"p{proj}"],
        svh,
        S_mod=S_mod,
        tau=float(tau),
        damp=float(damp),
        alphas=alphas,
        min_fold_tok=int(min_fold_tok),
        H_o_prior_0=cv[f"p{proj}_0"],
        H_o_prior_1=cv[f"p{proj}_1"],
        svh_0=svh_0,
        svh_1=svh_1,
    )
    return YaqaResult(l_out=l_out, alpha=float(alpha), cv_ratio=float(cv_r), safe_cv=True)
