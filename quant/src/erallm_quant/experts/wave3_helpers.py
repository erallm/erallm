"""Fisher-prior builders, empirical Gram matrices, LDL selection, and rate quantization helpers preserving exact FP evaluation order."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from erallm_quant import hessian, hin, trellis, yaqa
from erallm_quant._deps import require_torch, require_torch_nn_functional


def _build_fisher_priors(
    fisher_layer: dict[str, Any] | None,
    layer_idx: int,
    d_hid: int,
    dev_t: Any,
    *,
    yaqa_fisher: bool,
    safe_yaqa: bool,
    fast: bool,
    fisher_seq_len: int = 511,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Build full and optional even/odd CV-fold Fisher prior samples and `HO_dn_prior` grams."""
    torch = require_torch()

    Xp_f = Gp_f = HO_dn_prior = None
    Xp_f0 = Gp_f0 = HO_dn_prior_0 = None
    Xp_f1 = Gp_f1 = HO_dn_prior_1 = None
    if fisher_layer is None:
        return Xp_f, Gp_f, HO_dn_prior, Xp_f0, Gp_f0, HO_dn_prior_0, Xp_f1, Gp_f1, HO_dn_prior_1

    mm_f = fisher_layer["mm"]
    g_f = fisher_layer["g"]
    n_ftot = int(mm_f.shape[0])
    n_fp = min(int(hessian.N_PRIOR_TOK), n_ftot)
    sel_fp = np.sort(
        np.random.default_rng(999 + int(layer_idx)).choice(n_ftot, n_fp, replace=False)
    )
    Xp_f = mm_f[torch.from_numpy(sel_fp)].to(dev_t)
    Gp_f = g_f[torch.from_numpy(sel_fp)].to(dev_t)
    HO_dn_prior = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev_t)
    want_fold_priors = bool(yaqa_fisher) and bool(safe_yaqa)
    if want_fold_priors:
        all_idx = np.arange(n_ftot, dtype=np.int64)
        ev_all = all_idx[((all_idx // fisher_seq_len) & 1) == 0]
        od_all = all_idx[((all_idx // fisher_seq_len) & 1) == 1]
        if ev_all.size > 0 and od_all.size > 0:
            n_fp0 = min(int(hessian.N_PRIOR_TOK), int(ev_all.size))
            n_fp1 = min(int(hessian.N_PRIOR_TOK), int(od_all.size))
            sel_fp0 = np.sort(
                np.random.default_rng(1999 + int(layer_idx)).choice(ev_all, n_fp0, replace=False)
            )
            sel_fp1 = np.sort(
                np.random.default_rng(2999 + int(layer_idx)).choice(od_all, n_fp1, replace=False)
            )
            Xp_f0 = mm_f[torch.from_numpy(sel_fp0)].to(dev_t)
            Gp_f0 = g_f[torch.from_numpy(sel_fp0)].to(dev_t)
            Xp_f1 = mm_f[torch.from_numpy(sel_fp1)].to(dev_t)
            Gp_f1 = g_f[torch.from_numpy(sel_fp1)].to(dev_t)
            HO_dn_prior_0 = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev_t)
            HO_dn_prior_1 = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev_t)
            n_g0 = n_g1 = 0
            for i0 in range(0, n_ftot, 8192):
                i1 = min(i0 + 8192, n_ftot)
                G_blk = g_f[i0:i1].to(dev_t, dtype=torch.float32).double()
                ev_sl = ((np.arange(i0, i1, dtype=np.int64) // fisher_seq_len) & 1) == 0
                ev_t = torch.from_numpy(ev_sl).to(dev_t)
                od_t = ~ev_t
                c0 = int(ev_sl.sum())
                c1 = (i1 - i0) - c0
                if c0 > 0:
                    G0 = G_blk[ev_t]
                    if fast:
                        hessian.gram32_acc_(HO_dn_prior_0, G0.float())
                    else:
                        HO_dn_prior_0.addmm_(G0.T, G0)
                    n_g0 += c0
                    del G0
                if c1 > 0:
                    G1 = G_blk[od_t]
                    if fast:
                        hessian.gram32_acc_(HO_dn_prior_1, G1.float())
                    else:
                        HO_dn_prior_1.addmm_(G1.T, G1)
                    n_g1 += c1
                    del G1
                del G_blk, ev_t, od_t
            HO_dn_prior = (HO_dn_prior_0 + HO_dn_prior_1) / max(float(n_ftot), 1.0)
            HO_dn_prior_0 /= max(float(n_g0), 1.0)
            HO_dn_prior_1 /= max(float(n_g1), 1.0)
        else:
            want_fold_priors = False
    if not want_fold_priors:
        for i0 in range(0, n_ftot, 8192):
            G_blk = g_f[i0 : i0 + 8192].to(dev_t, dtype=torch.float32).double()
            if fast:
                hessian.gram32_acc_(HO_dn_prior, G_blk.float())
            else:
                HO_dn_prior.addmm_(G_blk.T, G_blk)
            del G_blk
        HO_dn_prior /= max(float(n_ftot), 1.0)

    return Xp_f, Gp_f, HO_dn_prior, Xp_f0, Gp_f0, HO_dn_prior_0, Xp_f1, Gp_f1, HO_dn_prior_1


def _compute_emp_gram_gu(
    mm_q: Any,
    idx_e: np.ndarray,
    wts_e: np.ndarray,
    d_hid: int,
    dev_t: Any,
    fast: bool,
    acc_chunk: int = 16384,
) -> Any | None:
    torch = require_torch()

    n_e = int(idx_e.size)
    if n_e <= 0:
        return None
    H_e = torch.zeros((d_hid, d_hid), dtype=torch.float64, device=dev_t)
    for c0 in range(0, n_e, acc_chunk):
        c1 = min(c0 + acc_chunk, n_e)
        X = mm_q[torch.from_numpy(idx_e[c0:c1])].to(dev_t, dtype=torch.float32).double()
        p2 = torch.from_numpy(wts_e[c0:c1]).to(dev_t, dtype=torch.float32).square().double()
        hessian._wgram_acc_(H_e, X, p2, fast)
        del X, p2
    return H_e


def _compute_emp_and_prior_dn(
    mm_q: Any,
    X_prior: Any,
    idx_e: np.ndarray,
    wts_e: np.ndarray,
    Wgu_use: Any,
    d_inter: int,
    dev_t: Any,
    fast: bool,
    acc_chunk: int = 16384,
) -> tuple[Any | None, Any]:
    torch = require_torch()
    F = require_torch_nn_functional()

    assert X_prior is not None
    gu_p = (X_prior.to(Wgu_use.dtype) @ Wgu_use.T).float()
    mp = (F.silu(gu_p[:, :d_inter]) * gu_p[:, d_inter:]).double()
    if fast:
        Hp_d = hessian.gram32_acc_(
            torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev_t), mp.float()
        )
        Hp_d = Hp_d / max(float(mp.shape[0]), 1.0)
    else:
        Hp_d = (mp.T @ mp) / max(float(mp.shape[0]), 1.0)
    del gu_p, mp
    n_e = int(idx_e.size)
    if n_e <= 0:
        return None, Hp_d
    H_e = torch.zeros((d_inter, d_inter), dtype=torch.float64, device=dev_t)
    for c0 in range(0, n_e, acc_chunk):
        c1 = min(c0 + acc_chunk, n_e)
        X = mm_q[torch.from_numpy(idx_e[c0:c1])].to(dev_t, dtype=Wgu_use.dtype)
        gu = (X @ Wgu_use.T).float()
        md = (F.silu(gu[:, :d_inter]) * gu[:, d_inter:]).double()
        p2 = torch.from_numpy(wts_e[c0:c1]).to(dev_t, dtype=torch.float32).square().double()
        hessian._wgram_acc_(H_e, md, p2, fast)
        del X, gu, md, p2
    return H_e, Hp_d


def _fast_polish_batch(
    W_enk: Any,
    Q_raw: Any,
    suh_use: Any,
    svh_use: Any,
    h_list: list[Any | None],
    f_b: Any | None,
    nm: str,
    *,
    hr_fn: Callable[..., Any],
    hc_fn: Callable[..., Any],
    polish_lam_v: float,
    polish_lam_u: float,
    fast_stats: dict[str, int],
    polish_total: dict[str, int],
    polish_ratio_sum: dict[str, float],
    polish_accepted: dict[str, int],
) -> None:
    torch = require_torch()

    bi = [b for b in range(len(h_list)) if h_list[b] is not None]
    if not bi:
        return
    su_n, sv_n, infos, st = trellis.polish_stq_scales_batched_fast(
        W_enk[bi],
        Q_raw[bi],
        suh_use[bi],
        svh_use[bi],
        torch.stack([h_list[b] for b in bi], 0),
        hr_fn,
        hc_fn,
        out_fisher=(f_b[bi] if f_b is not None else None),
        lam_v=polish_lam_v,
        lam_u=polish_lam_u,
    )
    suh_use[bi] = su_n
    svh_use[bi] = sv_n
    fast_stats["polish_row_ties"] += st["row_ties"]
    fast_stats["polish_cand_ties"] += st["cand_ties"]
    fast_stats["polish_solve_fallback"] += st["solve_fallback"]
    fast_stats["polish_mid_ties"] += st["mid_ties"]
    fast_stats["polish_ref_escalate"] += st["ref_escalate"]
    for pinfo in infos:
        polish_total[nm] += 1
        polish_ratio_sum[nm] += float(pinfo["h_risk_ratio"])
        if pinfo["accepted"] != "none":
            polish_accepted[nm] += 1


def _select_output_ldl_batch(
    nm: str,
    E: int,
    Wt: Any,
    reg: dict[str, Any],
    ho_list: list[dict[str, Any]] | None,
    *,
    yaqa_fisher: bool,
    safe_yaqa: bool,
    cs_svh: bool,
    cs_eps: float,
    cs_mode: str,
    cs_max_block_rms: float,
    tau_shg: float,
    fast: bool,
    use_exact_fwht: bool,
    rot_fn: Callable[..., Any],
    fast_stats: dict[str, int],
    safe_yaqa_alpha_sum: dict[str, float],
    safe_yaqa_accepted: dict[str, int],
) -> Any | None:
    """Compute output-side LDL batch `Ln` for projection `nm` in {'g', 'u', 'd'} (exact FP order)."""
    torch = require_torch()

    if not (yaqa_fisher and ho_list is not None):
        return None
    if safe_yaqa:
        ln_list: list[Any] = []
        col_rms_all = Wt.square().mean(1).sqrt() if cs_svh else None
        for b in range(E):
            cv = ho_list[b]["cv"]
            svh_f0 = svh_f1 = None
            if (
                cs_svh
                and col_rms_all is not None
                and cv[f"o{nm}_0"] is not None
                and cv[f"o{nm}_1"] is not None
            ):
                sgn_b = torch.where(reg["svh"][b] >= 0.0, 1.0, -1.0)
                d_f0 = torch.diagonal(
                    hessian.shrink_h(cv[f"o{nm}_0"], cv["n_f0"], cv[f"p{nm}_0"], tau_shg)
                ).clamp(min=0.0)
                d_f1 = torch.diagonal(
                    hessian.shrink_h(cv[f"o{nm}_1"], cv["n_f1"], cv[f"p{nm}_1"], tau_shg)
                ).clamp(min=0.0)
                osc0, _ = trellis.compute_cs_svh_scales_torch(
                    col_rms_all[b : b + 1],
                    d_f0.unsqueeze(0),
                    eps=cs_eps,
                    preserve_rms_mean=False,
                    max_ratio_guard=1.0,
                    mode=cs_mode,
                    max_block_rms=cs_max_block_rms,
                )
                osc1, _ = trellis.compute_cs_svh_scales_torch(
                    col_rms_all[b : b + 1],
                    d_f1.unsqueeze(0),
                    eps=cs_eps,
                    preserve_rms_mean=False,
                    max_ratio_guard=1.0,
                    mode=cs_mode,
                    max_block_rms=cs_max_block_rms,
                )
                svh_f0 = (sgn_b * osc0[0]).half().double()
                svh_f1 = (sgn_b * osc1[0]).half().double()
            if fast:
                ln_list.append(
                    {
                        "H_o_even_emp": cv[f"o{nm}_0"],
                        "H_o_odd_emp": cv[f"o{nm}_1"],
                        "n_even": cv["n_f0"],
                        "n_odd": cv["n_f1"],
                        "H_o_prior": cv[f"p{nm}"],
                        "svh": reg["svh"][b],
                        "H_o_prior_0": cv[f"p{nm}_0"],
                        "H_o_prior_1": cv[f"p{nm}_1"],
                        "svh_0": svh_f0,
                        "svh_1": svh_f1,
                    }
                )
                continue
            L_o_b, a_b, _ = yaqa.safe_yaqa_select_lo_torch(
                cv[f"o{nm}_0"],
                cv[f"o{nm}_1"],
                cv["n_f0"],
                cv["n_f1"],
                cv[f"p{nm}"],
                reg["svh"][b],
                None,
                tau=tau_shg,
                damp=0.01,
                H_o_prior_0=cv[f"p{nm}_0"],
                H_o_prior_1=cv[f"p{nm}_1"],
                svh_0=svh_f0,
                svh_1=svh_f1,
                use_exact_fwht=use_exact_fwht,
            )
            ln_list.append(L_o_b)
            safe_yaqa_alpha_sum[nm] += float(a_b)
            if a_b > 0.0:
                safe_yaqa_accepted[nm] += 1
        if fast:
            sy_out, sy_st = yaqa.safe_yaqa_select_lo_batched_fast(
                ln_list, None, tau=tau_shg, damp=0.01
            )
            fast_stats["safe_yaqa_fp64_fallback"] += sy_st["fp64_fallback"]
            fast_stats["safe_yaqa_chol32_fail"] += sy_st["chol32_fail"]
            fast_stats["safe_yaqa_final_fp64"] += sy_st.get("final_fp64", 0)
            ln_list = []
            for L_o_b, a_b, _ in sy_out:
                ln_list.append(L_o_b)
                safe_yaqa_alpha_sum[nm] += float(a_b)
                if a_b > 0.0:
                    safe_yaqa_accepted[nm] += 1
            del sy_out
        Ln_batch = torch.stack(ln_list, dim=0)
        del ln_list, col_rms_all
        return Ln_batch
    HO_b = torch.stack([ho[f"HO_{nm}"] for ho in ho_list], dim=0)
    HO_rot = rot_fn(HO_b, reg["svh"])
    Ln_batch, _ = hessian.ldl16(HO_rot)
    del HO_b, HO_rot
    return Ln_batch


def _quantize_projection_rates(
    *,
    nm: str,
    chunk_e: Sequence[int],
    E: int,
    n_tiles: int,
    rates: tuple[int, ...],
    Wt: Any,
    reg: dict[str, Any],
    Ln_batch: Any | None,
    eye_in: Any,
    quants_w15: dict[int, Any],
    r_idx: list[np.ndarray],
    use_w64_b: list[bool],
    use_loost_b: list[bool],
    h_in_list: list[Any],
    loost_data_list: list[dict[str, Any] | None],
    w64_data_list: list[dict[str, Any] | None],
    polish_f_batch: Any | None,
    Hp_shared: Any | None,
    sub_key: str,
    loost_emp_key: str,
    loost_x_key: str,
    tau_shg: float,
    w64_taus: tuple[float, ...],
    yaqa_fisher: bool,
    polish_scales: bool,
    polish_lam_v: float,
    polish_lam_u: float,
    fast: bool,
    use_exact_fwht: bool,
    hc_fn: Callable[..., Any],
    hr_fn: Callable[..., Any],
    rot_fn: Callable[..., Any],
    fast_stats: dict[str, int],
    polish_total: dict[str, int],
    polish_ratio_sum: dict[str, float],
    polish_accepted: dict[str, int],
    suh_store: dict[tuple[str, int], np.ndarray],
    svh_store: dict[tuple[str, int], np.ndarray],
    words_l: dict[tuple[str, int], np.ndarray],
    write_u16_fn: Callable[[int, np.ndarray], None],
) -> None:
    """Quantize one projection (`g`, `u`, or `d`) across all rates in `rates` (exact FP order)."""
    torch = require_torch()

    w64_cache: list[list[tuple[Any, Any, Any]]] = [[] for _ in range(E)]
    h_polish: list[Any | None] = [None] * E
    for b in range(E):
        if not use_w64_b[b]:
            if not use_loost_b[b]:
                h_polish[b] = h_in_list[b]
            else:
                ld = loost_data_list[b]
                assert ld is not None
                hp_b = Hp_shared if Hp_shared is not None else ld["Hp_dn"]
                assert hp_b is not None
                h_polish[b] = hessian.damped_h(
                    hessian.shrink_h(ld[loost_emp_key], int(r_idx[chunk_e[b]].size), hp_b, tau_shg),
                    0.01,
                )

    for k in rates:
        nw = trellis.NW_BY_K[k]
        qz = quants_w15[nw]
        fz = trellis.finalize_su(
            reg, trellis.gscale(reg["inner"], qz), qz, use_exact_fwht=use_exact_fwht
        )
        tgt_f = fz["target"].float()

        Lk_list: list[Any] = []
        h_pol_k: list[Any | None] = list(h_polish)
        for b in range(E):
            if use_w64_b[b]:
                wd = w64_data_list[b]
                assert wd is not None
                hp_b = Hp_shared if Hp_shared is not None else wd["Hp_dn"]
                assert hp_b is not None
                suh_b = fz["suh"][b]
                su_dir = suh_b / suh_b.abs().mean().clamp(min=1e-30)
                hit = None
                for prev_dir, prev_L, prev_Hp in w64_cache[b]:
                    rel_diff = (
                        ((su_dir - prev_dir).abs() / prev_dir.abs().clamp(min=1e-12)).max().item()
                    )
                    if float(rel_diff) <= 1.5e-3:
                        hit = (prev_L, prev_Hp)
                        break
                if hit is not None:
                    L_pb_b, H_pb_b = hit
                else:
                    sub_t = wd[sub_key]
                    X_rot_b = hc_fn(sub_t * suh_b[None, :]) if sub_t.shape[0] > 0 else sub_t
                    Hp_rot_b = rot_fn(hp_b.unsqueeze(0), suh_b.unsqueeze(0))[0]
                    H_emp_rot_b = (
                        rot_fn(wd["H_emp_full"].unsqueeze(0), suh_b.unsqueeze(0))[0]
                        if (wd["H_emp_full"] is not None and wd["n_e"] > int(sub_t.shape[0]))
                        else None
                    )
                    w64_fn = (
                        hin.compute_w64_pbunion_L_fast if fast else hin.compute_w64_pbunion_L_torch
                    )
                    _, L_pb_b, _, best_tau_b = w64_fn(
                        X_rot_b,
                        wd["w2_sub"],
                        Hp_rot_b,
                        wd["wid_sub"],
                        taus=w64_taus,
                        B=16,
                        damp=0.01,
                        H_emp_full_rot=H_emp_rot_b,
                        n_full=wd["n_e"],
                        wsum_full_raw=wd["wsum_full_raw"],
                    )
                    del X_rot_b, Hp_rot_b, H_emp_rot_b
                    if math.isinf(best_tau_b) or wd["H_emp_full"] is None:
                        H_pb_b = hessian.damped_h(hessian.nrm_h(hp_b), 0.01)
                    else:
                        H_pb_b = hessian.damped_h(
                            hessian.shrink_h(wd["H_emp_full"], wd["n_e"], hp_b, best_tau_b), 0.01
                        )
                    w64_cache[b].append((su_dir, L_pb_b, H_pb_b))
                Lk_list.append(L_pb_b)
                h_pol_k[b] = H_pb_b
            elif use_loost_b[b]:
                ld = loost_data_list[b]
                assert ld is not None
                hp_b = Hp_shared if Hp_shared is not None else ld["Hp_dn"]
                assert hp_b is not None
                L_b, _ = hin.compute_loost_L(
                    ld[loost_emp_key],
                    ld[loost_x_key],
                    ld["w_loo"],
                    ld["wsum"],
                    hp_b,
                    fz["suh"][b],
                    None,
                    use_exact_fwht=use_exact_fwht,
                )
                Lk_list.append(L_b)
            elif fast:
                Lk_list.append(None)
            else:
                H_rot_b = rot_fn(h_in_list[b].unsqueeze(0), fz["suh"][b : b + 1])
                L_b, _ = hessian.ldl16(H_rot_b)
                Lk_list.append(L_b[0])
        if fast and any(x is None for x in Lk_list):
            hb_idx = [b for b in range(E) if Lk_list[b] is None]
            H_rot_hb = rot_fn(torch.stack([h_in_list[b] for b in hb_idx], 0), fz["suh"][hb_idx])
            L_hb = hessian.ldl16_batched_fp64(H_rot_hb, fp32_chol=hessian.ldl16_fp32_enabled())
            for j_idx, b in enumerate(hb_idx):
                Lk_list[b] = L_hb[j_idx]
            del H_rot_hb, L_hb
        Lk_full = torch.stack(Lk_list, dim=0)
        del Lk_list

        if yaqa_fisher and Ln_batch is not None:
            r_q = trellis.ldlq2_16(tgt_f, Lk_full.float(), Ln_batch.float(), qz)
        else:
            r_q = trellis.ldlq16(tgt_f, (Lk_full - eye_in).float(), qz)
        del Lk_full

        suh_use = fz["suh"].clone()
        svh_use = fz["svh"].clone()
        if polish_scales and fast:
            _fast_polish_batch(
                Wt.transpose(1, 2),
                r_q["Q"],
                suh_use,
                svh_use,
                h_pol_k,
                polish_f_batch,
                nm,
                hr_fn=hr_fn,
                hc_fn=hc_fn,
                polish_lam_v=polish_lam_v,
                polish_lam_u=polish_lam_u,
                fast_stats=fast_stats,
                polish_total=polish_total,
                polish_ratio_sum=polish_ratio_sum,
                polish_accepted=polish_accepted,
            )
        elif polish_scales:
            for b in range(E):
                H_pb = h_pol_k[b]
                if H_pb is None:
                    continue
                su_n, sv_n, pinfo = trellis.polish_stq_scales_post_viterbi_torch(
                    Wt[b].T,
                    r_q["Q"][b],
                    suh_use[b],
                    svh_use[b],
                    H_pb,
                    hr_fn,
                    hc_fn,
                    out_fisher=(polish_f_batch[b] if polish_f_batch is not None else None),
                    lam_v=polish_lam_v,
                    lam_u=polish_lam_u,
                )
                suh_use[b] = su_n
                svh_use[b] = sv_n
                polish_total[nm] += 1
                polish_ratio_sum[nm] += float(pinfo["h_risk_ratio"])
                if pinfo["accepted"] != "none":
                    polish_accepted[nm] += 1

        dst_idx = np.asarray(chunk_e, dtype=np.intp)
        suh_store[(nm, k)][dst_idx] = suh_use.half().cpu().numpy()
        svh_store[(nm, k)][dst_idx] = svh_use.half().cpu().numpy()
        words_l[(nm, k)][dst_idx] = trellis.pack_words_gpu(
            r_q["states"].reshape(E, n_tiles, 256), nw
        )
        Wq = trellis.reconstruct(
            r_q["Q"], suh_use, svh_use, use_exact_fwht=use_exact_fwht
        ).transpose(1, 2)
        u16 = Wq.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        write_u16_fn(k, u16)
        del r_q, Wq, u16, fz, tgt_f, suh_use, svh_use, h_pol_k
    del w64_cache, h_polish
