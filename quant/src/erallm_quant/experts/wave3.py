"""Per-layer Wave-3 expert quantizer (`quantize_layer_experts_wave3`)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from erallm_quant import capture, hessian, hin, trellis, yaqa
from erallm_quant._deps import require_torch, require_torch_nn_functional

from .comp_pack import (
    accumulate_comp_grams_dn,
    accumulate_comp_grams_gu,
    compensation_alpha,
    compute_compensated_target_from_grams,
)
from .wave3_helpers import (
    _build_fisher_priors,
    _compute_emp_and_prior_dn,
    _compute_emp_gram_gu,
    _quantize_projection_rates,
    _select_output_ldl_batch,
)


def quantize_layer_experts_wave3(
    layer_idx: int,
    Wgu: Any,
    Wdn: Any,
    mm_q: Any,
    r_idx: list[np.ndarray],
    r_w: list[np.ndarray],
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
    quants_w15: dict[int, Any],
    dev: Any,
    *,
    h_in_mode: str = "shg",
    loost_cold_thresh: int = 4096,
    loost_max_tok: int = 2048,
    tau_shg: float = hessian.DEFAULT_TAU_SHG,
    yaqa_fisher: bool = False,
    safe_yaqa: bool = True,
    fisher_layer: dict[str, Any] | None = None,
    cs_svh: bool = False,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    polish_scales: bool = True,
    polish_lam_u: float = 0.1,
    polish_lam_v: float = 0.01,
    chain_quant_gu_to_dn: bool = True,
    w64_taus: tuple[float, ...] = hin.W64_DEFAULT_TAUS,
    mm_bf16: Any | None = None,
    comp_alpha_max: float = 0.0,
    comp_min_mult: float = 1.0,
    comp_full_mult: float = 4.0,
    e_chunk: int = 16,
    expert_indices: Sequence[int] | None = None,
    ref_k_gu: int | None = None,
    words_l: dict[tuple[str, int], np.ndarray] | None = None,
    suh_store: dict[tuple[str, int], np.ndarray] | None = None,
    svh_store: dict[tuple[str, int], np.ndarray] | None = None,
    gu_mm: dict[int, np.ndarray] | None = None,
    dn_mm: dict[int, np.ndarray] | None = None,
    impl: str = "ref",
) -> dict[str, Any]:
    """Unified Wave-3 expert quantizer for one layer across all requested `(gu, dn)` rates.

    Reuses `erallm_quant.{hessian,hin,yaqa,trellis,capture}` in-process (in-process).
    """
    torch = require_torch()
    F = require_torch_nn_functional()

    dev_t = torch.device(dev)
    hessian._check_cuda_tf32_off(dev_t, Wgu, Wdn, mm_q)
    if impl not in ("ref", "fast"):
        raise ValueError(f"invalid impl={impl!r}; expected 'ref' or 'fast'")
    if isinstance(e_chunk, bool) or not isinstance(e_chunk, int) or e_chunk <= 0:
        raise ValueError(f"e_chunk must be a positive int, got {e_chunk!r}")
    fast = impl == "fast"
    use_exact_fwht = bool(fast and dev_t.type == "cuda")
    hc_fn = hessian.had_cols_exact if use_exact_fwht else hessian.had_cols
    hr_fn = hessian.had_rows_exact if use_exact_fwht else hessian.had_rows
    rot_fn = hessian.rotate_h_exact if use_exact_fwht else hessian.rotate_h

    fast_stats: dict[str, int] = {
        "polish_row_ties": 0,
        "polish_cand_ties": 0,
        "polish_solve_fallback": 0,
        "safe_yaqa_fp64_fallback": 0,
        "safe_yaqa_chol32_fail": 0,
        "w64_fp64_redo": 0,
        "polish_mid_ties": 0,
        "polish_ref_escalate": 0,
        "safe_yaqa_final_fp64": 0,
    }
    w64_redo0 = hin.W64_FALLBACK_COUNT[0] if fast else 0
    valid_h_modes = ("ctrl", "shg", "loost_all", "loost_cold", "w64_pbunion", "w64_pbunion_cold")
    if h_in_mode not in valid_h_modes:
        raise ValueError(f"invalid h_in_mode={h_in_mode!r}; expected one of {valid_h_modes}")
    if (yaqa_fisher or cs_svh) and fisher_layer is None:
        raise ValueError("yaqa_fisher or cs_svh requires fisher_layer dict (mm, g, r_idx, r_w)")
    if comp_alpha_max > 0.0 and mm_bf16 is None:
        raise ValueError("comp_alpha_max > 0 requires mm_bf16 (clean BF16 path MoE input)")

    n_exp = int(Wgu.shape[0])
    d_inter = int(Wgu.shape[1]) // 2
    d_hid = int(Wgu.shape[2])
    if d_hid <= 0 or d_inter <= 0 or d_hid % 128 != 0 or d_inter % 128 != 0:
        raise ValueError(
            f"quantize_layer_experts_wave3 requires d_hid, d_inter positive multiples of 128, got ({d_hid}, {d_inter})"
        )
    n_tiles = (d_hid * d_inter) // 256
    g_dims = (d_hid, d_inter)
    d_dims = (d_inter, d_hid)

    if words_l is None:
        words_l = {}
    if suh_store is None:
        suh_store = {}
    if svh_store is None:
        svh_store = {}
    for nm, rates, (kd, nd) in (
        ("g", rates_gu, g_dims),
        ("u", rates_gu, g_dims),
        ("d", rates_dn, d_dims),
    ):
        for k in rates:
            if (nm, k) not in words_l:
                words_l[(nm, k)] = np.empty(
                    (n_exp, n_tiles, trellis.NW_BY_K[k] // 2), dtype=np.uint32
                )
            if (nm, k) not in suh_store:
                suh_store[(nm, k)] = np.empty((n_exp, kd), dtype=np.float16)
            if (nm, k) not in svh_store:
                svh_store[(nm, k)] = np.empty((n_exp, nd), dtype=np.float16)

    if gu_mm is None:
        gu_mm = {}
    for k in rates_gu:
        if k not in gu_mm:
            gu_mm[k] = np.full((n_exp, 2 * d_inter, d_hid), 0x7FC0, dtype=np.uint16)
    if dn_mm is None:
        dn_mm = {}
    for k in rates_dn:
        if k not in dn_mm:
            dn_mm[k] = np.full((n_exp, d_hid, d_inter), 0x7FC0, dtype=np.uint16)

    if expert_indices is None:
        active_experts = list(range(n_exp))
    else:
        seen_e: set[int] = set()
        active_experts = []
        for raw_e in expert_indices:
            if isinstance(raw_e, bool) or not isinstance(raw_e, (int, np.integer)):
                raise ValueError(f"expert_indices contains non-int {raw_e!r}")
            ei = int(raw_e)
            if ei < 0 or ei >= n_exp:
                raise ValueError(f"expert index {ei} out of range [0, {n_exp})")
            if ei in seen_e:
                raise ValueError(f"duplicate expert index {ei} in expert_indices")
            seen_e.add(ei)
            active_experts.append(ei)
        active_experts.sort()

    eff_ref_k_gu: int | None = (
        int(ref_k_gu)
        if ref_k_gu is not None
        else (rates_gu[(len(rates_gu) - 1) // 2] if rates_gu else None)
    )
    if (
        rates_dn
        and (chain_quant_gu_to_dn or comp_alpha_max > 0.0)
        and (eff_ref_k_gu is None or eff_ref_k_gu not in gu_mm)
    ):
        raise ValueError(
            f"rates_dn with chain_quant_gu_to_dn/comp_alpha_max requires gu_mm[{eff_ref_k_gu!r}]"
        )

    eye_hid = torch.eye(d_hid, dtype=torch.float64, device=dev_t)
    eye_inter = torch.eye(d_inter, dtype=torch.float64, device=dev_t)

    if fast and dev_t.type == "cuda":
        if mm_q.device.type != "cuda":
            mm_q = mm_q.to(dev_t)
        if fisher_layer is not None and fisher_layer["mm"].device.type != "cuda":
            fisher_layer = dict(fisher_layer)
            fisher_layer["mm"] = fisher_layer["mm"].to(dev_t)
            fisher_layer["g"] = fisher_layer["g"].to(dev_t)

    need_hp = h_in_mode in ("shg", "loost_all", "loost_cold", "w64_pbunion", "w64_pbunion_cold")
    Hp_gu = hessian.compute_hp_gu_q4(mm_q, dev_t, fp32_gram=fast) if need_hp else None
    X_prior = None
    if need_hp:
        n_pr = min(int(hessian.N_PRIOR_TOK), int(mm_q.shape[0]))
        sel_p = np.sort(
            np.random.default_rng(777 + int(layer_idx)).choice(
                int(mm_q.shape[0]), n_pr, replace=False
            )
        )
        X_prior = mm_q[torch.from_numpy(sel_p)].to(dev_t)

    fisher_seq_len = 511
    (
        Xp_f,
        Gp_f,
        HO_dn_prior,
        Xp_f0,
        Gp_f0,
        HO_dn_prior_0,
        Xp_f1,
        Gp_f1,
        HO_dn_prior_1,
    ) = _build_fisher_priors(
        fisher_layer,
        layer_idx,
        d_hid,
        dev_t,
        yaqa_fisher=yaqa_fisher,
        safe_yaqa=safe_yaqa,
        fast=fast,
        fisher_seq_len=fisher_seq_len,
    )

    cs_used_cnt = {"g": 0, "u": 0, "d": 0}
    cs_ratio_sum = {"g": 0.0, "u": 0.0, "d": 0.0}
    comp_applied_cnt = {"g": 0, "u": 0, "d": 0}
    comp_clamped_cnt = {"g": 0, "u": 0, "d": 0}
    safe_yaqa_accepted = {"g": 0, "u": 0, "d": 0}
    safe_yaqa_alpha_sum = {"g": 0.0, "u": 0.0, "d": 0.0}
    polish_accepted = {"g": 0, "u": 0, "d": 0}
    polish_total = {"g": 0, "u": 0, "d": 0}
    polish_ratio_sum = {"g": 0.0, "u": 0.0, "d": 0.0}
    loost_applied_experts = 0
    w64_applied_experts = 0

    t0 = time.perf_counter()
    for c0 in range(0, len(active_experts) if (rates_gu or rates_dn) else 0, e_chunk):
        chunk_e = active_experts[c0 : c0 + e_chunk]
        E = len(chunk_e)
        dst_idx = np.asarray(chunk_e, dtype=np.intp)
        chunk_t = torch.tensor(chunk_e, dtype=torch.long, device=Wgu.device)

        ho_list: list[dict[str, Any]] | None = None
        if fisher_layer is not None and (yaqa_fisher or cs_svh):
            ho_list = [
                yaqa.expert_h_out_fisher_q4(
                    fisher_layer["mm"],
                    fisher_layer["g"],
                    fisher_layer["r_idx"][e],
                    fisher_layer["r_w"][e],
                    Wgu[e],
                    Wdn[e],
                    Xp_f,
                    Gp_f,
                    HO_dn_prior,
                    tau=tau_shg,
                    damp=0.01,
                    return_cv_splits=(bool(yaqa_fisher) and bool(safe_yaqa)),
                    seq_len=fisher_seq_len,
                    Xp_f0=Xp_f0,
                    Gp_f0=Gp_f0,
                    HO_dn_prior_0=HO_dn_prior_0,
                    Xp_f1=Xp_f1,
                    Gp_f1=Gp_f1,
                    HO_dn_prior_1=HO_dn_prior_1,
                    fp32_gram=fast,
                )
                for e in chunk_e
            ]

        use_loost_b = [
            (h_in_mode == "loost_all")
            or (h_in_mode == "loost_cold" and int(r_idx[e].size) < int(loost_cold_thresh))
            for e in chunk_e
        ]
        use_w64_b = [
            (h_in_mode == "w64_pbunion")
            or (h_in_mode == "w64_pbunion_cold" and int(r_idx[e].size) < int(loost_cold_thresh))
            for e in chunk_e
        ]
        loost_applied_experts += sum(1 for flag in use_loost_b if flag)
        w64_applied_experts += sum(1 for flag in use_w64_b if flag)

        h_in_gu: list[Any] = []
        loost_data_gu: list[dict[str, Any] | None] = []
        w64_data_gu: list[dict[str, Any] | None] = []
        for b, e in enumerate(chunk_e):
            if use_w64_b[b]:
                idx_sub, wts_sub, wid_sub = hin.subsample_w64_windows(
                    r_idx[e], r_w[e], max_tok=int(loost_max_tok), win_size=64
                )
                X_sub = (
                    (
                        mm_q[torch.from_numpy(idx_sub)].to(dev_t, dtype=torch.float32).double()
                        if idx_sub.size > 0
                        else torch.empty((0, d_hid), dtype=torch.float64, device=dev_t)
                    )
                    if rates_gu
                    else None
                )
                w2_sub = (
                    torch.from_numpy(wts_sub).to(dev_t, dtype=torch.float32).square().double()
                    if idx_sub.size > 0
                    else torch.empty((0,), dtype=torch.float64, device=dev_t)
                )
                H_emp_full = (
                    _compute_emp_gram_gu(mm_q, r_idx[e], r_w[e], d_hid, dev_t, fast)
                    if rates_gu
                    else None
                )
                wsum_full_raw = (
                    float(np.sum(np.square(np.asarray(r_w[e], dtype=np.float64))))
                    if int(r_idx[e].size) > 0
                    else 0.0
                )
                w64_data_gu.append(
                    {
                        "idx_sub": idx_sub,
                        "wts_sub": wts_sub,
                        "wid_sub": wid_sub,
                        "X_sub": X_sub,
                        "w2_sub": w2_sub,
                        "H_emp_full": H_emp_full,
                        "n_e": int(r_idx[e].size),
                        "wsum_full_raw": wsum_full_raw,
                    }
                )
                loost_data_gu.append(None)
                h_in_gu.append(None)
            elif use_loost_b[b]:
                if rates_gu or not (chain_quant_gu_to_dn or comp_alpha_max > 0.0):
                    assert X_prior is not None
                    ld = hin.prepare_loost_expert_data(
                        r_idx[e], r_w[e], mm_q, Wgu[e], X_prior, dev_t, max_tok=int(loost_max_tok)
                    )
                else:
                    ld = None
                loost_data_gu.append(ld)
                w64_data_gu.append(None)
                h_in_gu.append(None)
            else:
                loost_data_gu.append(None)
                w64_data_gu.append(None)
                if not rates_gu:
                    h_in_gu.append(None)
                elif h_in_mode == "ctrl":
                    h_in_gu.append(hessian.expert_h_in_ctrl_q4(r_idx[e], mm_q, Wgu[e])["H_gu"])
                else:
                    h_in_gu.append(
                        hessian.expert_h_in_shg_q4(
                            r_idx[e],
                            r_w[e],
                            mm_q,
                            Wgu[e],
                            X_prior,
                            Hp_gu,
                            tau=tau_shg,
                            need_dn=not fast,
                            fp32_gram=fast,
                        )["H_gu"]
                    )

        comp_gu_grams: list[tuple[Any, Any] | None] = [None] * E
        if rates_gu and comp_alpha_max > 0.0:
            for b, e in enumerate(chunk_e):
                if (
                    compensation_alpha(
                        int(r_idx[e].size), d_hid, comp_alpha_max, comp_min_mult, comp_full_mult
                    )
                    > 0.0
                ):
                    comp_gu_grams[b] = accumulate_comp_grams_gu(
                        r_idx[e], mm_q, mm_bf16, dev_t, use_fp32_mm=fast
                    )

        for j, nm in ((0, "g"), (1, "u")) if rates_gu else ():
            W_slice = Wgu[chunk_t, :d_inter] if nm == "g" else Wgu[chunk_t, d_inter:]
            Wt_list = []
            for b, e in enumerate(chunk_e):
                wt_b = W_slice[b].double().T.contiguous()
                gram_b = comp_gu_grams[b]
                if gram_b is not None:
                    XtX_b, XtY_b = gram_b
                    wt_b, cinfo = compute_compensated_target_from_grams(
                        wt_b,
                        XtX_b,
                        XtY_b,
                        int(r_idx[e].size),
                        alpha_max=comp_alpha_max,
                        min_mult=comp_min_mult,
                        full_mult=comp_full_mult,
                    )
                    if cinfo["applied"]:
                        comp_applied_cnt[nm] += 1
                    if cinfo["clamped"]:
                        comp_clamped_cnt[nm] += 1
                Wt_list.append(wt_b)
            Wt = torch.stack(Wt_list, dim=0)
            del Wt_list

            out_f_batch = None
            polish_f_batch = None
            if ho_list is not None:
                polish_f_batch = torch.stack([ho[f"diag_{nm}"] for ho in ho_list], dim=0)
                if cs_svh:
                    out_f_batch = polish_f_batch

            seeds = [
                (trellis.mat_seed(layer_idx, e, j, 0), trellis.mat_seed(layer_idx, e, j, 1))
                for e in chunk_e
            ]
            reg = trellis.regularize_wave3(
                Wt,
                seeds,
                out_fisher=out_f_batch,
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                use_exact_fwht=use_exact_fwht,
            )
            cs_used_cnt[nm] += int(reg["cs_stats"]["used_cs_count"])
            cs_ratio_sum[nm] += float(reg["cs_stats"]["mean_pred_ratio_vs_rms"]) * E

            Ln_batch = _select_output_ldl_batch(
                nm,
                E,
                Wt,
                reg,
                ho_list,
                yaqa_fisher=yaqa_fisher,
                safe_yaqa=safe_yaqa,
                cs_svh=cs_svh,
                cs_eps=cs_eps,
                cs_mode=cs_mode,
                cs_max_block_rms=cs_max_block_rms,
                tau_shg=tau_shg,
                fast=fast,
                use_exact_fwht=use_exact_fwht,
                rot_fn=rot_fn,
                fast_stats=fast_stats,
                safe_yaqa_alpha_sum=safe_yaqa_alpha_sum,
                safe_yaqa_accepted=safe_yaqa_accepted,
            )

            def _write_gu(
                k_rate: int, u16_arr: np.ndarray, _nm: str = nm, _dst: np.ndarray = dst_idx
            ) -> None:
                assert gu_mm is not None
                if _nm == "g":
                    gu_mm[k_rate][_dst, :d_inter] = u16_arr
                else:
                    gu_mm[k_rate][_dst, d_inter:] = u16_arr

            _quantize_projection_rates(
                nm=nm,
                chunk_e=chunk_e,
                E=E,
                n_tiles=n_tiles,
                rates=rates_gu,
                Wt=Wt,
                reg=reg,
                Ln_batch=Ln_batch,
                eye_in=eye_hid,
                quants_w15=quants_w15,
                r_idx=r_idx,
                use_w64_b=use_w64_b,
                use_loost_b=use_loost_b,
                h_in_list=h_in_gu,
                loost_data_list=loost_data_gu,
                w64_data_list=w64_data_gu,
                polish_f_batch=polish_f_batch,
                Hp_shared=Hp_gu,
                sub_key="X_sub",
                loost_emp_key="H_emp_gu",
                loost_x_key="X_loo_gu",
                tau_shg=tau_shg,
                w64_taus=w64_taus,
                yaqa_fisher=yaqa_fisher,
                polish_scales=polish_scales,
                polish_lam_v=polish_lam_v,
                polish_lam_u=polish_lam_u,
                fast=fast,
                use_exact_fwht=use_exact_fwht,
                hc_fn=hc_fn,
                hr_fn=hr_fn,
                rot_fn=rot_fn,
                fast_stats=fast_stats,
                polish_total=polish_total,
                polish_ratio_sum=polish_ratio_sum,
                polish_accepted=polish_accepted,
                suh_store=suh_store,
                svh_store=svh_store,
                words_l=words_l,
                write_u16_fn=_write_gu,
            )
            del reg, Wt, Ln_batch, polish_f_batch
        del comp_gu_grams, h_in_gu

        if not rates_dn:
            del ho_list, loost_data_gu, w64_data_gu
            if dev_t.type == "cuda":
                torch.cuda.empty_cache()
            continue

        Wt_dn_list = []
        h_in_dn: list[Any] = []
        loost_data_dn: list[dict[str, Any] | None] = []
        w64_data_dn: list[dict[str, Any] | None] = []
        for b, e in enumerate(chunk_e):
            wgu_q_e = None
            if chain_quant_gu_to_dn or comp_alpha_max > 0.0:
                assert eff_ref_k_gu is not None
                wgu_q_e = capture._u16_to_bf16_tensor(
                    np.array(gu_mm[eff_ref_k_gu][e], copy=True), torch, dev_t
                )
                if not bool(torch.isfinite(wgu_q_e).all()):
                    raise ValueError(
                        f"L{layer_idx:02d} expert {e}: gu_mm[{eff_ref_k_gu}] has non-finite/uninitialized entries"
                    )

            wt_b = Wdn[e].double().T.contiguous()
            if (
                comp_alpha_max > 0.0
                and compensation_alpha(
                    int(r_idx[e].size), d_inter, comp_alpha_max, comp_min_mult, comp_full_mult
                )
                > 0.0
            ):
                assert wgu_q_e is not None
                XtX_d, XtY_d = accumulate_comp_grams_dn(
                    r_idx[e], mm_q, mm_bf16, wgu_q_e, Wgu[e], dev_t, use_fp32_mm=fast
                )
                wt_b, cinfo = compute_compensated_target_from_grams(
                    wt_b,
                    XtX_d,
                    XtY_d,
                    int(r_idx[e].size),
                    alpha_max=comp_alpha_max,
                    min_mult=comp_min_mult,
                    full_mult=comp_full_mult,
                )
                del XtX_d, XtY_d
                if cinfo["applied"]:
                    comp_applied_cnt["d"] += 1
                if cinfo["clamped"]:
                    comp_clamped_cnt["d"] += 1
            Wt_dn_list.append(wt_b)

            Wgu_for_dn = wgu_q_e if wgu_q_e is not None else Wgu[e]
            if use_w64_b[b]:
                wd_g = w64_data_gu[b]
                assert wd_g is not None
                idx_sub = wd_g["idx_sub"]
                if idx_sub.size > 0:
                    X_q_sub = mm_q[torch.from_numpy(idx_sub)].to(dev_t, dtype=Wgu_for_dn.dtype)
                    gu_sub = (X_q_sub @ Wgu_for_dn.T).float()
                    Z_sub = (F.silu(gu_sub[:, :d_inter]) * gu_sub[:, d_inter:]).double()
                    del X_q_sub, gu_sub
                else:
                    Z_sub = torch.empty((0, d_inter), dtype=torch.float64, device=dev_t)
                H_emp_dn_full, Hp_dn_e = _compute_emp_and_prior_dn(
                    mm_q, X_prior, r_idx[e], r_w[e], Wgu_for_dn, d_inter, dev_t, fast
                )
                w64_data_dn.append(
                    {
                        "Z_sub": Z_sub,
                        "w2_sub": wd_g["w2_sub"],
                        "wid_sub": wd_g["wid_sub"],
                        "H_emp_full": H_emp_dn_full,
                        "Hp_dn": Hp_dn_e,
                        "n_e": int(r_idx[e].size),
                        "wsum_full_raw": wd_g["wsum_full_raw"],
                    }
                )
                loost_data_dn.append(None)
                h_in_dn.append(None)
            elif use_loost_b[b]:
                if wgu_q_e is not None:
                    assert X_prior is not None
                    ld_d = hin.prepare_loost_expert_data(
                        r_idx[e], r_w[e], mm_q, wgu_q_e, X_prior, dev_t, max_tok=int(loost_max_tok)
                    )
                else:
                    ld_d = loost_data_gu[b]
                loost_data_dn.append(ld_d)
                w64_data_dn.append(None)
                h_in_dn.append(None)
            else:
                loost_data_dn.append(None)
                w64_data_dn.append(None)
                if h_in_mode == "ctrl":
                    h_in_dn.append(hessian.expert_h_in_ctrl_q4(r_idx[e], mm_q, Wgu_for_dn)["H_dn"])
                else:
                    h_in_dn.append(
                        hessian.expert_h_in_shg_q4(
                            r_idx[e],
                            r_w[e],
                            mm_q,
                            Wgu[e],
                            X_prior,
                            Hp_gu,
                            tau=tau_shg,
                            Wgu_e_for_dn=wgu_q_e,
                            need_gu=not fast,
                            fp32_gram=fast,
                        )["H_dn"]
                    )
            del wgu_q_e

        Wt_dn = torch.stack(Wt_dn_list, dim=0)
        del Wt_dn_list, loost_data_gu, w64_data_gu

        polish_f_dn = (
            torch.stack([ho["diag_d"] for ho in ho_list], dim=0) if ho_list is not None else None
        )
        out_f_dn = polish_f_dn if cs_svh else None
        seeds_d = [
            (trellis.mat_seed(layer_idx, e, 2, 0), trellis.mat_seed(layer_idx, e, 2, 1))
            for e in chunk_e
        ]
        reg_d = trellis.regularize_wave3(
            Wt_dn,
            seeds_d,
            out_fisher=out_f_dn,
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            use_exact_fwht=use_exact_fwht,
        )
        cs_used_cnt["d"] += int(reg_d["cs_stats"]["used_cs_count"])
        cs_ratio_sum["d"] += float(reg_d["cs_stats"]["mean_pred_ratio_vs_rms"]) * E

        Ln_dn = _select_output_ldl_batch(
            "d",
            E,
            Wt_dn,
            reg_d,
            ho_list,
            yaqa_fisher=yaqa_fisher,
            safe_yaqa=safe_yaqa,
            cs_svh=cs_svh,
            cs_eps=cs_eps,
            cs_mode=cs_mode,
            cs_max_block_rms=cs_max_block_rms,
            tau_shg=tau_shg,
            fast=fast,
            use_exact_fwht=use_exact_fwht,
            rot_fn=rot_fn,
            fast_stats=fast_stats,
            safe_yaqa_alpha_sum=safe_yaqa_alpha_sum,
            safe_yaqa_accepted=safe_yaqa_accepted,
        )

        def _write_dn(k_rate: int, u16_arr: np.ndarray, _dst: np.ndarray = dst_idx) -> None:
            assert dn_mm is not None
            dn_mm[k_rate][_dst] = u16_arr

        _quantize_projection_rates(
            nm="d",
            chunk_e=chunk_e,
            E=E,
            n_tiles=n_tiles,
            rates=rates_dn,
            Wt=Wt_dn,
            reg=reg_d,
            Ln_batch=Ln_dn,
            eye_in=eye_inter,
            quants_w15=quants_w15,
            r_idx=r_idx,
            use_w64_b=use_w64_b,
            use_loost_b=use_loost_b,
            h_in_list=h_in_dn,
            loost_data_list=loost_data_dn,
            w64_data_list=w64_data_dn,
            polish_f_batch=polish_f_dn,
            Hp_shared=None,
            sub_key="Z_sub",
            loost_emp_key="H_emp_dn",
            loost_x_key="X_loo_dn",
            tau_shg=tau_shg,
            w64_taus=w64_taus,
            yaqa_fisher=yaqa_fisher,
            polish_scales=polish_scales,
            polish_lam_v=polish_lam_v,
            polish_lam_u=polish_lam_u,
            fast=fast,
            use_exact_fwht=use_exact_fwht,
            hc_fn=hc_fn,
            hr_fn=hr_fn,
            rot_fn=rot_fn,
            fast_stats=fast_stats,
            polish_total=polish_total,
            polish_ratio_sum=polish_ratio_sum,
            polish_accepted=polish_accepted,
            suh_store=suh_store,
            svh_store=svh_store,
            words_l=words_l,
            write_u16_fn=_write_dn,
        )

        del reg_d, Wt_dn, Ln_dn, ho_list, loost_data_dn, w64_data_dn, h_in_dn, polish_f_dn
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()

    n_gu_active = len(active_experts) if rates_gu else 0
    n_dn_active = len(active_experts) if rates_dn else 0
    n_active_by_nm = {"g": n_gu_active, "u": n_gu_active, "d": n_dn_active}
    diag: dict[str, Any] = {
        "layer": int(layer_idx),
        "h_in_mode": h_in_mode,
        "yaqa_fisher": bool(yaqa_fisher),
        "safe_yaqa": bool(safe_yaqa) if yaqa_fisher else False,
        "safe_yaqa_accepted": safe_yaqa_accepted,
        "safe_yaqa_mean_alpha": {
            nm: round(safe_yaqa_alpha_sum[nm] / n_active_by_nm[nm], 4)
            if n_active_by_nm[nm] > 0
            else 0.0
            for nm in ("g", "u", "d")
        },
        "cs_svh": bool(cs_svh),
        "cs_mode": cs_mode,
        "polish_scales": bool(polish_scales),
        "polish_accepted": polish_accepted,
        "polish_total": polish_total,
        "polish_mean_h_ratio": {
            nm: round(polish_ratio_sum[nm] / max(polish_total[nm], 1), 6)
            if polish_total[nm] > 0
            else 1.0
            for nm in ("g", "u", "d")
        },
        "chain_quant_gu_to_dn": bool(chain_quant_gu_to_dn),
        "comp_alpha_max": float(comp_alpha_max),
        "loost_applied_experts": int(loost_applied_experts),
        "w64_applied_experts": int(w64_applied_experts),
        "cs_used_count": cs_used_cnt,
        "cs_mean_pred_ratio_vs_rms": {
            nm: round(cs_ratio_sum[nm] / n_active_by_nm[nm], 6) if n_active_by_nm[nm] > 0 else 1.0
            for nm in ("g", "u", "d")
        },
        "comp_applied_count": comp_applied_cnt,
        "comp_clamped_count": comp_clamped_cnt,
        "impl": impl,
        "quant_sec": round(time.perf_counter() - t0, 2),
    }
    if fast:
        fast_stats["w64_fp64_redo"] = hin.W64_FALLBACK_COUNT[0] - w64_redo0
        diag["fast_stats"] = fast_stats
    return {
        "words_l": words_l,
        "suh_store": suh_store,
        "svh_store": svh_store,
        "gu_mm": gu_mm,
        "dn_mm": dn_mm,
        "diag": diag,
    }
