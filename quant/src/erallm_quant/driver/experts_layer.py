"""Per-layer quantization/recording and sequential propagation helpers extracted from `run_experts`."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import (
    capture,
    experts,
    hessian,
    hin,
    kernels,
    mckp,
    mckp_adapters,
    seq,
    trellis,
    yaqa,
)
from erallm_quant.config import RecipeConfig, check_write_path_strict

from .env_lock import _atomic_savez, _atomic_write_json, _sha256_file
from .experts_stage import POOL_FORMAT, _pack_verify_save_wave3_layer, _save_cross_layer_stage
from .experts_two_point import TWO_POINT_ALGO_VERSION, quantize_and_allocate_two_point_layer


def _save_wave3_pool_layer(
    pool_dir: Path,
    l_idx: int,
    *,
    n_exp: int,
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
    words_l: dict[tuple[str, int], np.ndarray],
    suh_store: dict[tuple[str, int], np.ndarray],
    svh_store: dict[tuple[str, int], np.ndarray],
    ck_gu_by_k: dict[int, np.ndarray],
    ck_dn_by_k: dict[int, np.ndarray],
    costs_sha: str,
    resume_fingerprint: str,
    candidate_root: str | Path | None = None,
    allowed_write_roots: Iterable[str | Path] = (),
    forbidden_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Persist a full per-layer quantized expert pool (`wave3_env_pool_v1`) compatible with `run_repack`."""
    npz_name = f"pool_L{l_idx:02d}.npz"
    npz_path = check_write_path_strict(
        pool_dir / npz_name,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name=npz_name,
    )
    json_path = check_write_path_strict(
        pool_dir / f"pool_L{l_idx:02d}.json",
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        field_name=f"pool_L{l_idx:02d}.json",
    )
    exs = np.arange(n_exp, dtype=np.int64)
    ex_list = exs.tolist()
    arrs: dict[str, Any] = {"format": np.asarray(POOL_FORMAT)}
    components: dict[str, list[int]] = {}
    for k in rates_gu:
        cname = f"gu{int(k)}"
        components[cname] = ex_list
        arrs[f"{cname}__experts"] = exs
        arrs[f"{cname}__ck"] = np.asarray(ck_gu_by_k[int(k)], dtype=np.int64)
        for nm in ("g", "u"):
            arrs[f"{nm}{int(k)}__words"] = words_l[(nm, int(k))]
            arrs[f"{nm}{int(k)}__suh"] = suh_store[(nm, int(k))]
            arrs[f"{nm}{int(k)}__svh"] = svh_store[(nm, int(k))]
    for k in rates_dn:
        cname = f"d{int(k)}"
        components[cname] = ex_list
        arrs[f"{cname}__experts"] = exs
        arrs[f"{cname}__ck"] = np.asarray(ck_dn_by_k[int(k)], dtype=np.int64)
        arrs[f"d{int(k)}__words"] = words_l[("d", int(k))]
        arrs[f"d{int(k)}__suh"] = suh_store[("d", int(k))]
        arrs[f"d{int(k)}__svh"] = svh_store[("d", int(k))]
    _atomic_savez(
        npz_path,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
        **arrs,
    )
    rec: dict[str, Any] = {
        "format": POOL_FORMAT,
        "layer": int(l_idx),
        "pool_file": npz_name,
        "pool_sha256": _sha256_file(npz_path),
        "costs_sha256": str(costs_sha),
        "resume_fingerprint": str(resume_fingerprint),
        "n_experts": int(n_exp),
        "components": components,
    }
    _atomic_write_json(
        json_path,
        rec,
        candidate_root=candidate_root,
        allowed_write_roots=allowed_write_roots,
        forbidden_roots=forbidden_roots,
    )
    return rec


def _quantize_and_record_expert_layer(
    l_idx: int,
    *,
    lw: dict[str, Any],
    mm_q_t: Any,
    mm_bf_t: Any,
    r_idx: Any,
    r_w: Any,
    cnts: Any,
    n_tok_l: int,
    offs: dict[str, tuple[int, int]],
    pairs: tuple[tuple[int, int], ...],
    rates_gu: tuple[int, ...],
    rates_dn: tuple[int, ...],
    quants_w15: dict[int, Any],
    e_cfg: Any,
    fp_l: Path | None,
    n_exp: int,
    d_hid: int,
    d_inter: int,
    impl: str,
    use_wstar: bool,
    use_seq_q: bool,
    run_pass2_cross_layer: bool,
    run_inline_non_orig: bool,
    last_layer: int,
    sel_layers: list[int] | None,
    pass1_units_by_layer: list[int],
    units_by_layer: list[int] | None,
    alloc_grid: str,
    cost_spec: mckp.CostSpec,
    env_spec: mckp.EnvelopeSpec | str | None,
    ood_per_dom: int,
    layer_resume_fp: str,
    strict_resume_fp: str,
    bf16_source_sig: str,
    bf16_content_sig: str,
    costs_dir: Path,
    stage_dir: Path | None,
    arm_dir: Path,
    out_p: Path,
    binding_p: Path,
    eff_arm: str,
    cand_root: str,
    allowed_w: tuple[str, ...],
    forbidden: Iterable[str | Path],
    torch_mod: Any,
    dev: Any,
    staged_meta: dict[int, dict[str, Any]],
    layer_summaries: dict[str, Any],
    pool_dir: Path | None = None,
) -> tuple[Any, Any, str | None]:
    """Quantize one layer's experts, write `mckp_costs_L*.npz`, and stage or pack+verify codes."""
    fisher_l = None
    if e_cfg.yaqa_fisher or e_cfg.cs_svh:
        assert fp_l is not None
        fisher_l = yaqa.load_fisher_layer_for_wave3(fp_l, torch_mod, n_exp=n_exp)

    if str(getattr(e_cfg, "probe_mode", "grid")) == "two_point":
        assert units_by_layer is not None
        tp = quantize_and_allocate_two_point_layer(
            l_idx,
            u_target=int(units_by_layer[l_idx]),
            lw=lw,
            mm_q_t=mm_q_t,
            mm_bf_t=mm_bf_t,
            r_idx=r_idx,
            r_w=r_w,
            cnts=cnts,
            n_tok_l=n_tok_l,
            offs=offs,
            pairs=pairs,
            alloc_grid=alloc_grid,
            quants_w15=quants_w15,
            e_cfg=e_cfg,
            fisher_l=fisher_l,
            n_exp=n_exp,
            impl=impl,
            use_wstar=use_wstar,
            cost_spec=cost_spec,
            ood_per_dom=int(ood_per_dom),
            costs_dir=costs_dir,
            cand_root=cand_root,
            allowed_w=allowed_w,
            forbidden=forbidden,
            torch_mod=torch_mod,
            dev=dev,
        )
        del fisher_l
        if sel_layers is not None:
            check_write_path_strict(
                arm_dir / "quant_experts_summary.json",
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
                field_name="quant_experts_summary.json",
            ).unlink(missing_ok=True)
        rec = _pack_verify_save_wave3_layer(
            out_p,
            eff_arm,
            l_idx,
            tp["choices"],
            int(units_by_layer[l_idx]),
            tp["words_l"],
            tp["suh_store"],
            tp["svh_store"],
            tp["gu_mm"],
            tp["dn_mm"],
            dev,
            extra_meta={
                "resume_fingerprint": layer_resume_fp,
                "opt_mckp_cost": round(float(tp["opt_cost"]), 6),
                "sequential_quant_path": bool(use_seq_q),
                "wave3_diag": tp["diag"],
                "probe_mode": "two_point",
                "two_point_receipt": tp["receipt"],
                "allocation_cost_mode": cost_spec.cost_mode,
            },
            d_hid=d_hid,
            d_inter=d_inter,
            max_groups=int(e_cfg.max_groups),
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        _atomic_write_json(
            binding_p,
            {
                "resume_fingerprint": layer_resume_fp,
                "strict_resume_fingerprint": strict_resume_fp,
                "bf16_source_sig": bf16_source_sig,
                "bf16_content_sig": bf16_content_sig,
                "ood_per_dom": int(ood_per_dom),
                "max_groups": int(e_cfg.max_groups),
                "used_units": int(rec["used_units"]),
                "codes_sha256": str(rec["codes_sha256"]),
                "costs_sha256": str(tp["costs_sha"]),
            },
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        layer_summaries[f"L{l_idx:02d}"] = {
            "resumed": False,
            "used_units": rec["used_units"],
            "n_groups": int(tp["n_groups"]),
            "opt_mckp_cost": round(float(tp["opt_cost"]), 6),
            "codes_sha256": str(rec["codes_sha256"]),
            "resume_fingerprint": layer_resume_fp,
            "costs_sha256": str(tp["costs_sha"]),
            "two_point_receipt": tp["receipt"],
        }
        del tp
        return None, None, None

    qres = experts.quantize_layer_experts_wave3(
        l_idx,
        lw["W_gu"],
        lw["W_dn"],
        mm_q_t,
        r_idx,
        r_w,
        rates_gu,
        rates_dn,
        quants_w15,
        dev,
        h_in_mode=str(e_cfg.h_in_mode),
        loost_cold_thresh=int(e_cfg.loost_cold_thresh),
        yaqa_fisher=bool(e_cfg.yaqa_fisher),
        safe_yaqa=bool(e_cfg.safe_yaqa),
        fisher_layer=fisher_l,
        cs_svh=bool(e_cfg.cs_svh),
        cs_eps=float(e_cfg.cs_eps),
        cs_mode=str(e_cfg.cs_mode),
        cs_max_block_rms=float(e_cfg.cs_max_block_rms),
        polish_scales=bool(e_cfg.polish_scales),
        polish_lam_u=float(e_cfg.polish_lam_u),
        polish_lam_v=float(e_cfg.polish_lam_v),
        chain_quant_gu_to_dn=bool(e_cfg.chain_quant_gu),
        mm_bf16=(mm_bf_t if use_wstar else None),
        comp_alpha_max=float(e_cfg.comp_alpha_max),
        impl=impl,
    )
    del fisher_l

    e_in, e_ood, sig_in, sig_ood = mckp_adapters.compute_mckp_union_tables_q4(
        lw["W_gu"],
        lw["W_dn"],
        mm_q_t,
        offs,
        r_idx,
        r_w,
        qres["gu_mm"],
        qres["dn_mm"],
        dev,
        torch_mod,
        pairs=pairs,
        ood_per_dom=int(ood_per_dom),
    )
    costs_path = check_write_path_strict(
        costs_dir / f"mckp_costs_L{l_idx:02d}.npz",
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name=f"mckp_costs_L{l_idx:02d}.npz",
    )
    _atomic_savez(
        costs_path,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        e_in=e_in,
        e_ood=e_ood,
        sig_in=np.float64(sig_in),
        sig_ood=np.float64(sig_ood),
        pairs=np.array(pairs, dtype=np.int32),
        expert_tok_counts=cnts.astype(np.int64),
        n_calib_tok=np.int64(n_tok_l),
    )
    costs_sha = _sha256_file(costs_path)

    p1_w_gu_dev: Any = None
    p1_w_dn_dev: Any = None
    p1_sig: str | None = None
    ck_gu_by_k: dict[int, np.ndarray] | None = None
    ck_dn_by_k: dict[int, np.ndarray] | None = None
    if run_pass2_cross_layer or pool_dir is not None:
        ck_gu_by_k = {k: experts.expert_checksums(qres["gu_mm"][k], device=dev) for k in rates_gu}
        ck_dn_by_k = {k: experts.expert_checksums(qres["dn_mm"][k], device=dev) for k in rates_dn}
    if pool_dir is not None:
        assert ck_gu_by_k is not None and ck_dn_by_k is not None
        _save_wave3_pool_layer(
            pool_dir,
            l_idx,
            n_exp=n_exp,
            rates_gu=rates_gu,
            rates_dn=rates_dn,
            words_l=qres["words_l"],
            suh_store=qres["suh_store"],
            svh_store=qres["svh_store"],
            ck_gu_by_k=ck_gu_by_k,
            ck_dn_by_k=ck_dn_by_k,
            costs_sha=costs_sha,
            resume_fingerprint=layer_resume_fp,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
    if run_pass2_cross_layer:
        assert stage_dir is not None and ck_gu_by_k is not None and ck_dn_by_k is not None
        _save_cross_layer_stage(
            stage_dir / f"stage_L{l_idx:02d}.npz",
            words_l=qres["words_l"],
            suh_store=qres["suh_store"],
            svh_store=qres["svh_store"],
            ck_gu_by_k=ck_gu_by_k,
            ck_dn_by_k=ck_dn_by_k,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        staged_meta[l_idx] = {
            "resume_fingerprint": layer_resume_fp,
            "strict_resume_fingerprint": strict_resume_fp,
            "costs_sha256": costs_sha,
            "wave3_diag": qres["diag"],
        }
        if use_seq_q and l_idx < last_layer:
            u_p1 = int(pass1_units_by_layer[l_idx])
            p1_costs = mckp.combine_costs(
                e_in, e_ood, float(sig_in), float(sig_ood), lam_ood=float(e_cfg.lam_ood)
            )
            p1_choices, _, _ = mckp.enforce_max_groups_mckp(
                p1_costs, pairs, u_p1, max_groups=int(e_cfg.max_groups)
            )
            w_gu_u16 = np.empty((n_exp, 2 * d_inter, d_hid), dtype=np.uint16)
            w_dn_u16 = np.empty((n_exp, d_hid, d_inter), dtype=np.uint16)
            for e_i, (kg, kd) in enumerate(p1_choices):
                w_gu_u16[e_i] = qres["gu_mm"][kg][e_i]
                w_dn_u16[e_i] = qres["dn_mm"][kd][e_i]
            p1_w_gu_dev = capture._u16_to_bf16_tensor(w_gu_u16, torch_mod, dev)
            p1_w_dn_dev = capture._u16_to_bf16_tensor(w_dn_u16, torch_mod, dev)
            del w_gu_u16, w_dn_u16
            ck_gu_p1 = np.stack(
                [ck_gu_by_k[kg][e_i] for e_i, (kg, _) in enumerate(p1_choices)], axis=0
            )
            ck_dn_p1 = np.stack(
                [ck_dn_by_k[kd][e_i] for e_i, (_, kd) in enumerate(p1_choices)], axis=0
            )
            p1_sig = hashlib.sha256(
                json.dumps(p1_choices).encode("utf-8") + ck_gu_p1.tobytes() + ck_dn_p1.tobytes()
            ).hexdigest()
            del ck_gu_p1, ck_dn_p1, p1_costs, p1_choices
        del qres, ck_gu_by_k, ck_dn_by_k
    else:
        assert units_by_layer is not None
        if run_inline_non_orig:
            lp = mckp.allocate_layer(
                {
                    "e_in": e_in,
                    "e_ood": e_ood,
                    "sig_in": np.float64(sig_in),
                    "sig_ood": np.float64(sig_ood),
                    "pairs": np.array(pairs, dtype=np.int32),
                    "expert_tok_counts": cnts.astype(np.int64),
                },
                alloc_grid,
                int(units_by_layer[l_idx]),
                cost=cost_spec,
                envelope=env_spec,
                max_groups=int(e_cfg.max_groups),
                layer_idx=l_idx,
            )
            choices, opt_cost, ng = lp.choices, lp.opt_cost, lp.n_groups
            alloc_meta_extra: dict[str, Any] = {
                "allocation_cost_mode": cost_spec.cost_mode,
                "allocation_masked_entries": int(lp.masked_entries),
            }
        else:
            costs = mckp.combine_costs(
                e_in, e_ood, float(sig_in), float(sig_ood), lam_ood=float(e_cfg.lam_ood)
            )
            choices, opt_cost, ng = mckp.enforce_max_groups_mckp(
                costs, pairs, int(units_by_layer[l_idx]), max_groups=int(e_cfg.max_groups)
            )
            alloc_meta_extra = {}

        if sel_layers is not None:
            check_write_path_strict(
                arm_dir / "quant_experts_summary.json",
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
                field_name="quant_experts_summary.json",
            ).unlink(missing_ok=True)
        rec = _pack_verify_save_wave3_layer(
            out_p,
            eff_arm,
            l_idx,
            choices,
            int(units_by_layer[l_idx]),
            qres["words_l"],
            qres["suh_store"],
            qres["svh_store"],
            qres["gu_mm"],
            qres["dn_mm"],
            dev,
            extra_meta={
                "resume_fingerprint": layer_resume_fp,
                "opt_mckp_cost": round(float(opt_cost), 6),
                "sequential_quant_path": bool(use_seq_q),
                "wave3_diag": qres["diag"],
                **alloc_meta_extra,
            },
            d_hid=d_hid,
            d_inter=d_inter,
            max_groups=int(e_cfg.max_groups),
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        _atomic_write_json(
            binding_p,
            {
                "resume_fingerprint": layer_resume_fp,
                "strict_resume_fingerprint": strict_resume_fp,
                "bf16_source_sig": bf16_source_sig,
                "bf16_content_sig": bf16_content_sig,
                "ood_per_dom": int(ood_per_dom),
                "max_groups": int(e_cfg.max_groups),
                "used_units": int(rec["used_units"]),
                "codes_sha256": str(rec["codes_sha256"]),
                "costs_sha256": str(costs_sha),
            },
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        layer_summaries[f"L{l_idx:02d}"] = {
            "resumed": False,
            "used_units": rec["used_units"],
            "n_groups": ng,
            "opt_mckp_cost": round(float(opt_cost), 6),
            "codes_sha256": str(rec["codes_sha256"]),
            "resume_fingerprint": layer_resume_fp,
            "costs_sha256": costs_sha,
        }
        del qres
    return p1_w_gu_dev, p1_w_dn_dev, p1_sig


def _advance_seq_quant_layer(
    l_idx: int,
    *,
    seq_state: seq.SeqQuantState,
    q_lw_dev: dict[str, Any],
    w_rtr_dev: Any,
    model_cfg: dict[str, Any],
    stq_cache: Any,
    ple_layer_idx: int,
    run_pass2_cross_layer: bool,
    sb_l_sha: str | None,
    codes_p: Path,
    p1_w_gu_dev: Any,
    p1_w_dn_dev: Any,
    p1_sig: str | None,
    torch_mod: Any,
    dev: Any,
    use_tr: bool,
) -> None:
    """Update `seq_state.upstream_sig` and propagate `seq_state.h_q` through layer `l_idx`."""
    if run_pass2_cross_layer:
        assert p1_w_gu_dev is not None and p1_w_dn_dev is not None and p1_sig is not None
        seq_state.upstream_sig = hashlib.sha256(
            f"{seq_state.upstream_sig}:{sb_l_sha}:{p1_sig}".encode()
        ).hexdigest()[:20]
        W_gu_q, W_dn_q = p1_w_gu_dev, p1_w_dn_dev
    else:
        if not codes_p.is_file():
            raise FileNotFoundError(
                f"Sequential h_q propagation through L{l_idx:02d} needs codes: {codes_p}"
            )
        seq_state.upstream_sig = hashlib.sha256(
            f"{seq_state.upstream_sig}:{sb_l_sha}:{_sha256_file(codes_p)}".encode()
        ).hexdigest()[:20]
        W_gu_q, W_dn_q = seq.decode_wave1_codes_layer_to_device(
            codes_p, model_cfg, torch_mod, dev, stq_cache=stq_cache
        )
    q_lw_dev["W_gu"] = W_gu_q
    q_lw_dev["W_dn"] = W_dn_q
    q_lw_dev["w_rtr"] = w_rtr_dev
    p_q = seq_state.ple_q if l_idx == ple_layer_idx else None
    seq_state.h_q = capture.propagate_layer_u16(
        l_idx,
        seq_state.h_q,
        p_q,
        q_lw_dev,
        seq_state.q_cfg,
        torch_mod,
        dev,
        mb=4,
        delta=seq_state.norm_delta,
        use_triton=use_tr,
        in_place=True,
    )
    del W_gu_q, W_dn_q


def _build_layer_resume_fingerprints(
    l_idx: int,
    *,
    eff_arm: str,
    e_cfg: Any,
    units_for_fp: int,
    ov_stage_b: Path | None,
    cal_audit: dict[str, Any],
    fisher_sig: str,
    impl: str,
    fast_knobs: dict[str, Any],
    use_seq_q: bool,
    bf16_source_sig: str,
    bf16_content_sig: str,
    seq_base_sig: str | None,
    seq_upstream_sig: str | None,
    sb_l_sha: str | None,
    alloc_fp_extra: dict[str, Any],
    ood_per_dom: int,
    stop_after: str | None,
) -> tuple[str, str]:
    """Compute `(layer_resume_fp, strict_resume_fp)` digests for expert layer `l_idx`."""
    fp_payload: dict[str, Any] = {
        "arm": str(eff_arm),
        "layer": int(l_idx),
        "pair_grid": str(e_cfg.pair_grid),
        "units": int(units_for_fp),
        "h_in_mode": str(e_cfg.h_in_mode),
        "loost_cold_thresh": int(e_cfg.loost_cold_thresh),
        "yaqa_fisher": bool(e_cfg.yaqa_fisher),
        "safe_yaqa": bool(e_cfg.safe_yaqa),
        "cs_svh": bool(e_cfg.cs_svh),
        "cs_eps": float(e_cfg.cs_eps),
        "cs_mode": str(e_cfg.cs_mode),
        "cs_max_block_rms": float(e_cfg.cs_max_block_rms),
        "polish_scales": bool(e_cfg.polish_scales),
        "polish_lam_u": float(e_cfg.polish_lam_u),
        "polish_lam_v": float(e_cfg.polish_lam_v),
        "chain_quant_gu_to_dn": bool(e_cfg.chain_quant_gu),
        "comp_alpha_max": float(e_cfg.comp_alpha_max),
        "override_stage_b_dir": (str(ov_stage_b) if ov_stage_b is not None else None),
        "lam_ood": float(e_cfg.lam_ood),
        "calib_digest": cal_audit.get("domain_ordered_calib_digest"),
        "fisher_sig": fisher_sig,
        **(
            {
                "probe_mode": str(getattr(e_cfg, "probe_mode", "grid")),
                "probe_tail_frac": getattr(e_cfg, "probe_tail_frac", None),
                "cold_min_bits": getattr(e_cfg, "cold_min_bits", None),
                "two_point_algo_version": int(TWO_POINT_ALGO_VERSION),
            }
            if str(getattr(e_cfg, "probe_mode", "grid")) != "grid"
            else {}
        ),
        **({"impl": impl, "fast_knobs": fast_knobs} if impl != "ref" else {}),
        **(
            {
                "sequential_quant_path": True,
                "bf16_source_sig": bf16_source_sig,
                "seq_base_sig": seq_base_sig,
                "seq_upstream": seq_upstream_sig,
                "seq_stage_b_dense_sha": sb_l_sha,
            }
            if use_seq_q
            else {}
        ),
        **alloc_fp_extra,
    }
    layer_resume_fp = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    strict_fp_payload: dict[str, Any] = {
        **fp_payload,
        "bf16_source_sig": bf16_source_sig,
        "bf16_content_sig": bf16_content_sig,
        "ood_per_dom": int(ood_per_dom),
        "max_groups": int(e_cfg.max_groups),
        **({"stop_after": str(stop_after)} if stop_after is not None else {}),
    }
    strict_resume_fp = hashlib.sha256(
        json.dumps(strict_fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    return layer_resume_fp, strict_resume_fp


def _prepare_experts_device(
    cfg: RecipeConfig,
    dev: Any,
    *,
    impl: str,
    viterbi_backend: str | None,
    run_cuda_gate0: bool,
) -> tuple[dict[str, Any], str]:
    """Resolve fast knobs, Viterbi backend, and run CUDA Gate-0 and extension warm-up."""
    fast_knobs: dict[str, Any] = {}
    if impl == "fast":
        fast_knobs = {
            "ldl16_fp32": bool(hessian.ldl16_fp32_enabled()),
            "sy_final_fp32": bool(yaqa.sy_final_fp32_enabled()),
            "polish_refine": int(trellis.polish_refine_steps()),
            "polish_kappa": float(trellis.POLISH_KAPPA_MULT),
            "w64_tau_tie_rel": float(hin.W64_TAU_TIE_REL),
            "w64_lev_min": float(hin.W64_LEV_MIN),
        }

    eff_vit_backend = (
        viterbi_backend
        if viterbi_backend is not None
        else ("cuda" if dev.type == "cuda" else "oracle")
    )
    eff_vit_backend = kernels.select_viterbi_backend(device=dev, requested=eff_vit_backend)
    if dev.type == "cuda":
        if run_cuda_gate0:
            trellis.verify_fastvit_and_pack_gate(
                dev,
                n_tiles=256,
                backend=eff_vit_backend,
                rates=trellis.RATES_ALL,
                allowed_cache_roots=cfg.site_allowed_cache_roots,
            )
        for env_key, kernel_name, label in (
            ("W3_FAST_NO_FWHT_EXT", "fwht128", "CUDA"),
            ("W3_FAST_QP_NO_EXT", "simplex_qp", "C++"),
        ):
            if impl == "fast" and os.environ.get(env_key, "0") != "1":
                mod = kernels.load_kernel(
                    kernel_name,
                    allowed_cache_roots=cfg.site_allowed_cache_roots,
                    raise_on_error=True,
                )
                if mod is None:
                    raise RuntimeError(
                        f"{kernel_name} {label} extension unavailable: {kernels.last_kernel_error(kernel_name)}"
                    )
    return fast_knobs, eff_vit_backend
