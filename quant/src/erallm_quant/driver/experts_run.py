"""In-process Wave-3 expert quantization driver (`run_experts`)."""

from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import (
    calib,
    capture,
    hessian,
    hin,
    kernels,
    mckp,
    mckp_adapters,
    seq,
    trellis,
    yaqa,
)
from erallm_quant._deps import require_torch
from erallm_quant.config import (
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
    validate_safe_component,
)

from .calib_wiring import load_expert_calib_bundle
from .env_lock import (
    _STATE_MMAP_THRESHOLD_BYTES,
    _atomic_write_json,
    _compute_bf16_content_sig,
    _compute_bf16_source_sig,
    _file_stat_sig,
    _scoped_inproc_env,
    _sha256_file,
    acquire_site_lock,
)
from .experts_layer import (
    _advance_seq_quant_layer,
    _build_layer_resume_fingerprints,
    _quantize_and_record_expert_layer,
)
from .experts_stage import (
    _build_allocation_specs,
    _init_bf16_capture_state,
    _normalize_layers_arg,
    _resolve_pass1_units,
    _run_cross_layer_pass2,
    _try_resume_expert_layer,
    _write_experts_summary,
)


def run_experts(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    layers: Sequence[int] | str | None = None,
    arm_name: str | None = None,
    force: bool = False,
    acquire_lock: bool = False,
    calib_override: tuple[np.ndarray, dict[str, tuple[int, int]], dict[str, Any]] | None = None,
    validate_35b_geometry: bool = True,
    viterbi_backend: str | None = None,
    ood_per_dom: int = mckp_adapters.OOD_PER_DOMAIN,
    run_cuda_gate0: bool = True,
    stop_after: str | None = None,
    save_pool: bool = False,
) -> dict[str, Any]:
    """Run expert quantization fully in process.

    Pass 1 quantizes on `cfg.experts.pair_grid` and writes `mckp_costs_L*.npz` (and `pool/pool_L*.npz`
    when `save_pool=True`). When `stop_after="pass1"`, pass 2 is skipped; otherwise pass 2 applies
    `cfg.allocation` and packs codes. Returns the run summary augmented with `"backends"`.
    """
    if cfg.allocation.mode != "inline":
        raise ValueError(
            f"driver.run_experts requires allocation.mode='inline', got {cfg.allocation.mode!r}"
        )
    if stop_after not in (None, "pass1"):
        raise ValueError(f"unknown stop_after={stop_after!r}; expected None or 'pass1'")
    if not isinstance(save_pool, bool):
        raise ValueError(f"save_pool must be a bool, got {save_pool!r}")
    ood_per_dom = mckp._require_strict_int(ood_per_dom, "ood_per_dom", min_val=1)

    eff_arm = validate_safe_component(arm_name if arm_name is not None else cfg.name, "name")
    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    allowed_r = cfg.site_allowed_read_roots
    cand_root = cfg.launch.candidate_root
    out_p = check_write_path_strict(
        out_dir,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name="out_dir",
    )
    arm_dir = check_write_path_strict(
        out_p / "arms" / eff_arm,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name="arm_dir",
    )
    # Fail closed before opening/creating any subdir if codes/, marks/, mckp_costs/, or pool/ escapes roots.
    sub_names = (
        ("codes", "marks", "mckp_costs", "pool") if save_pool else ("codes", "marks", "mckp_costs")
    )
    for sub_nm in sub_names:
        check_write_path_strict(
            arm_dir / sub_nm,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            field_name=f"arm_dir/{sub_nm}",
        )
    pool_dir: Path | None = (arm_dir / "pool") if save_pool else None

    with contextlib.ExitStack() as _run_stack:
        if acquire_lock:
            _run_stack.enter_context(acquire_site_lock(cfg))
        torch = require_torch()

        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cfg.device='cuda' requested but CUDA is not available")
        dev = torch.device(cfg.device)
        _run_stack.enter_context(_scoped_inproc_env(cfg, is_cuda=(dev.type == "cuda")))
        hessian.enforce_tf32_off(torch)
        hessian.assert_tf32_off(torch)

        model_dir = check_read_path(check_not_tmp(cfg.bf16_dir), allowed_r, "bf16_dir")
        infra_dir = check_read_path(check_not_tmp(cfg.infra_dir), allowed_r, "infra_dir")
        fisher_dir = (
            check_read_path(check_not_tmp(cfg.experts.fisher_dir), allowed_r, "experts.fisher_dir")
            if cfg.experts.fisher_dir is not None
            else None
        )
        base_ckpt = (
            check_read_path(check_not_tmp(cfg.experts.base_ckpt), allowed_r, "experts.base_ckpt")
            if cfg.experts.base_ckpt is not None
            else None
        )
        ov_stage_b = (
            check_read_path(
                check_not_tmp(cfg.experts.override_stage_b_dir),
                allowed_r,
                "experts.override_stage_b_dir",
            )
            if cfg.experts.override_stage_b_dir is not None
            else None
        )
        pub_npz = (
            check_read_path(
                check_not_tmp(cfg.calib.public_kld_npz), allowed_r, "calib.public_kld_npz"
            )
            if cfg.calib.public_kld_npz is not None
            else None
        )

        # Load & validate model config
        bf16_roots = allowed_r or (model_dir,)
        cfg_json_p = check_read_path(model_dir / "config.json", bf16_roots, "bf16_dir/config.json")
        raw_model_cfg = json.loads(cfg_json_p.read_text(encoding="utf-8"))
        if validate_35b_geometry:
            model_cfg = capture.validate_text_config(raw_model_cfg)
        else:
            model_cfg = raw_model_cfg.get("text_config", raw_model_cfg)
            if not isinstance(model_cfg, dict):
                raise ValueError("model config must be a JSON object")

        n_layers = mckp._require_strict_int(
            model_cfg["num_hidden_layers"], "model_cfg.num_hidden_layers", min_val=1
        )
        hc = mckp._require_strict_int(model_cfg["hc_count"], "model_cfg.hc_count", min_val=1)
        d_hid = mckp._require_strict_int(
            model_cfg["hidden_size"], "model_cfg.hidden_size", min_val=1
        )
        d_inter = mckp._require_strict_int(
            model_cfg["moe_intermediate_size"], "model_cfg.moe_intermediate_size", min_val=1
        )
        n_exp = mckp._require_strict_int(
            model_cfg["num_experts"], "model_cfg.num_experts", min_val=1
        )
        ple_ids = model_cfg.get("ple_layer_ids", [])
        ple_layer_idx = (
            mckp._require_strict_int(ple_ids[0], "model_cfg.ple_layer_ids[0]", min_val=0) - 1
            if ple_ids
            else -1
        )

        pairs, rates_gu, rates_dn = mckp.pair_grid_def(cfg.experts.pair_grid)
        alloc_grid = cfg.effective_allocation_pair_grid()
        sel_layers = _normalize_layers_arg(layers, n_layers)
        if sel_layers == list(range(n_layers)):
            sel_layers = None
        sel_set = set(sel_layers) if sel_layers is not None else set(range(n_layers))
        last_layer = max(sel_set)

        cost_spec, env_spec, cl_spec = _build_allocation_specs(cfg)
        use_cross_layer = cl_spec is not None
        run_pass2_cross_layer = bool(use_cross_layer and stop_after != "pass1")
        run_inline_non_orig = bool(cfg.inline_needs_non_orig_pass() and stop_after != "pass1")
        use_wstar = float(cfg.experts.comp_alpha_max) > 0.0
        use_seq_q = bool(cfg.experts.sequential_quant_path) or use_wstar
        need_bf16_path = (not use_seq_q) or use_wstar

        if use_seq_q and base_ckpt is None:
            raise ValueError(
                "sequential_quant_path or comp_alpha_max > 0 requires experts.base_ckpt"
            )
        if run_pass2_cross_layer:
            if len(sel_set) != n_layers:
                raise ValueError(
                    "inline allocation.cross_layer requires all layers (omit layers or pass all)"
                )
            assert cl_spec is not None
            check_read_path(
                check_not_tmp(cl_spec.fisher_summary_json),
                allowed_r,
                "allocation.cross_layer.fisher_summary_json",
            )

        if ov_stage_b is not None:
            seq.validate_stage_b_override_complete(
                ov_stage_b, n_layers, allowed_read_roots=allowed_r
            )

        pass1_units_by_layer = _resolve_pass1_units(cfg, pairs, n_layers, allowed_r)
        units_by_layer: list[int] | None = (
            None if run_pass2_cross_layer else list(pass1_units_by_layer)
        )

        # Calibration selection
        eff_cal_ov = calib_override or load_expert_calib_bundle(cfg, pub_npz, allowed_r)
        if eff_cal_ov is not None:
            seqs_ordered, offs, cal_audit = eff_cal_ov
        else:
            seqs_ordered, offs, cal_audit = calib.select_calib_sequences_domain_ordered(
                infra_dir,
                int(cfg.calib.expert_calib_seqs),
                window_len=int(cfg.calib.window_len),
                public_kld_npz=pub_npz,
                allowed_read_roots=allowed_r,
            )

        out_p.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            out_p / "calib_audit.json",
            cal_audit,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )

        t0 = time.perf_counter()
        impl = str(cfg.impl)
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
        needed_rates = tuple(sorted(set(rates_gu) | set(rates_dn)))
        if dev.type == "cuda":
            if run_cuda_gate0:
                trellis.verify_fastvit_and_pack_gate(
                    dev,
                    n_tiles=256,
                    backend=eff_vit_backend,
                    rates=trellis.RATES_ALL,
                    allowed_cache_roots=cfg.site_allowed_cache_roots,
                )
            if impl == "fast" and os.environ.get("W3_FAST_NO_FWHT_EXT", "0") != "1":
                fwht_mod = kernels.load_kernel(
                    "fwht128",
                    allowed_cache_roots=cfg.site_allowed_cache_roots,
                    raise_on_error=True,
                )
                if fwht_mod is None:
                    raise RuntimeError(
                        f"fwht128 CUDA extension unavailable: {kernels.last_kernel_error('fwht128')}"
                    )
            if impl == "fast" and os.environ.get("W3_FAST_QP_NO_EXT", "0") != "1":
                qp_mod = kernels.load_kernel(
                    "simplex_qp",
                    allowed_cache_roots=cfg.site_allowed_cache_roots,
                    raise_on_error=True,
                )
                if qp_mod is None:
                    raise RuntimeError(
                        f"simplex_qp C++ extension unavailable: {kernels.last_kernel_error('simplex_qp')}"
                    )
        # Snapshot backend usage counters AFTER Gate-0 so Gate-0 never masks real quant backend execution.
        be_before = kernels.get_backend_usage()
        quants_w15 = trellis.build_quants_w15_wave1(
            dev,
            backend=eff_vit_backend,
            rates=needed_rates,
            allowed_cache_roots=cfg.site_allowed_cache_roots,
        )

        costs_dir = check_write_path_strict(
            arm_dir / "mckp_costs",
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            field_name="mckp_costs",
        )
        costs_dir.mkdir(parents=True, exist_ok=True)
        stq_cache = seq.StqTorchDecodeCache(torch, dev)

        e_cfg = cfg.experts
        alloc_fp_extra: dict[str, Any] = (
            {"allocation": cfg.to_dict()["allocation"]} if run_inline_non_orig else {}
        )
        bf16_source_sig = _compute_bf16_source_sig(model_dir, allowed_read_roots=allowed_r)
        bf16_content_sig = _compute_bf16_content_sig(model_dir, allowed_read_roots=allowed_r)

        layer_summaries: dict[str, Any] = {}
        sb_l_shas: list[str] = []
        seq_base_sig: str | None = None
        seq_state: seq.SeqQuantState | None = None
        stage_dir: Path | None = (
            check_write_path_strict(
                arm_dir / "_cross_layer_stage",
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
                field_name="_cross_layer_stage",
            )
            if run_pass2_cross_layer
            else None
        )
        staged_meta: dict[int, dict[str, Any]] = {}

        with capture.open_bf16_reader(model_dir, allowed_read_roots=allowed_r) as bf_r:
            ple_bf_u16: Any = None
            h_bf: Any = None
            n_cal_seq, n_cal_len = int(seqs_ordered.shape[0]), int(seqs_ordered.shape[1])
            state_bytes = n_cal_seq * n_cal_len * hc * d_hid * 2
            use_state_mmap = bool(
                need_bf16_path and use_seq_q and state_bytes > _STATE_MMAP_THRESHOLD_BYTES
            )
            mmap_dir: Path | None = None
            if use_state_mmap:
                mmap_parent = check_write_path_strict(
                    out_p,
                    candidate_root=cand_root,
                    allowed_write_roots=allowed_w,
                    forbidden_roots=forbidden,
                    field_name="mmap_dir parent",
                )
                mmap_parent.mkdir(parents=True, exist_ok=True)
                raw_mmap_dir = Path(
                    tempfile.mkdtemp(prefix=f".mmap_{eff_arm}_", dir=str(mmap_parent))
                )
                os.chmod(raw_mmap_dir, 0o700)
                mmap_dir = check_write_path_strict(
                    raw_mmap_dir,
                    candidate_root=cand_root,
                    allowed_write_roots=allowed_w,
                    forbidden_roots=forbidden,
                    field_name="mmap_dir",
                )

            try:
                if need_bf16_path:
                    ple_bf_u16, h_bf = _init_bf16_capture_state(
                        bf_r,
                        model_cfg,
                        seqs_ordered,
                        ple_ids,
                        hc,
                        d_hid,
                        use_state_mmap=use_state_mmap,
                        mmap_dir=mmap_dir,
                        cand_root=cand_root,
                        allowed_w=allowed_w,
                        forbidden=forbidden,
                    )

                if use_seq_q:
                    assert base_ckpt is not None
                    seq_state = seq.init_seq_state(
                        base_ckpt,
                        seqs_ordered,
                        override_stage_b_dir=ov_stage_b,
                        torch_mod=torch,
                        device=dev,
                        stq_cache=stq_cache,
                        mmap_dir=mmap_dir,
                        use_state_mmap=use_state_mmap,
                        allowed_read_roots=allowed_r,
                        candidate_root=cand_root,
                        allowed_write_roots=allowed_w,
                        forbidden_roots=forbidden,
                    )
                    seq_base_sig = seq_state.base_sig
                    gc.collect()

                if stage_dir is not None:
                    stage_dir.mkdir(parents=True, exist_ok=True)
                if pool_dir is not None:
                    pool_dir.mkdir(parents=True, exist_ok=True)

                for l_idx in range(n_layers):
                    quant_this = l_idx in sel_set
                    mark_p = arm_dir / "marks" / f"done_L{l_idx:02d}.json"
                    binding_p = arm_dir / "marks" / f".resume_binding_L{l_idx:02d}.json"
                    codes_p = arm_dir / "codes" / f"codes_L{l_idx:02d}.npz"
                    costs_p = costs_dir / f"mckp_costs_L{l_idx:02d}.npz"
                    use_tr = dev.type == "cuda"

                    sb_l_sha = (
                        _sha256_file(
                            check_read_path(
                                ov_stage_b / f"dense_L{l_idx:02d}.safetensors",
                                allowed_r,
                                f"dense_L{l_idx:02d}",
                            )
                        )[:16]
                        if (use_seq_q and ov_stage_b is not None)
                        else None
                    )
                    if sb_l_sha is not None:
                        sb_l_shas.append(sb_l_sha)

                    fisher_sig = "none"
                    fp_l: Path | None = None
                    if (quant_this or use_seq_q) and (e_cfg.yaqa_fisher or e_cfg.cs_svh):
                        assert fisher_dir is not None
                        fp_l = check_read_path(
                            fisher_dir / "experts" / f"fisher_experts_L{l_idx:02d}.npz",
                            allowed_r,
                            f"fisher_experts_L{l_idx:02d}.npz",
                        )
                        if not fp_l.is_file():
                            raise FileNotFoundError(f"missing expert Fisher file: {fp_l}")
                        fisher_sig = _file_stat_sig(fp_l)

                    layer_resume_fp, strict_resume_fp = _build_layer_resume_fingerprints(
                        l_idx,
                        eff_arm=eff_arm,
                        e_cfg=e_cfg,
                        units_for_fp=int(pass1_units_by_layer[l_idx]),
                        ov_stage_b=ov_stage_b,
                        cal_audit=cal_audit,
                        fisher_sig=fisher_sig,
                        impl=impl,
                        fast_knobs=fast_knobs,
                        use_seq_q=use_seq_q,
                        bf16_source_sig=bf16_source_sig,
                        bf16_content_sig=bf16_content_sig,
                        seq_base_sig=seq_base_sig,
                        seq_upstream_sig=(
                            seq_state.upstream_sig if seq_state is not None else None
                        ),
                        sb_l_sha=sb_l_sha,
                        alloc_fp_extra=alloc_fp_extra,
                        ood_per_dom=int(ood_per_dom),
                        stop_after=stop_after,
                    )

                    resumed_rec, resumed_costs_sha = _try_resume_expert_layer(
                        l_idx,
                        run_pass2_cross_layer=run_pass2_cross_layer,
                        quant_this=quant_this,
                        force=force,
                        mark_p=mark_p,
                        binding_p=binding_p,
                        codes_p=codes_p,
                        costs_p=costs_p,
                        units_by_layer=units_by_layer,
                        layer_resume_fp=layer_resume_fp,
                        strict_resume_fp=strict_resume_fp,
                        bf16_source_sig=bf16_source_sig,
                        bf16_content_sig=bf16_content_sig,
                        ood_per_dom=int(ood_per_dom),
                        max_groups=int(e_cfg.max_groups),
                        pool_dir=pool_dir,
                    )

                    if (not quant_this) and use_seq_q and resumed_rec is None:
                        raise RuntimeError(
                            f"Sequential quantized-path propagation through skipped layer L{l_idx:02d} needs codes whose "
                            f"mark matches this run's resume fingerprint (0-ULP verified, same recipe); quantize L{l_idx:02d} "
                            f"too or fix layers"
                        )

                    need_quant_now = bool(quant_this and resumed_rec is None)
                    need_lw_full = bool(need_bf16_path or need_quant_now)
                    lw: dict[str, Any] | None = None
                    w_rtr_dev = None
                    if need_lw_full:
                        lw = capture.load_layer_to_device(bf_r, l_idx, model_cfg, torch, dev)
                        w_rtr_dev = lw["w_rtr"]
                    elif use_seq_q and l_idx < last_layer:
                        rtr_u16 = bf_r.read_tensor(
                            f"model.language_model.layers.{l_idx}.mlp.gate.weight", "BF16"
                        )
                        w_rtr_dev = capture._u16_to_bf16_tensor(rtr_u16, torch, dev)
                        del rtr_u16

                    mm_bf_t: Any = None
                    mm_q_t: Any = None
                    r_idx: Any = None
                    r_w: Any = None
                    cnts: Any = None
                    n_tok_l = 0
                    p1_w_gu_dev: Any = None
                    p1_w_dn_dev: Any = None
                    p1_sig: str | None = None

                    if need_bf16_path and (need_quant_now or l_idx < last_layer):
                        assert lw is not None and h_bf is not None
                        p_bf = ple_bf_u16 if l_idx == ple_layer_idx else None
                        if need_quant_now:
                            bf_moe, h_next_bf = capture.capture_layer_moe_inputs(
                                l_idx,
                                h_bf,
                                p_bf,
                                lw,
                                model_cfg,
                                torch,
                                dev,
                                mb=4,
                                delta=True,
                                use_triton=use_tr,
                                advance_hidden=(l_idx < last_layer),
                                in_place=True,
                            )
                            mm_bf_t = bf_moe.x_moe
                            if h_next_bf is not None:
                                h_bf = h_next_bf
                            if not use_seq_q:
                                mm_q_t = mm_bf_t
                                r_idx = bf_moe.r_idx
                                r_w = bf_moe.r_w
                                cnts = bf_moe.token_counts
                                n_tok_l = int(bf_moe.n_tokens)
                            del bf_moe, h_next_bf
                        elif l_idx < last_layer:
                            h_bf = capture.propagate_layer_u16(
                                l_idx,
                                h_bf,
                                p_bf,
                                lw,
                                model_cfg,
                                torch,
                                dev,
                                mb=4,
                                delta=True,
                                use_triton=use_tr,
                                in_place=True,
                            )
                        p_bf = None

                    q_lw_dev: dict[str, Any] | None = None
                    if use_seq_q and (need_quant_now or l_idx < last_layer):
                        assert seq_state is not None and w_rtr_dev is not None
                        seq_moe, q_lw_dev = seq.capture_and_advance_layer(
                            seq_state,
                            l_idx,
                            None,
                            w_rtr_bf16_dev=w_rtr_dev,
                            model_cfg=model_cfg,
                            override_stage_b_dir=ov_stage_b,
                            torch_mod=torch,
                            device=dev,
                            stq_cache=stq_cache,
                            mb=4,
                            use_triton=use_tr,
                            capture_moe=need_quant_now,
                            advance_hidden=False,
                            allowed_read_roots=allowed_r,
                        )
                        if seq_moe is not None:
                            mm_q_t = seq_moe.x_moe
                            r_idx = seq_moe.r_idx
                            r_w = seq_moe.r_w
                            cnts = seq_moe.token_counts
                            n_tok_l = int(seq_moe.n_tokens)
                        del seq_moe

                    if l_idx == ple_layer_idx:
                        ple_bf_u16 = None

                    if not quant_this:
                        layer_summaries[f"L{l_idx:02d}"] = {"skipped": True}
                    elif resumed_rec is not None:
                        assert resumed_costs_sha is not None
                        layer_summaries[f"L{l_idx:02d}"] = {
                            "resumed": True,
                            "used_units": resumed_rec["used_units"],
                            "n_groups": resumed_rec["n_groups"],
                            "codes_sha256": str(
                                resumed_rec.get("codes_sha256") or _sha256_file(codes_p)
                            ),
                            "resume_fingerprint": layer_resume_fp,
                            "costs_sha256": resumed_costs_sha,
                        }
                    else:
                        assert (
                            lw is not None
                            and mm_q_t is not None
                            and r_idx is not None
                            and r_w is not None
                            and cnts is not None
                        )
                        p1_w_gu_dev, p1_w_dn_dev, p1_sig = _quantize_and_record_expert_layer(
                            l_idx,
                            lw=lw,
                            mm_q_t=mm_q_t,
                            mm_bf_t=mm_bf_t,
                            r_idx=r_idx,
                            r_w=r_w,
                            cnts=cnts,
                            n_tok_l=n_tok_l,
                            offs=offs,
                            pairs=pairs,
                            rates_gu=rates_gu,
                            rates_dn=rates_dn,
                            quants_w15=quants_w15,
                            e_cfg=e_cfg,
                            fp_l=fp_l,
                            n_exp=n_exp,
                            d_hid=d_hid,
                            d_inter=d_inter,
                            impl=impl,
                            use_wstar=use_wstar,
                            use_seq_q=use_seq_q,
                            run_pass2_cross_layer=run_pass2_cross_layer,
                            run_inline_non_orig=run_inline_non_orig,
                            last_layer=last_layer,
                            sel_layers=sel_layers,
                            pass1_units_by_layer=pass1_units_by_layer,
                            units_by_layer=units_by_layer,
                            alloc_grid=alloc_grid,
                            cost_spec=cost_spec,
                            env_spec=env_spec,
                            ood_per_dom=int(ood_per_dom),
                            layer_resume_fp=layer_resume_fp,
                            strict_resume_fp=strict_resume_fp,
                            bf16_source_sig=bf16_source_sig,
                            bf16_content_sig=bf16_content_sig,
                            costs_dir=costs_dir,
                            stage_dir=stage_dir,
                            arm_dir=arm_dir,
                            out_p=out_p,
                            binding_p=binding_p,
                            eff_arm=eff_arm,
                            cand_root=cand_root,
                            allowed_w=allowed_w,
                            forbidden=forbidden,
                            torch_mod=torch,
                            dev=dev,
                            staged_meta=staged_meta,
                            layer_summaries=layer_summaries,
                            pool_dir=pool_dir,
                        )
                        mm_bf_t = None
                        mm_q_t = None
                        r_idx = None
                        r_w = None
                        cnts = None

                    if use_seq_q and l_idx < last_layer:
                        assert (
                            seq_state is not None and q_lw_dev is not None and w_rtr_dev is not None
                        )
                        _advance_seq_quant_layer(
                            l_idx,
                            seq_state=seq_state,
                            q_lw_dev=q_lw_dev,
                            w_rtr_dev=w_rtr_dev,
                            model_cfg=model_cfg,
                            stq_cache=stq_cache,
                            ple_layer_idx=ple_layer_idx,
                            run_pass2_cross_layer=run_pass2_cross_layer,
                            sb_l_sha=sb_l_sha,
                            codes_p=codes_p,
                            p1_w_gu_dev=p1_w_gu_dev,
                            p1_w_dn_dev=p1_w_dn_dev,
                            p1_sig=p1_sig,
                            torch_mod=torch,
                            dev=dev,
                            use_tr=use_tr,
                        )
                        p1_w_gu_dev = None
                        p1_w_dn_dev = None
                    if q_lw_dev is not None:
                        del q_lw_dev

                    if l_idx == ple_layer_idx:
                        ple_bf_u16 = None
                        if seq_state is not None:
                            seq_state.ple_q = None
                        gc.collect()
                        if mmap_dir is not None:
                            for pf in ("ple_bf.mmap", "ple_q.mmap"):
                                (mmap_dir / pf).unlink(missing_ok=True)
                    del lw, w_rtr_dev, mm_bf_t, mm_q_t, r_idx, r_w, cnts, p1_w_gu_dev, p1_w_dn_dev
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if l_idx >= last_layer:
                        break

                cross_layer_summary: dict[str, Any] | None = None
                if run_pass2_cross_layer:
                    assert cl_spec is not None and stage_dir is not None
                    units_by_layer, cross_layer_summary = _run_cross_layer_pass2(
                        cl_spec=cl_spec,
                        stage_dir=stage_dir,
                        costs_dir=costs_dir,
                        arm_dir=arm_dir,
                        out_p=out_p,
                        eff_arm=eff_arm,
                        n_layers=n_layers,
                        alloc_grid=alloc_grid,
                        cost_spec=cost_spec,
                        env_spec=env_spec,
                        rates_gu=rates_gu,
                        rates_dn=rates_dn,
                        staged_meta=staged_meta,
                        e_cfg=e_cfg,
                        use_seq_q=use_seq_q,
                        d_hid=d_hid,
                        d_inter=d_inter,
                        dev=dev,
                        bf16_source_sig=bf16_source_sig,
                        bf16_content_sig=bf16_content_sig,
                        ood_per_dom=int(ood_per_dom),
                        cand_root=cand_root,
                        allowed_r=allowed_r,
                        allowed_w=allowed_w,
                        forbidden=forbidden,
                        layer_summaries=layer_summaries,
                    )
            finally:
                if seq_state is not None:
                    seq_state.close()
                    seq_state = None
                h_bf = None
                ple_bf_u16 = None
                gc.collect()
                if mmap_dir is not None:
                    shutil.rmtree(mmap_dir, ignore_errors=True)
                if stage_dir is not None:
                    shutil.rmtree(stage_dir, ignore_errors=True)

        assert units_by_layer is not None
        return _write_experts_summary(
            arm_dir=arm_dir,
            eff_arm=eff_arm,
            e_cfg=e_cfg,
            alloc_grid=alloc_grid,
            cal_audit=cal_audit,
            bf16_source_sig=bf16_source_sig,
            use_seq_q=use_seq_q,
            seq_base_sig=seq_base_sig,
            ov_stage_b=ov_stage_b,
            sb_l_shas=sb_l_shas,
            impl=impl,
            sel_layers=sel_layers,
            units_by_layer=units_by_layer,
            layer_summaries=layer_summaries,
            cross_layer_summary=cross_layer_summary,
            t0=t0,
            be_before=be_before,
            stop_after=stop_after,
            cand_root=cand_root,
            allowed_w=allowed_w,
            forbidden=forbidden,
            pool_dir=pool_dir,
        )
