"""In-process Stage B and full export drivers (`run_stage_b`, `run_export`)."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from erallm_quant import calib, capture, dense, hessian, kernels, mckp
from erallm_quant._deps import require_torch
from erallm_quant.config import (
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
    default_export_job_dir,
    validate_safe_component,
)

from .calib_wiring import load_dense_calib_bundle
from .env_lock import _scoped_inproc_env, acquire_site_lock
from .repack import _UNSET


def run_stage_b(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    job_dir: str | Path | None = None,
    stage_a_dir: str | Path | None = None,
    acquire_lock: bool = False,
    validate_35b_geometry: bool = True,
    viterbi_backend: str = "auto",
    col_chunk: int = 8192,
    source_norms_already_folded: bool = False,
    assemble_shards: bool | None = None,
) -> dict[str, Any]:
    """Run Stage B dense/lm_head/MTP quantization + optional sharded assembly fully in process."""
    col_chunk = mckp._require_strict_int(col_chunk, "col_chunk", min_val=1)
    d_cfg = cfg.dense
    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    allowed_r = cfg.site_allowed_read_roots

    cand_root = cfg.launch.candidate_root
    if job_dir is None:
        job_p = check_write_path_strict(
            out_dir,
            candidate_root=cand_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
            field_name="job_dir",
        )
        out_p = check_write_path_strict(
            job_p / "out",
            candidate_root=cand_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
            field_name="out_dir",
        )
    else:
        job_p = check_write_path_strict(
            job_dir,
            candidate_root=cand_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
            field_name="job_dir",
        )
        out_p = check_write_path_strict(
            out_dir,
            candidate_root=cand_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
            field_name="out_dir",
        )

    eff_write_roots = tuple(allowed_w) or (
        Path(cfg.launch.candidate_root).expanduser().resolve(strict=False),
    )
    eff_sa = stage_a_dir if stage_a_dir is not None else d_cfg.stage_a_dir
    sa_p = check_read_path(check_not_tmp(eff_sa), allowed_r, "stage_a_dir")
    model_p = check_read_path(check_not_tmp(cfg.bf16_dir), allowed_r, "bf16_dir")
    infra_p = check_read_path(check_not_tmp(cfg.infra_dir), allowed_r, "infra_dir")
    pub_p = (
        check_read_path(check_not_tmp(cfg.calib.public_kld_npz), allowed_r, "calib.public_kld_npz")
        if cfg.calib.public_kld_npz is not None
        else None
    )
    ple_p = (
        check_read_path(check_not_tmp(d_cfg.ple_bin_path), allowed_r, "dense.ple_bin_path")
        if d_cfg.ple_bin_path is not None
        else None
    )

    with contextlib.ExitStack() as _run_stack:
        if acquire_lock:
            _run_stack.enter_context(acquire_site_lock(cfg))
        torch = require_torch()

        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "cfg.device='cuda' requested for in-process Stage B, but CUDA is unavailable"
            )
        dev = torch.device(cfg.device)
        hessian.enforce_tf32_off(torch)
        _run_stack.enter_context(_scoped_inproc_env(cfg, is_cuda=(dev.type == "cuda")))
        be_before = kernels.get_backend_usage()

        cfg_path = check_read_path(
            model_p / "config.json", allowed_r or (model_p,), "bf16_dir/config.json"
        )
        src_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model_cfg = (
            capture.validate_text_config(src_cfg)
            if validate_35b_geometry
            else dict(src_cfg["text_config"])
        )

        dense_fisher = (
            dense.load_dense_fisher_npz(d_cfg.dense_fisher_npz, allowed_read_roots=allowed_r)
            if d_cfg.dense_fisher_npz is not None
            else None
        )
        eff_assemble = (
            (not bool(d_cfg.no_assemble)) if assemble_shards is None else bool(assemble_shards)
        )
        policy = dense.DenseExportPolicy.from_dense_config(d_cfg)
        dense_cal_ov = load_dense_calib_bundle(cfg, pub_p, allowed_r)
        sb_read_roots = (*allowed_r, job_p, out_p) if allowed_r else ()

        res = dense.run_stage_b_trunk_and_assembly(
            model_dir=model_p,
            out_dir=out_p,
            job_dir=job_p,
            stage_a_dir=sa_p,
            cfg=model_cfg,
            src_cfg=src_cfg,
            expert_arm=d_cfg.expert_arm,
            ple_arm=d_cfg.ple_arm,
            embed_bits=int(d_cfg.embed_bits),
            mtp_expert_bpw=float(d_cfg.mtp_expert_bpw),
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=torch,
            device=dev,
            viterbi_backend=viterbi_backend,
            infra_dir=infra_p,
            calib_seqs=int(cfg.calib.dense_calib_seqs),
            col_chunk=int(col_chunk),
            source_norms_already_folded=bool(source_norms_already_folded),
            dense_fisher=dense_fisher,
            cs_eps=float(d_cfg.cs_eps),
            cs_mode=str(d_cfg.cs_mode),
            cs_max_block_rms=float(d_cfg.cs_max_block_rms),
            sequential_quant_path=bool(d_cfg.sequential_quant_path),
            affine_gptq=bool(d_cfg.affine_gptq),
            polish_scales=bool(d_cfg.polish_scales),
            ple_bin_path=ple_p,
            calib_selector=calib.CALIB_SELECTOR_V3,
            expert_max_k_override=int(d_cfg.expert_max_k),
            public_kld_npz=pub_p,
            assemble_shards=eff_assemble,
            allowed_read_roots=sb_read_roots,
            allowed_write_roots=eff_write_roots,
            allowed_cache_roots=cfg.site_allowed_cache_roots,
            policy=policy,
            calib_override=dense_cal_ov,
        )
        backends = kernels.backend_usage_delta(be_before)
        return {**res, "backends": backends}


def run_export(
    cfg: RecipeConfig,
    *,
    wave3_experts_dir: str | Path,
    out_dir: str | Path,
    job_dir: str | Path | None = None,
    expert_arm: str | None = None,
    ple_arm: str | None = None,
    reuse_ple_bin: str | Path | None = _UNSET,
    acquire_lock: bool = False,
    force: bool = False,
    validate_35b_geometry: bool = True,
    viterbi_backend: str = "auto",
    col_chunk: int = 8192,
    source_norms_already_folded: bool = False,
) -> dict[str, Any]:
    """Run budget-validated full native `erallm-checkpoint` v1 export fully in process."""
    col_chunk = mckp._require_strict_int(col_chunk, "col_chunk", min_val=1)
    cfg.validate_export_budget()
    d_cfg = cfg.dense
    eff_expert_arm = validate_safe_component(
        expert_arm if expert_arm is not None else d_cfg.expert_arm, "expert_arm"
    )
    eff_ple_arm = validate_safe_component(
        ple_arm if ple_arm is not None else d_cfg.ple_arm, "ple_arm"
    )
    eff_reuse_ple = d_cfg.ple_bin_path if reuse_ple_bin is _UNSET else reuse_ple_bin

    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    allowed_r = cfg.site_allowed_read_roots
    cand_root = cfg.launch.candidate_root
    out_p = check_write_path_strict(
        out_dir,
        candidate_root=cand_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
        field_name="out_dir",
    )
    job_p = check_write_path_strict(
        job_dir if job_dir is not None else default_export_job_dir(out_p),
        candidate_root=cand_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
        field_name="job_dir",
    )
    if job_p == out_p or job_p.is_relative_to(out_p):
        raise ValueError(
            f"job_dir {str(job_p)!r} must not be equal to or inside out_dir {str(out_p)!r}"
        )
    eff_write_roots = tuple(allowed_w) or (
        Path(cfg.launch.candidate_root).expanduser().resolve(strict=False),
    )

    with contextlib.ExitStack() as _run_stack:
        if acquire_lock:
            _run_stack.enter_context(acquire_site_lock(cfg))
        torch = require_torch()

        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "cfg.device='cuda' requested for in-process export, but CUDA is unavailable"
            )
        dev = torch.device(cfg.device)
        hessian.enforce_tf32_off(torch)
        _run_stack.enter_context(_scoped_inproc_env(cfg, is_cuda=(dev.type == "cuda")))
        be_before = kernels.get_backend_usage()

        policy = dense.DenseExportPolicy.from_dense_config(d_cfg)
        pub_p = (
            check_read_path(
                check_not_tmp(cfg.calib.public_kld_npz), allowed_r, "calib.public_kld_npz"
            )
            if cfg.calib.public_kld_npz is not None
            else None
        )
        dense_cal_ov = load_dense_calib_bundle(cfg, pub_p, allowed_r)
        res = dense.run_export_inprocess(
            bf16_dir=cfg.bf16_dir,
            infra_dir=cfg.infra_dir,
            wave3_experts_dir=wave3_experts_dir,
            job_dir=job_p,
            out_dir=out_p,
            expert_arm=eff_expert_arm,
            ple_arm=eff_ple_arm,
            embed_bits=int(d_cfg.embed_bits),
            mtp_expert_bpw=float(d_cfg.mtp_expert_bpw),
            expert_max_k=int(d_cfg.expert_max_k),
            calib_seqs=int(cfg.calib.dense_calib_seqs),
            dense_fisher_npz=d_cfg.dense_fisher_npz,
            cs_eps=float(d_cfg.cs_eps),
            cs_mode=str(d_cfg.cs_mode),
            cs_max_block_rms=float(d_cfg.cs_max_block_rms),
            sequential_quant_path=bool(d_cfg.sequential_quant_path),
            affine_gptq=bool(d_cfg.affine_gptq),
            polish_scales=bool(d_cfg.polish_scales),
            public_kld_npz=cfg.calib.public_kld_npz,
            reuse_ple_bin=eff_reuse_ple,
            stage_c_before_stage_b=bool(d_cfg.stage_c_before_stage_b),
            budget=cfg.budget,
            force=bool(force),
            device=cfg.device,
            viterbi_backend=viterbi_backend,
            col_chunk=int(col_chunk),
            source_norms_already_folded=bool(source_norms_already_folded),
            validate_35b_geometry=validate_35b_geometry,
            allowed_read_roots=allowed_r,
            allowed_write_roots=eff_write_roots,
            allowed_cache_roots=cfg.site_allowed_cache_roots,
            policy=policy,
            calib_override=dense_cal_ov,
        )
        backends = kernels.backend_usage_delta(be_before)
        return {**res, "backends": backends}
