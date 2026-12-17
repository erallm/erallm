"""Dense Fisher validation, atomic checkpoint publish, `run_export_inprocess`, and `run_stage_b`."""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import calib, capture, export, hessian
from erallm_quant._deps import require_torch
from erallm_quant.config import (
    BudgetConfig,
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    validate_safe_component,
)
from erallm_quant.export import (
    PLE_ARM_META,
    atomic_copy_file,
    atomic_write_json,
    parse_and_verify_q4ples1_bin,
    run_stage_c_ple,
    verify_exported_checkpoint,
)

from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy, ple_arm_for_bits
from .stage_a import run_stage_a_experts
from .stage_b import run_stage_b_trunk_and_assembly


def expected_dense_fisher_shapes(
    cfg: dict[str, Any],
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """Return `(required_shapes, optional_shapes)` for dense CS Fisher vectors."""
    nl = int(cfg["num_hidden_layers"])
    layer_types = list(cfg["layer_types"])
    if len(layer_types) != nl:
        raise ValueError(f"cfg.layer_types len {len(layer_types)} != num_hidden_layers {nl}")
    d = int(cfg["hidden_size"])
    v = int(cfg["vocab_size"])
    sh_i = int(cfg["shared_expert_intermediate_size"])
    gdn_vd = int(cfg["linear_num_value_heads"]) * int(cfg["linear_value_head_dim"])
    gdn_ch = 2 * int(cfg["linear_num_key_heads"]) * int(cfg["linear_key_head_dim"]) + gdn_vd
    qsa_out = int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    qsa_qrows = 2 * qsa_out
    qsa_kvrows = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    idx_out = (int(cfg["indexer_n_heads"]) + int(cfg["indexer_kv_heads"])) * int(
        cfg["indexer_head_dim"]
    )

    req: dict[str, tuple[int, ...]] = {}
    opt: dict[str, tuple[int, ...]] = {}
    for l_idx in range(nl):
        pfx = f"L{l_idx:02d}."
        if layer_types[l_idx] == "linear_attention":
            req[f"{pfx}linear_attn.in_proj_qkv"] = (gdn_ch,)
            req[f"{pfx}linear_attn.in_proj_z"] = (gdn_vd,)
            req[f"{pfx}linear_attn.out_proj"] = (d,)
        else:
            req[f"{pfx}self_attn.q_proj"] = (qsa_qrows,)
            req[f"{pfx}self_attn.k_proj"] = (qsa_kvrows,)
            req[f"{pfx}self_attn.v_proj"] = (qsa_kvrows,)
            req[f"{pfx}self_attn.o_proj"] = (d,)
            opt[f"{pfx}self_attn.indexer.index_qk_proj"] = (idx_out,)
        req[f"{pfx}mlp.shared_expert.gate_proj"] = (sh_i,)
        req[f"{pfx}mlp.shared_expert.up_proj"] = (sh_i,)
        req[f"{pfx}mlp.shared_expert.down_proj"] = (d,)
    req["lm_head"] = (v,)
    return req, opt


def validate_dense_fisher(dense_fisher: Mapping[str, Any], cfg: dict[str, Any]) -> None:
    """Hard-check required dense Fisher keys, exact 1D output shapes, finiteness, and non-negativity."""
    req, opt = expected_dense_fisher_shapes(cfg)
    missing = [k for k in sorted(req) if k not in dense_fisher]
    if missing:
        raise KeyError(
            f"dense_fisher missing {len(missing)} required keys (first 8: {missing[:8]})"
        )
    for k, exp_shape in (*req.items(), *opt.items()):
        if k not in dense_fisher:
            continue
        arr = np.asarray(dense_fisher[k], dtype=np.float64)
        if tuple(int(x) for x in arr.shape) != exp_shape:
            raise ValueError(
                f"dense_fisher[{k!r}] shape {tuple(arr.shape)} != expected {exp_shape}"
            )
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"dense_fisher[{k!r}] contains non-finite values")
        if bool((arr < 0.0).any()):
            raise ValueError(
                f"dense_fisher[{k!r}] contains negative values (min={float(arr.min())})"
            )
    for k, v in dense_fisher.items():
        if k in req or k in opt:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"dense_fisher[{k!r}] contains non-finite values")
        if bool((arr < 0.0).any()):
            raise ValueError(
                f"dense_fisher[{k!r}] contains negative values (min={float(arr.min())})"
            )


def load_dense_fisher_npz(
    path: str | Path,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> dict[str, np.ndarray]:
    """Load `dense_fisher_npz` with resolved read-root check and strict finiteness/non-negativity validation."""
    fp = check_read_path(check_not_tmp(path), allowed_read_roots, "dense_fisher_npz")
    if not fp.is_file():
        raise FileNotFoundError(f"dense_fisher_npz not found: {fp}")
    out: dict[str, np.ndarray] = {}
    with np.load(fp, allow_pickle=False) as fz:
        for k in fz.files:
            arr = np.asarray(fz[k], dtype=np.float64)
            if not np.isfinite(arr).all():
                raise FloatingPointError(f"dense_fisher_npz[{k!r}] contains non-finite values")
            if bool((arr < 0.0).any()):
                raise ValueError(f"dense_fisher_npz[{k!r}] contains negative values")
            out[k] = arr
    return out


logger = logging.getLogger("erallm_quant.dense")
_LINUX_AT_FDCWD = -100
_LINUX_RENAME_EXCHANGE = 2
_DARWIN_RENAME_SWAP = 0x00000002
_SWAP_UNSUPPORTED_ERRNOS = frozenset(
    {
        errno.ENOSYS,
        errno.EINVAL,
        errno.EOPNOTSUPP,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


def _atomic_exchange_dirs(src: Path, dst: Path) -> str:
    """Atomically exchange two existing directories via Linux renameat2 or macOS renamex_np."""
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            raise OSError(errno.ENOSYS, "libc missing renameat2")
        if hasattr(fn, "argtypes"):
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(_LINUX_AT_FDCWD, src_b, _LINUX_AT_FDCWD, dst_b, _LINUX_RENAME_EXCHANGE))
        if rc != 0:
            err = ctypes.get_errno() or errno.EIO
            raise OSError(err, os.strerror(err), str(src), None, str(dst))
        return "renameat2"
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            raise OSError(errno.ENOSYS, "libc missing renamex_np")
        if hasattr(fn, "argtypes"):
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(src_b, dst_b, _DARWIN_RENAME_SWAP))
        if rc != 0:
            err = ctypes.get_errno() or errno.EIO
            raise OSError(err, os.strerror(err), str(src), None, str(dst))
        return "renamex_np"
    raise OSError(
        errno.ENOSYS, f"atomic directory exchange unsupported on platform {sys.platform!r}"
    )


def _rewrite_staged_paths(obj: Any, stage_out_p: Path, out_p: Path) -> Any:
    """Rewrite any staged checkpoint path references in an export report to final `out_p`."""
    stage_prefixes = tuple(
        dict.fromkeys((str(stage_out_p), str(stage_out_p.resolve(strict=False))))
    )
    out_str = str(out_p)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            for sp in stage_prefixes:
                if node == sp:
                    return out_str
                if node.startswith(sp + os.sep):
                    return out_str + node[len(sp) :]
            return node
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, tuple):
            return tuple(_walk(v) for v in node)
        return node

    return _walk(obj)


def _publish_staged_checkpoint(stage_out_p: Path, out_p: Path, *, force: bool = False) -> str:
    """Publish a verified staged checkpoint dir into `out_p`."""
    if out_p.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_p}")
    if not out_p.exists():
        os.replace(stage_out_p, out_p)
        return "rename_new"
    if not out_p.is_dir():
        raise ValueError(f"out_dir exists and is not a directory: {out_p}")
    if not any(out_p.iterdir()):
        out_p.rmdir()
        os.replace(stage_out_p, out_p)
        return "replace_empty"
    if not force:
        raise FileExistsError(
            f"refusing to overwrite existing non-empty export dir without force=True: {out_p}"
        )
    try:
        method = _atomic_exchange_dirs(stage_out_p, out_p)
    except OSError as exc:
        if exc.errno not in _SWAP_UNSUPPORTED_ERRNOS:
            raise
        logger.warning(
            "atomic directory exchange unavailable (%s); falling back to non-atomic two-step rename for %s",
            exc,
            out_p,
        )
        backup_parent = Path(tempfile.mkdtemp(prefix=f".{out_p.name}.prev.", dir=str(out_p.parent)))
        os.chmod(backup_parent, 0o700)
        backup_p = backup_parent / "old"
        try:
            os.rename(out_p, backup_p)
        except BaseException:
            shutil.rmtree(backup_parent, ignore_errors=True)
            raise
        try:
            os.rename(stage_out_p, out_p)
        except BaseException as pub_exc:
            try:
                os.rename(backup_p, out_p)
            except BaseException as rb_exc:
                raise RuntimeError(
                    f"failed to publish staged checkpoint to {out_p} "
                    f"({type(pub_exc).__name__}: {pub_exc}) and rollback from backup "
                    f"{backup_p} also failed ({type(rb_exc).__name__}: {rb_exc}); "
                    f"previous checkpoint preserved at {backup_p}"
                ) from pub_exc
            shutil.rmtree(backup_parent, ignore_errors=True)
            raise
        shutil.rmtree(backup_parent, ignore_errors=True)
        return "fallback_two_step_rename"
    shutil.rmtree(stage_out_p, ignore_errors=True)
    return method


def run_export_inprocess(
    *,
    bf16_dir: str | Path,
    infra_dir: str | Path,
    wave3_experts_dir: str | Path,
    job_dir: str | Path,
    out_dir: str | Path,
    expert_arm: str,
    ple_arm: str,
    embed_bits: int = 8,
    mtp_expert_bpw: float = 4.0,
    expert_max_k: int = 6,
    calib_seqs: int = 588,
    dense_fisher_npz: str | Path | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    sequential_quant_path: bool = False,
    affine_gptq: bool = False,
    polish_scales: bool = False,
    public_kld_npz: str | Path | None = None,
    reuse_ple_bin: str | Path | None = None,
    stage_c_before_stage_b: bool = False,
    budget: BudgetConfig | None = None,
    force: bool = False,
    device: str = "cuda",
    viterbi_backend: str = "auto",
    col_chunk: int = 8192,
    source_norms_already_folded: bool = False,
    validate_35b_geometry: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    allowed_cache_roots: Iterable[str | Path] = (),
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
    calib_bundle: str | Path | None = None,
) -> dict[str, Any]:
    """Run full native `erallm-checkpoint` v1 export in process (Stages A, B, C, manifest, Stage D)."""
    torch = require_torch()
    _seen_roots: dict[int, tuple[str | Path, ...]] = {}

    def _mat(it: Iterable[str | Path]) -> tuple[str | Path, ...]:
        k = id(it)
        if k not in _seen_roots:
            _seen_roots[k] = tuple(it)
        return _seen_roots[k]

    allowed_read_roots = _mat(allowed_read_roots)
    allowed_write_roots = _mat(allowed_write_roots)
    allowed_cache_roots = _mat(allowed_cache_roots)

    validate_safe_component(expert_arm, "expert_arm")
    validate_safe_component(ple_arm, "ple_arm")
    if policy.ple_bits is not None:
        exp_ple_arm = ple_arm_for_bits(policy.ple_bits)
        if ple_arm != exp_ple_arm:
            raise ValueError(
                f"ple_arm={ple_arm!r} conflicts with policy.ple_bits={policy.ple_bits} (expected {exp_ple_arm!r})"
            )
        if reuse_ple_bin:
            rp_pre = check_read_path(
                check_not_tmp(reuse_ple_bin), allowed_read_roots, "reuse_ple_bin"
            )
            parse_and_verify_q4ples1_bin(
                rp_pre,
                expected_code_bits=int(PLE_ARM_META[ple_arm]["code_bits"]),
                allowed_read_roots=allowed_read_roots,
            )
    if isinstance(embed_bits, bool) or not isinstance(embed_bits, int) or embed_bits != 8:
        raise ValueError(f"embed_bits must be integer 8, got {embed_bits!r}")
    if isinstance(calib_seqs, bool) or not isinstance(calib_seqs, int) or calib_seqs < 0:
        raise ValueError(f"calib_seqs must be a non-negative int, got {calib_seqs!r}")
    if budget is not None and calib_seqs < budget.min_calib_seqs:
        raise ValueError(f"calib_seqs={calib_seqs} < budget.min_calib_seqs={budget.min_calib_seqs}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' requested for run_export_inprocess, but CUDA is unavailable"
        )
    dev = torch.device(device)
    hessian.enforce_tf32_off(torch)

    model_p = check_read_path(check_not_tmp(bf16_dir), allowed_read_roots, "bf16_dir")
    w3_p = check_read_path(
        check_not_tmp(wave3_experts_dir), allowed_read_roots, "wave3_experts_dir"
    )
    infra_p = check_read_path(check_not_tmp(infra_dir), allowed_read_roots, "infra_dir")
    job_p = export._check_write_roots(Path(job_dir), allowed_write_roots)
    out_p = export._check_write_roots(Path(out_dir), allowed_write_roots)
    if job_p == out_p or job_p.is_relative_to(out_p):
        raise ValueError(
            f"job_dir {str(job_p)!r} must not be equal to or inside out_dir {str(out_p)!r}"
        )
    if out_p.exists():
        if not out_p.is_dir():
            raise ValueError(f"out_dir exists and is not a directory: {out_p}")
        if any(out_p.iterdir()) and not force:
            raise FileExistsError(
                f"refusing to overwrite existing non-empty export dir without force=True: {out_p}"
            )

    cfg_p = check_read_path(
        model_p / "config.json",
        tuple(allowed_read_roots) or (model_p,),
        "bf16_dir/config.json",
    )
    src_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg = (
        capture.validate_text_config(src_cfg)
        if validate_35b_geometry
        else dict(src_cfg["text_config"])
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    stage_out_p = Path(tempfile.mkdtemp(prefix=f".{out_p.name}.staging.", dir=str(out_p.parent)))
    stage_out_p = export._check_write_roots(stage_out_p, allowed_write_roots)

    try:
        stage_a_dir = job_p / "stage_a"
        sa = run_stage_a_experts(
            wave1_dir=w3_p,
            expert_arm=expert_arm,
            stage_a_dir=stage_a_dir,
            cfg=cfg,
            torch_mod=torch,
            device=dev,
            allowed_read_roots=allowed_read_roots,
            allowed_write_roots=allowed_write_roots,
        )
        dense_fisher = (
            load_dense_fisher_npz(dense_fisher_npz, allowed_read_roots=allowed_read_roots)
            if dense_fisher_npz
            else None
        )
        if dense_fisher is not None:
            validate_dense_fisher(dense_fisher, cfg)

        sb_read_roots = (*allowed_read_roots, job_p, stage_out_p) if allowed_read_roots else ()
        run_c_first = bool(stage_c_before_stage_b) and not bool(reuse_ple_bin)

        sc: dict[str, Any] | None = None
        if run_c_first:
            sc = run_stage_c_ple(
                model_dir=model_p,
                out_dir=stage_out_p,
                job_dir=job_p,
                ple_arm=ple_arm,
                device_str=str(dev),
                infra_dir=(infra_p if validate_35b_geometry else None),
                validate_35b_geometry=validate_35b_geometry,
                allowed_read_roots=allowed_read_roots,
                allowed_write_roots=allowed_write_roots,
                allowed_cache_roots=allowed_cache_roots,
            )
            eff_ple_bin_for_sb: Path | None = stage_out_p / "ple_table.bin"
        else:
            eff_ple_bin_for_sb = Path(reuse_ple_bin) if reuse_ple_bin else None

        sb = run_stage_b_trunk_and_assembly(
            model_dir=model_p,
            out_dir=stage_out_p,
            job_dir=job_p,
            stage_a_dir=stage_a_dir,
            cfg=cfg,
            src_cfg=src_cfg,
            expert_arm=expert_arm,
            ple_arm=ple_arm,
            embed_bits=int(embed_bits),
            mtp_expert_bpw=float(mtp_expert_bpw),
            mtp_layer0_dense="stq_k6",
            max_shard_gb=4.0,
            torch_mod=torch,
            device=dev,
            viterbi_backend=viterbi_backend,
            infra_dir=infra_p,
            calib_seqs=int(calib_seqs),
            col_chunk=int(col_chunk),
            source_norms_already_folded=bool(source_norms_already_folded),
            dense_fisher=dense_fisher,
            cs_eps=float(cs_eps),
            cs_mode=str(cs_mode),
            cs_max_block_rms=float(cs_max_block_rms),
            sequential_quant_path=bool(sequential_quant_path),
            affine_gptq=bool(affine_gptq),
            polish_scales=bool(polish_scales),
            ple_bin_path=eff_ple_bin_for_sb,
            calib_selector=calib.CALIB_SELECTOR_V3,
            expert_max_k_override=int(expert_max_k),
            public_kld_npz=(Path(public_kld_npz) if public_kld_npz else None),
            assemble_shards=True,
            allowed_read_roots=sb_read_roots,
            allowed_write_roots=allowed_write_roots,
            allowed_cache_roots=allowed_cache_roots,
            emit_manifest=bool(run_c_first),
            policy=policy,
            calib_bundle=calib_bundle,
            calib_read_roots=allowed_read_roots,
        )

        max_active_gib = budget.max_active_non_ple_gib if budget is not None else None
        max_total_gib = budget.max_total_gib if budget is not None else None

        if not run_c_first:
            if reuse_ple_bin:
                rp = check_read_path(
                    check_not_tmp(reuse_ple_bin), allowed_read_roots, "reuse_ple_bin"
                )
                atomic_copy_file(
                    rp,
                    stage_out_p / "ple_table.bin",
                    allowed_read_roots=allowed_read_roots,
                    allowed_write_roots=allowed_write_roots,
                )
                sc = {"stage": "C", "reused_from": str(rp)}
            else:
                sc = run_stage_c_ple(
                    model_dir=model_p,
                    out_dir=stage_out_p,
                    job_dir=job_p,
                    ple_arm=ple_arm,
                    device_str=str(dev),
                    infra_dir=(infra_p if validate_35b_geometry else None),
                    validate_35b_geometry=validate_35b_geometry,
                    allowed_read_roots=allowed_read_roots,
                    allowed_write_roots=allowed_write_roots,
                    allowed_cache_roots=allowed_cache_roots,
                )
            arch_id = str(src_cfg.get("model_type") or cfg.get("model_type") or "erallm_moe")
            eos_ids = export.resolve_eos_token_ids(
                src_cfg,
                model_dir=model_p,
                allowed_read_roots=((*allowed_read_roots, model_p) if allowed_read_roots else ()),
            )
            topo = export.build_architecture_topology(
                cfg, src_cfg=src_cfg, norm_convention=policy.norm_convention
            )
            aff_specs = export.expected_affine_specs(
                cfg,
                embed_bits=int(embed_bits),
                mtp_layer0_dense="stq_k6",
                trunk_codec=policy.trunk_codec,
                trunk_group_size=policy.trunk_group_size,
                lm_head_codec=policy.lm_head_codec,
                lm_head_group_size=policy.lm_head_group_size,
                bf16_prefix_layers=policy.bf16_prefix_layers,
                aux_codec=policy.aux_codec,
                aux_group_size=policy.aux_group_size,
            )
            man_path, man_obj = export.write_and_validate_checkpoint_manifest(
                stage_out_p,
                architecture_id=arch_id,
                num_layers=int(cfg["num_hidden_layers"]),
                hidden_size=int(cfg["hidden_size"]),
                eos_token_ids=eos_ids,
                topology=topo,
                affine_specs=aff_specs,
                ple_file="ple_table.bin",
                require_ple=True,
                allowed_read_roots=(
                    (*allowed_read_roots, stage_out_p) if allowed_read_roots else ()
                ),
                allowed_write_roots=allowed_write_roots,
            )
            sb["manifest"] = {
                "path": str(man_path),
                "format": man_obj.format,
                "format_version": man_obj.format_version,
                "tensor_count": len(man_obj.tensors),
                "aux_containers": sorted(man_obj.aux_containers.keys()),
            }

        sd = verify_exported_checkpoint(
            stage_out_p,
            max_active_non_ple_gib=max_active_gib,
            max_total_gib=max_total_gib,
            require_ple=True,
            write_summary=False,
            reported_out_dir=out_p,
            allowed_read_roots=((*allowed_read_roots, stage_out_p) if allowed_read_roots else ()),
            allowed_write_roots=allowed_write_roots,
        )
        res: dict[str, Any] = _rewrite_staged_paths(
            {
                "mode": "export",
                "stage_a": sa,
                "stage_b": sb,
                "stage_c": sc,
                "stage_d": sd,
                **({"stage_c_before_stage_b": True} if stage_c_before_stage_b else {}),
            },
            stage_out_p,
            out_p,
        )
        atomic_write_json(
            job_p / "export_report.json",
            res,
            ensure_ascii=False,
            trailing_newline=True,
            allowed_write_roots=allowed_write_roots,
        )

        _publish_staged_checkpoint(stage_out_p, out_p, force=bool(force))
        return res
    except BaseException:
        shutil.rmtree(stage_out_p, ignore_errors=True)
        raise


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
    """Run Stage B fully in process via `erallm_quant.driver.run_stage_b`."""
    from erallm_quant import driver

    return driver.run_stage_b(
        cfg,
        out_dir=out_dir,
        job_dir=job_dir,
        stage_a_dir=stage_a_dir,
        acquire_lock=acquire_lock,
        validate_35b_geometry=validate_35b_geometry,
        viterbi_backend=viterbi_backend,
        col_chunk=col_chunk,
        source_norms_already_folded=source_norms_already_folded,
        assemble_shards=assemble_shards,
    )
