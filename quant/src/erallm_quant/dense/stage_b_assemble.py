"""Stage B resume-signature builders and shard assembly / manifest emission helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import CODEC_ID
from erallm_quant import calib, export
from erallm_quant.calib_bundle import load_dense_calib_bundle_from_path
from erallm_quant.config import check_not_tmp, check_read_path
from erallm_quant.export import (
    TRELLIS_W15_DIGEST,
    atomic_write_json,
    ensure_tokenizer_and_aux_files,
    read_all_tensors_raw,
)

from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy
from .resume_io import _select_calib_sequences


def _prepare_stage_b_calib(
    *,
    stage_b_dir: Path,
    use_calib: bool,
    calib_seqs: int,
    calib_selector: str,
    calib_bundle: str | Path | None,
    infra_dir: Path | None,
    public_kld_npz: Path | None,
    allowed_read_roots: tuple[str | Path, ...],
    calib_read_roots: tuple[str | Path, ...] | None,
    allowed_write_roots: tuple[str | Path, ...],
) -> tuple[np.ndarray | None, dict[str, Any] | None, int, str | None]:
    """Select and audit Stage B calibration sequences, returning `(ids, audit, eff_count, digest)`."""
    if not use_calib:
        return None, None, 0, None
    if calib_bundle is not None:
        eff_cal_roots = allowed_read_roots if calib_read_roots is None else calib_read_roots
        cal_ids_pre, calib_audit = load_dense_calib_bundle_from_path(
            calib_bundle, int(calib_seqs), public_kld_npz, eff_cal_roots
        )
        eff_calib_seqs, calib_digest = int(cal_ids_pre.shape[0]), str(calib_audit["calib_digest"])
    else:
        assert infra_dir is not None
        id_p = check_read_path(check_not_tmp(infra_dir), allowed_read_roots, "infra_dir")
        pub_p = (
            check_read_path(check_not_tmp(public_kld_npz), allowed_read_roots, "public_kld_npz")
            if public_kld_npz is not None
            else None
        )
        if calib_selector == calib.CALIB_SELECTOR_V3:
            cal_ids_pre, calib_audit = calib.select_calib_sequences_audited(
                id_p,
                calib_seqs,
                window_len=512,
                public_kld_npz=pub_p,
                allowed_read_roots=allowed_read_roots,
            )
            if not isinstance(calib_audit, dict):
                raise ValueError("select_calib_sequences_audited must return a dict calib_audit")
            if calib_audit.get("zero_leakage_verified") is not True:
                raise ValueError(
                    "Stage B calibration audit failed: zero_leakage_verified is not True"
                )
            if (
                pub_p is not None
                and calib_audit.get("public_kld_zero_overlap_verified") is not True
            ):
                raise ValueError(
                    "Stage B calibration audit failed: public_kld_zero_overlap_verified is not True"
                )
            calib_digest = hashlib.sha256(
                np.ascontiguousarray(cal_ids_pre, dtype=np.int64).tobytes()
            ).hexdigest()[:16]
            if str(calib_audit.get("calib_digest")) != calib_digest:
                raise ValueError(
                    f"Stage B calibration digest mismatch: audit={calib_audit.get('calib_digest')!r} != actual={calib_digest!r}"
                )
            eff_calib_seqs = int(calib_audit["total_seqs"])
        else:
            cal_ids_pre = _select_calib_sequences(
                id_p, calib_seqs, allowed_read_roots=allowed_read_roots
            )
            calib_audit = None
            eff_calib_seqs = int(cal_ids_pre.shape[0])
            calib_digest = hashlib.sha256(
                np.ascontiguousarray(cal_ids_pre, dtype=np.int64).tobytes()
            ).hexdigest()[:16]
    if calib_audit is not None:
        atomic_write_json(
            stage_b_dir / "calib_audit.json", calib_audit, allowed_write_roots=allowed_write_roots
        )
    return cal_ids_pre, calib_audit, eff_calib_seqs, calib_digest


def _compute_stage_b_resume_sigs(
    *,
    n_layers: int,
    bf16_sig: str,
    embed_bits: int,
    col_chunk: int,
    mtp_expert_bpw: float,
    mtp_layer0_dense: str,
    source_norms_already_folded: bool,
    use_calib: bool,
    eff_calib_seqs: int,
    calib_selector: str,
    calib_digest: str | None,
    layer_fisher_digests: list[str | None],
    root_fisher_digest: str | None,
    use_cs_root: bool,
    cs_eps: float,
    cs_mode: str,
    cs_max_block_rms: float,
    sequential_quant_path: bool,
    affine_gptq: bool,
    polish_scales: bool,
    perm_shas: list[str],
    stage_a_sigs: list[str | None],
    stage_a_all_sig: str | None,
    ple_bin_sig: str | None,
    ple_strict_sig: str | None,
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> tuple[list[str | None], str | None, list[str], str, str]:
    layer_upstream_sigs: list[str | None] = [None] * n_layers
    root_upstream_sig: str | None = None
    pol_global_tag = (
        f"|pol={policy.root_policy_sig()}" if policy.root_policy_sig() is not None else ""
    )
    if sequential_quant_path:
        cur_sig = hashlib.sha256(
            f"embed={embed_bits}|ple={ple_bin_sig}|cal={calib_selector}:{eff_calib_seqs}:{calib_digest}"
            f"|folded={source_norms_already_folded}|gptq={affine_gptq}|pol={polish_scales}{pol_global_tag}".encode()
        ).hexdigest()[:16]
        for l_idx in range(n_layers):
            layer_upstream_sigs[l_idx] = cur_sig
            l_cs_used = layer_fisher_digests[l_idx] is not None
            l_cs_str = (
                f"{layer_fisher_digests[l_idx]}:{cs_mode}:{cs_eps}:{cs_max_block_rms if str(cs_mode) == 'global_capped' else 'na'}"
                if l_cs_used
                else "none"
            )
            l_pol_sig = policy.layer_policy_sig(l_idx)
            l_pol_tag = f"|lpol={l_pol_sig}" if l_pol_sig is not None else ""
            cur_sig = hashlib.sha256(
                f"{cur_sig}|L{l_idx:02d}|perm={perm_shas[l_idx]}|sa={stage_a_sigs[l_idx]}|cs={l_cs_str}{l_pol_tag}".encode()
            ).hexdigest()[:16]
        root_upstream_sig = cur_sig

    common_codec: dict[str, Any] = {
        "bf16_sig": bf16_sig,
        "trellis_digest": TRELLIS_W15_DIGEST,
        "dense_rate_n": 96,
        "source_norms_already_folded": bool(source_norms_already_folded),
        "calibrated": bool(use_calib),
        "calib_seqs": (eff_calib_seqs if use_calib else 0),
        "calib_selector": (calib_selector if use_calib else None),
        "calib_digest": (calib_digest if use_calib else None),
        "sequential_quant_path": bool(sequential_quant_path),
        "affine_gptq": bool(affine_gptq),
        "polish_scales": bool(polish_scales),
        "ple_strict_sig": ple_strict_sig,
    }

    def _codec_sig(
        use_cs: bool,
        fisher_dig: str | None,
        upstream_sig: str | None,
        pol_sig: str | None,
        extra: dict[str, Any],
    ) -> str:
        payload = {
            **common_codec,
            **extra,
            "cs_svh": bool(use_cs),
            "fisher_digest": fisher_dig,
            "cs_eps": (float(cs_eps) if use_cs else None),
            "cs_mode": (str(cs_mode) if use_cs else None),
            "cs_max_block_rms": (
                float(cs_max_block_rms) if (use_cs and str(cs_mode) == "global_capped") else None
            ),
            "upstream_sig": upstream_sig,
            **({"policy_sig": pol_sig} if pol_sig is not None else {}),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]

    layer_codec_sigs = [
        _codec_sig(
            layer_fisher_digests[l_idx] is not None,
            layer_fisher_digests[l_idx],
            layer_upstream_sigs[l_idx],
            policy.layer_policy_sig(l_idx),
            {
                "layer": int(l_idx),
                "perm_sha256": perm_shas[l_idx],
                "stage_a_sig": (stage_a_sigs[l_idx] if sequential_quant_path else None),
            },
        )
        for l_idx in range(n_layers)
    ]
    root_codec_sig = _codec_sig(
        bool(use_cs_root),
        root_fisher_digest,
        root_upstream_sig,
        policy.root_policy_sig(),
        {
            "embed_bits": int(embed_bits),
            "col_chunk": int(col_chunk),
            "stage_a_all_sig": (stage_a_all_sig if sequential_quant_path else None),
        },
    )
    mtp_pol = policy.mtp_policy_sig()
    mtp_codec_sig = hashlib.sha256(
        json.dumps(
            {
                "bf16_sig": bf16_sig,
                "trellis_digest": TRELLIS_W15_DIGEST,
                "dense_rate_n": 96,
                "mtp_expert_bpw": float(mtp_expert_bpw),
                "mtp_layer0_dense": str(mtp_layer0_dense),
                "source_norms_already_folded": bool(source_norms_already_folded),
                **({"policy_sig": mtp_pol} if mtp_pol is not None else {}),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
    return layer_upstream_sigs, root_upstream_sig, layer_codec_sigs, root_codec_sig, mtp_codec_sig


def _assemble_stage_b_shards(
    *,
    md: Path,
    out_dir: Path,
    job_dir: Path,
    sa_dir: Path,
    stage_b_dir: Path,
    n_layers: int,
    cfg: dict[str, Any],
    src_cfg: dict[str, Any],
    embed_bits: int,
    mtp_layer0_dense: str,
    max_shard_gb: float,
    tokenizer_src_dir: Path | None,
    emit_manifest: bool,
    stage_read_roots: Iterable[str | Path],
    model_read_roots: Iterable[str | Path],
    allowed_read_roots: Iterable[str | Path],
    allowed_write_roots: Iterable[str | Path],
    writer_cls: Any,
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    od = export._check_write_roots(Path(out_dir), allowed_write_roots)
    shard_meta = {"format": "pt", "codec": CODEC_ID}
    writer = writer_cls(
        od,
        max_shard_gb=max_shard_gb,
        metadata=shard_meta,
        allowed_write_roots=allowed_write_roots,
    )
    try:
        writer.add_group(
            read_all_tensors_raw(
                stage_b_dir / "root.safetensors", allowed_read_roots=stage_read_roots
            )
        )
        for l_idx in range(n_layers):
            writer.add_group(
                read_all_tensors_raw(
                    stage_b_dir / f"dense_L{l_idx:02d}.safetensors",
                    allowed_read_roots=stage_read_roots,
                )
            )
            writer.add_group(
                read_all_tensors_raw(
                    sa_dir / f"experts_L{l_idx:02d}.safetensors",
                    allowed_read_roots=stage_read_roots,
                )
            )
        writer.add_group(
            read_all_tensors_raw(
                stage_b_dir / "mtp.safetensors", allowed_read_roots=stage_read_roots
            )
        )
        shard_info = writer.finalize()
    except BaseException:
        cleanup = getattr(writer, "cleanup", None)
        if callable(cleanup):
            cleanup()
        raise

    eos_ids = export.resolve_eos_token_ids(
        src_cfg, model_dir=md, allowed_read_roots=model_read_roots
    )
    tok_info = ensure_tokenizer_and_aux_files(
        md,
        od,
        Path(job_dir),
        tokenizer_src_dir=tokenizer_src_dir,
        allowed_read_roots=allowed_read_roots,
        allowed_write_roots=allowed_write_roots,
        eos_token_ids=eos_ids,
    )
    manifest_info: dict[str, Any] | None = None
    if emit_manifest:
        arch_id = str(src_cfg.get("model_type") or cfg.get("model_type") or "erallm_moe")
        topo = export.build_architecture_topology(
            cfg, src_cfg=src_cfg, norm_convention=policy.norm_convention
        )
        aff_specs = export.expected_affine_specs(
            cfg,
            embed_bits=int(embed_bits),
            mtp_layer0_dense=str(mtp_layer0_dense),
            trunk_codec=policy.trunk_codec,
            trunk_group_size=policy.trunk_group_size,
            lm_head_codec=policy.lm_head_codec,
            lm_head_group_size=policy.lm_head_group_size,
            bf16_prefix_layers=policy.bf16_prefix_layers,
            aux_codec=policy.aux_codec,
            aux_group_size=policy.aux_group_size,
        )
        man_path, man_obj = export.write_and_validate_checkpoint_manifest(
            od,
            architecture_id=arch_id,
            num_layers=int(cfg["num_hidden_layers"]),
            hidden_size=int(cfg["hidden_size"]),
            eos_token_ids=eos_ids,
            topology=topo,
            affine_specs=aff_specs,
            ple_file="ple_table.bin",
            require_ple=False,
            allowed_read_roots=((*allowed_read_roots, od) if allowed_read_roots else ()),
            allowed_write_roots=allowed_write_roots,
        )
        manifest_info = {
            "path": str(man_path),
            "format": man_obj.format,
            "format_version": man_obj.format_version,
            "tensor_count": len(man_obj.tensors),
            "aux_containers": sorted(man_obj.aux_containers.keys()),
        }
    return shard_info, tok_info, manifest_info
