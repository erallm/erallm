"""Stage B resume-signature builders and shard assembly / manifest emission helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from erallm_format import CODEC_ID
from erallm_quant import export
from erallm_quant.export import (
    TRELLIS_W15_DIGEST,
    ensure_tokenizer_and_aux_files,
    read_all_tensors_raw,
)

from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy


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

    layer_codec_sigs = [
        hashlib.sha256(
            json.dumps(
                {
                    "bf16_sig": bf16_sig,
                    "trellis_digest": TRELLIS_W15_DIGEST,
                    "dense_rate_n": 96,
                    "layer": int(l_idx),
                    "perm_sha256": perm_shas[l_idx],
                    "source_norms_already_folded": bool(source_norms_already_folded),
                    "calibrated": bool(use_calib),
                    "calib_seqs": (eff_calib_seqs if use_calib else 0),
                    "calib_selector": (calib_selector if use_calib else None),
                    "calib_digest": (calib_digest if use_calib else None),
                    "cs_svh": (layer_fisher_digests[l_idx] is not None),
                    "fisher_digest": layer_fisher_digests[l_idx],
                    "cs_eps": (float(cs_eps) if layer_fisher_digests[l_idx] is not None else None),
                    "cs_mode": (str(cs_mode) if layer_fisher_digests[l_idx] is not None else None),
                    "cs_max_block_rms": (
                        float(cs_max_block_rms)
                        if (
                            layer_fisher_digests[l_idx] is not None
                            and str(cs_mode) == "global_capped"
                        )
                        else None
                    ),
                    "sequential_quant_path": bool(sequential_quant_path),
                    "affine_gptq": bool(affine_gptq),
                    "polish_scales": bool(polish_scales),
                    "stage_a_sig": (stage_a_sigs[l_idx] if sequential_quant_path else None),
                    "upstream_sig": layer_upstream_sigs[l_idx],
                    "ple_strict_sig": ple_strict_sig,
                    **(
                        {"policy_sig": policy.layer_policy_sig(l_idx)}
                        if policy.layer_policy_sig(l_idx) is not None
                        else {}
                    ),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:20]
        for l_idx in range(n_layers)
    ]
    root_pol = policy.root_policy_sig()
    root_codec_sig = hashlib.sha256(
        json.dumps(
            {
                "bf16_sig": bf16_sig,
                "trellis_digest": TRELLIS_W15_DIGEST,
                "dense_rate_n": 96,
                "embed_bits": int(embed_bits),
                "col_chunk": int(col_chunk),
                "source_norms_already_folded": bool(source_norms_already_folded),
                "calibrated": bool(use_calib),
                "calib_seqs": (eff_calib_seqs if use_calib else 0),
                "calib_selector": (calib_selector if use_calib else None),
                "calib_digest": (calib_digest if use_calib else None),
                "cs_svh": bool(use_cs_root),
                "fisher_digest": root_fisher_digest,
                "cs_eps": (float(cs_eps) if use_cs_root else None),
                "cs_mode": (str(cs_mode) if use_cs_root else None),
                "cs_max_block_rms": (
                    float(cs_max_block_rms)
                    if (use_cs_root and str(cs_mode) == "global_capped")
                    else None
                ),
                "sequential_quant_path": bool(sequential_quant_path),
                "affine_gptq": bool(affine_gptq),
                "polish_scales": bool(polish_scales),
                "stage_a_all_sig": (stage_a_all_sig if sequential_quant_path else None),
                "upstream_sig": root_upstream_sig,
                "ple_strict_sig": ple_strict_sig,
                **({"policy_sig": root_pol} if root_pol is not None else {}),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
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
