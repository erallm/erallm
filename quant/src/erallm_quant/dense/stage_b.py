"""Stage B trunk quantization, shard assembly, and `erallm-checkpoint` v1 manifest emission (`run_stage_b_trunk_and_assembly`)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import calib, capture, export, hessian, seq
from erallm_quant.calib_bundle import load_dense_calib_bundle_from_path
from erallm_quant.config import check_not_tmp, check_read_path
from erallm_quant.export import (
    NW_BY_K,
    PLE_ARM_META,
    ShardedSafetensorsWriter,
    atomic_write_json,
    compute_bf16_resume_sig,
    file_sha256,
    pack_affine_bf16_u16,
    parse_and_verify_q4ples1_bin,
)

from .layer_bf16 import (
    _export_mtp_stage_b,
    _export_root_stage_b,
    _export_single_main_layer_stage_b,
)
from .layer_seq import _export_single_main_layer_stage_b_seq_quant
from .policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy, ple_arm_for_bits
from .quant_ops import build_stq_tile_quantizer, verify_stage_b_fastvit_gate
from .resume_io import (
    _capture_layer_dense_hessians,
    _file_content_sig,
    _is_stage_b_layer_valid,
    _is_stage_b_mtp_valid,
    _is_stage_b_root_valid,
    _load_staged_quant_layer_to_device,
    _read_source_bf16_u16,
    _select_calib_sequences,
    _stage_a_experts_sig,
    _stage_b_fisher_digest,
)
from .stage_a import CALIB_SELECTOR_VERSION, _perm_sha256
from .stage_b_assemble import _assemble_stage_b_shards, _compute_stage_b_resume_sigs


def _ple_cal_rows_from_table(
    cfg: dict[str, Any],
    cal_ids: np.ndarray,
    ple_bin_resolved: Path,
    *,
    torch_mod: Any,
    allowed_read_roots: Iterable[str | Path],
) -> np.ndarray:
    """Sequential-path calibration PLE rows [B, T, ple_embed_dim] (u16) decoded from `ple_table.bin`.

    The PLE EOS id comes from the shared `capture.resolve_ple_eos_token_id` (conflicts fail closed).
    """
    ple_eos_cal = capture.resolve_ple_eos_token_id(cfg, required=True)
    assert ple_eos_cal is not None
    ple_c = capture.derive_ple_constants(
        vocab_size=int(cfg["vocab_size"]),
        ngram_size=int(cfg["ngram_size"]),
        heads_per_ngram=int(cfg["heads_per_ngram"]),
        ngram_vocab_size_base=int(cfg["ngram_vocab_size_base"]),
        make_divisible_by=int(cfg["make_ngram_vocab_size_divisible_by"]),
        split_ngram_parts=int(cfg["split_ngram_parts"]),
        seed=int(cfg.get("seed", capture.PLE_SEED)),
    )
    ple_roots = tuple(allowed_read_roots) or (ple_bin_resolved.parent,)
    ple_tbl = seq.Q4Ples1Table(
        ple_bin_resolved,
        torch_mod=torch_mod,
        head_sizes=ple_c["ngram_heads_vocab_sizes"].tolist(),
        head_offsets=ple_c["ngram_heads_offsets"].tolist(),
        allowed_read_roots=ple_roots,
    )
    try:
        r_idx_p = capture.compute_ple_row_indices(
            cal_ids,
            ple_c["layer_multipliers"],
            ple_c["ngram_heads_vocab_sizes"],
            ple_c["ngram_heads_offsets"],
            eos_token_id=ple_eos_cal,
            ngram_size=int(cfg["ngram_size"]),
            heads_per_ngram=int(cfg["heads_per_ngram"]),
        )
        out = np.empty(
            (cal_ids.shape[0], cal_ids.shape[1], int(cfg["ple_embed_dim"])),
            dtype=np.uint16,
        )
        for hj in range(capture.PLE_HEADS):
            loc = (r_idx_p[:, :, hj] - int(ple_c["ngram_heads_offsets"][hj])).reshape(-1)
            out[:, :, hj * capture.PLE_ROW_DIM : (hj + 1) * capture.PLE_ROW_DIM] = (
                ple_tbl.lookup_head(hj, loc).reshape(
                    cal_ids.shape[0], cal_ids.shape[1], capture.PLE_ROW_DIM
                )
            )
    finally:
        ple_tbl.close()
    return out


def run_stage_b_trunk_and_assembly(
    model_dir: Path,
    out_dir: Path,
    job_dir: Path,
    stage_a_dir: Path,
    cfg: dict[str, Any],
    src_cfg: dict[str, Any],
    expert_arm: str,
    ple_arm: str,
    embed_bits: int,
    mtp_expert_bpw: float,
    mtp_layer0_dense: str,
    max_shard_gb: float,
    torch_mod: Any,
    device: Any,
    viterbi_backend: str = "auto",
    infra_dir: Path | None = None,
    calib_seqs: int = 16,
    col_chunk: int = 8192,
    tokenizer_src_dir: Path | None = None,
    source_norms_already_folded: bool = False,
    dense_fisher: dict[str, Any] | None = None,
    cs_eps: float = 0.015,
    cs_mode: str = "block128",
    cs_max_block_rms: float = 2.0,
    sequential_quant_path: bool = False,
    affine_gptq: bool = False,
    polish_scales: bool = False,
    ple_bin_path: Path | None = None,
    calib_selector: str = CALIB_SELECTOR_VERSION,
    expert_max_k_override: int | None = None,
    public_kld_npz: Path | None = None,
    assemble_shards: bool = True,
    *,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
    allowed_cache_roots: Iterable[str | Path] = (),
    emit_manifest: bool = True,
    policy: DenseExportPolicy = DEFAULT_LEGACY_POLICY,
    calib_bundle: str | Path | None = None,
    calib_read_roots: Iterable[str | Path] | None = None,
) -> dict[str, Any]:
    """Stage B: per-layer resumable dense STQ-K6 + affine (RTN or GPTQ) + BF16 + MTP + final sharded assembly."""
    _seen_roots: dict[int, tuple[str | Path, ...]] = {}

    def _mat(it: Iterable[str | Path]) -> tuple[str | Path, ...]:
        k = id(it)
        if k not in _seen_roots:
            _seen_roots[k] = tuple(it)
        return _seen_roots[k]

    allowed_read_roots = _mat(allowed_read_roots)
    allowed_write_roots = _mat(allowed_write_roots)
    allowed_cache_roots = _mat(allowed_cache_roots)
    calib_read_roots = None if calib_read_roots is None else _mat(calib_read_roots)
    dev_t = torch_mod.device(device)
    hessian._check_cuda_tf32_off(dev_t)
    stage_b_dir = export._check_write_roots(Path(job_dir) / "stage_b", allowed_write_roots)
    stage_b_dir.mkdir(parents=True, exist_ok=True)
    n_layers = int(cfg["num_hidden_layers"])
    if policy.bf16_prefix_layers > n_layers:
        raise ValueError(f"bf16_prefix_layers={policy.bf16_prefix_layers} > n_layers={n_layers}")
    t0 = time.perf_counter()

    if dense_fisher is not None:
        from .export_runner import validate_dense_fisher

        validate_dense_fisher(dense_fisher, cfg)

    if calib_bundle is not None and calib_seqs == 0:
        raise ValueError("calib_bundle requires calib_seqs >= 1, got calib_seqs=0")
    if calib_seqs != 0:
        if calib_bundle is None and (
            infra_dir is None or not (Path(infra_dir) / "calib4x_ml_ids.npz").is_file()
        ):
            raise FileNotFoundError(
                f"Stage B requested calib_seqs={calib_seqs}, but calib4x_ml_ids.npz is missing under infra_dir={infra_dir!r} "
                "(refusing to silently fall back to uncalibrated Stage B)"
            )
        use_calib = True
    else:
        use_calib = False
    if sequential_quant_path and not use_calib:
        raise ValueError("sequential_quant_path=True requires calibrated Stage B (calib_seqs != 0)")

    layer_fisher_digests = [
        _stage_b_fisher_digest(dense_fisher, layer_idx=l_idx) for l_idx in range(n_layers)
    ]
    root_fisher_digest = _stage_b_fisher_digest(dense_fisher, root=True)
    use_cs_layer = any(d is not None for d in layer_fisher_digests)
    use_cs_root = root_fisher_digest is not None

    sa_dir = check_not_tmp(stage_a_dir)
    sa_read_roots = tuple(allowed_read_roots) or (sa_dir.resolve(strict=False),)
    perms_by_layer: list[np.ndarray] = []
    perm_shas: list[str] = []
    stage_a_sigs: list[str | None] = []
    for l_idx in range(n_layers):
        perm_p = check_read_path(
            sa_dir / f"perm_L{l_idx:02d}.json", sa_read_roots, f"perm_L{l_idx:02d}.json"
        )
        if not perm_p.is_file():
            raise FileNotFoundError(f"Stage B missing Stage A permutation file: {perm_p}")
        perm_rec = json.loads(perm_p.read_text(encoding="utf-8"))
        perm_l = np.asarray(perm_rec["perm"], dtype=np.int64)
        perms_by_layer.append(perm_l)
        perm_shas.append(_perm_sha256(perm_l))
        sa_sig = _stage_a_experts_sig(sa_dir, l_idx)
        if sequential_quant_path and sa_sig is None:
            raise FileNotFoundError(
                f"sequential_quant_path requires Stage A shard {sa_dir / f'experts_L{l_idx:02d}.safetensors'} "
                "(refusing to silently substitute BF16 experts or layers)"
            )
        stage_a_sigs.append(sa_sig)
    stage_a_all_sig = hashlib.sha256(
        "|".join(str(s) for s in stage_a_sigs).encode("utf-8")
    ).hexdigest()[:16]

    ple_bin_resolved: Path | None = None
    if ple_bin_path is not None:
        ple_bin_resolved = check_read_path(
            check_not_tmp(ple_bin_path), allowed_read_roots, "ple_bin_path"
        )
        if not ple_bin_resolved.is_file():
            raise FileNotFoundError(
                f"Stage B requested ple_bin_path={ple_bin_resolved}, which does not exist"
            )
        if policy.ple_bits is not None:
            exp_bits = int(PLE_ARM_META[ple_arm_for_bits(policy.ple_bits)]["code_bits"])
            parse_and_verify_q4ples1_bin(
                ple_bin_resolved,
                expected_code_bits=exp_bits,
                allowed_read_roots=allowed_read_roots,
            )
    ple_bin_sig = _file_content_sig(ple_bin_resolved)
    ple_strict_sig = (
        file_sha256(ple_bin_resolved)[:16]
        if (ple_bin_resolved is not None and ple_bin_resolved.stat().st_size <= 64 * 1024 * 1024)
        else ple_bin_sig
    )

    md = check_read_path(check_not_tmp(model_dir), allowed_read_roots, "model_dir")
    model_read_roots = tuple(allowed_read_roots) or (md,)
    bf16_sig = compute_bf16_resume_sig(md, allowed_read_roots=model_read_roots)

    cal_ids_pre: np.ndarray | None = None
    calib_audit: dict[str, Any] | None = None
    calib_digest: str | None = None
    eff_calib_seqs = 0
    if use_calib:
        if calib_bundle is not None:
            eff_cal_roots = allowed_read_roots if calib_read_roots is None else calib_read_roots
            cal_ids_pre, calib_audit = load_dense_calib_bundle_from_path(
                calib_bundle, int(calib_seqs), public_kld_npz, eff_cal_roots
            )
            eff_calib_seqs = int(cal_ids_pre.shape[0])
            calib_digest = str(calib_audit["calib_digest"])
            atomic_write_json(
                stage_b_dir / "calib_audit.json",
                calib_audit,
                allowed_write_roots=allowed_write_roots,
            )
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
                    raise ValueError(
                        "select_calib_sequences_audited must return a dict calib_audit"
                    )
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
                actual_cal_dig = hashlib.sha256(
                    np.ascontiguousarray(cal_ids_pre, dtype=np.int64).tobytes()
                ).hexdigest()[:16]
                if str(calib_audit.get("calib_digest")) != actual_cal_dig:
                    raise ValueError(
                        f"Stage B calibration digest mismatch: audit={calib_audit.get('calib_digest')!r} != actual={actual_cal_dig!r}"
                    )
                eff_calib_seqs = int(calib_audit["total_seqs"])
                calib_digest = actual_cal_dig
                atomic_write_json(
                    stage_b_dir / "calib_audit.json",
                    calib_audit,
                    allowed_write_roots=allowed_write_roots,
                )
            else:
                cal_ids_pre = _select_calib_sequences(
                    id_p, calib_seqs, allowed_read_roots=allowed_read_roots
                )
                eff_calib_seqs = int(cal_ids_pre.shape[0])
                calib_digest = hashlib.sha256(
                    np.ascontiguousarray(cal_ids_pre, dtype=np.int64).tobytes()
                ).hexdigest()[:16]

    (
        layer_upstream_sigs,
        root_upstream_sig,
        layer_codec_sigs,
        root_codec_sig,
        mtp_codec_sig,
    ) = _compute_stage_b_resume_sigs(
        n_layers=n_layers,
        bf16_sig=bf16_sig,
        embed_bits=embed_bits,
        col_chunk=col_chunk,
        mtp_expert_bpw=mtp_expert_bpw,
        mtp_layer0_dense=mtp_layer0_dense,
        source_norms_already_folded=source_norms_already_folded,
        use_calib=use_calib,
        eff_calib_seqs=eff_calib_seqs,
        calib_selector=calib_selector,
        calib_digest=calib_digest,
        layer_fisher_digests=layer_fisher_digests,
        root_fisher_digest=root_fisher_digest,
        use_cs_root=use_cs_root,
        cs_eps=cs_eps,
        cs_mode=cs_mode,
        cs_max_block_rms=cs_max_block_rms,
        sequential_quant_path=sequential_quant_path,
        affine_gptq=affine_gptq,
        polish_scales=polish_scales,
        perm_shas=perm_shas,
        stage_a_sigs=stage_a_sigs,
        stage_a_all_sig=stage_a_all_sig,
        ple_bin_sig=ple_bin_sig,
        ple_strict_sig=ple_strict_sig,
        policy=policy,
    )

    layer_cached = [
        _is_stage_b_layer_valid(
            stage_b_dir,
            l_idx,
            perm_shas[l_idx],
            source_norms_already_folded,
            want_calibrated=use_calib,
            want_calib_seqs=(eff_calib_seqs if use_calib else None),
            want_calib_selector=calib_selector,
            want_cs_svh=(layer_fisher_digests[l_idx] is not None),
            want_calib_digest=calib_digest,
            want_fisher_digest=layer_fisher_digests[l_idx],
            want_cs_eps=(cs_eps if layer_fisher_digests[l_idx] is not None else None),
            want_sequential_quant_path=bool(sequential_quant_path),
            want_affine_gptq=bool(affine_gptq),
            want_polish_scales=bool(polish_scales),
            want_cs_mode=(cs_mode if layer_fisher_digests[l_idx] is not None else None),
            want_cs_max_block_rms=(
                cs_max_block_rms if layer_fisher_digests[l_idx] is not None else None
            ),
            want_stage_a_sig=(stage_a_sigs[l_idx] if sequential_quant_path else None),
            want_upstream_sig=layer_upstream_sigs[l_idx],
            want_bf16_sig=bf16_sig,
            want_codec_sig=layer_codec_sigs[l_idx],
        )
        for l_idx in range(n_layers)
    ]
    root_cached = _is_stage_b_root_valid(
        stage_b_dir,
        embed_bits,
        source_norms_already_folded,
        want_calibrated=use_calib,
        want_calib_seqs=(eff_calib_seqs if use_calib else None),
        want_calib_selector=calib_selector,
        want_cs_svh=use_cs_root,
        want_calib_digest=calib_digest,
        want_fisher_digest=root_fisher_digest,
        want_cs_eps=(cs_eps if use_cs_root else None),
        want_sequential_quant_path=bool(sequential_quant_path),
        want_affine_gptq=bool(affine_gptq),
        want_polish_scales=bool(polish_scales),
        want_cs_mode=(cs_mode if use_cs_root else None),
        want_cs_max_block_rms=(cs_max_block_rms if use_cs_root else None),
        want_stage_a_all_sig=(stage_a_all_sig if sequential_quant_path else None),
        want_upstream_sig=root_upstream_sig,
        want_bf16_sig=bf16_sig,
        want_codec_sig=root_codec_sig,
    )
    mtp_cached = _is_stage_b_mtp_valid(
        stage_b_dir,
        mtp_expert_bpw,
        mtp_layer0_dense,
        source_norms_already_folded,
        want_bf16_sig=bf16_sig,
        want_codec_sig=mtp_codec_sig,
    )

    ple_lids = [int(x) for x in cfg.get("ple_layer_ids", [])]
    ple_lidx_set = {lid - 1 for lid in ple_lids}
    max_ple_lidx = max(ple_lidx_set) if ple_lidx_set else -1

    need_any = any(c is None for c in layer_cached) or (root_cached is None) or (mtp_cached is None)
    gate0 = None
    stage_read_roots = (*allowed_read_roots, stage_b_dir, sa_dir) if allowed_read_roots else ()

    if need_any:
        mtp_rate = NW_BY_K[round(mtp_expert_bpw)]
        gate0 = verify_stage_b_fastvit_gate(
            torch_mod,
            dev_t,
            rates=tuple(sorted({mtp_rate, 96})),
            allowed_cache_roots=allowed_cache_roots,
        )
        qz_k6 = build_stq_tile_quantizer(
            96,
            torch_mod,
            dev_t,
            viterbi_backend=viterbi_backend,
            allowed_cache_roots=allowed_cache_roots,
        )
        qz_mtp = build_stq_tile_quantizer(
            mtp_rate,
            torch_mod,
            dev_t,
            viterbi_backend=viterbi_backend,
            allowed_cache_roots=allowed_cache_roots,
        )
        stq_cache = seq.StqTorchDecodeCache(torch_mod, dev_t)

        uncached_layers = [l_idx for l_idx, c in enumerate(layer_cached) if c is None]
        need_calib_prop = use_calib and (bool(uncached_layers) or (root_cached is None))
        last_calib_layer = (
            n_layers if (root_cached is None) else (max(uncached_layers) if uncached_layers else -1)
        )
        cal_ids = cal_ids_pre if need_calib_prop else None

        with capture.ShardedSafetensorsReader(md, allowed_read_roots=model_read_roots) as reader:
            emb_pack_pre: dict[str, Any] | None = None
            h_cal: np.ndarray | None = None
            if cal_ids is not None:
                if sequential_quant_path:
                    emb_src = _read_source_bf16_u16(
                        reader,
                        (
                            "model.language_model.embed_tokens.weight",
                            "language_model.model.embed_tokens.weight",
                        ),
                    )
                    emb_pack_pre = pack_affine_bf16_u16(emb_src, bits=embed_bits, group_size=64)
                    del emb_src
                    u_ids, inv_ids = np.unique(cal_ids, return_inverse=True)
                    emb_u_sub = seq.dequant_affine_to_bf16_u16_chunked(
                        emb_pack_pre["weight"][u_ids],
                        emb_pack_pre["scales"][u_ids],
                        emb_pack_pre["biases"][u_ids],
                        bits=embed_bits,
                        group_size=64,
                    )
                    h_cal = np.ascontiguousarray(
                        np.tile(
                            emb_u_sub[inv_ids].reshape(cal_ids.shape[0], cal_ids.shape[1], -1),
                            (1, 1, int(cfg["hc_count"])),
                        )
                    )
                    del u_ids, inv_ids, emb_u_sub
                else:
                    h_cal = capture.embed_tokens_u16(reader, cal_ids, hc_count=int(cfg["hc_count"]))

            ple_u16_cal = None
            if cal_ids is not None and ple_lidx_set:
                if (
                    sequential_quant_path
                    and ple_bin_resolved is not None
                    and ple_bin_resolved.is_file()
                ):
                    ple_u16_cal = _ple_cal_rows_from_table(
                        cfg,
                        cal_ids,
                        ple_bin_resolved,
                        torch_mod=torch_mod,
                        allowed_read_roots=allowed_read_roots,
                    )
                else:
                    ext = capture.StreamingPleExtractor(reader, cfg, verify_constants=False)
                    req = ext.row_indices(cal_ids)
                    uidx, urows = ext.gather_unique_rows(np.unique(req.ravel()))
                    ple_cache = capture.CompactPleCache(
                        uidx,
                        urows,
                        {
                            "layer_multipliers": ext.layer_multipliers,
                            "ngram_heads_vocab_sizes": ext.head_vocab_sizes,
                            "ngram_heads_offsets": ext.head_offsets,
                            "eos_token_id": ext.eos_token_id,
                            "ngram_size": ext.ngram_size,
                            "heads_per_ngram": ext.heads_per_ngram,
                        },
                    )
                    ple_u16_cal = ple_cache.gather_embeddings_u16(cal_ids)
                    del ple_cache, ext, req, uidx, urows

            layer_recs: dict[str, Any] = {}
            for l_idx in range(n_layers):
                perm_l = perms_by_layer[l_idx]
                cached_l = layer_cached[l_idx]
                p_l = ple_u16_cal if l_idx in ple_lidx_set else None

                if sequential_quant_path:
                    if cached_l is not None:
                        layer_recs[f"L{l_idx:02d}"] = cached_l
                        if h_cal is not None and l_idx <= last_calib_layer:
                            lw_q = _load_staged_quant_layer_to_device(
                                stage_b_dir,
                                sa_dir,
                                l_idx,
                                cfg,
                                torch_mod,
                                dev_t,
                                stq_cache,
                                col_chunk=col_chunk,
                                allowed_read_roots=stage_read_roots,
                            )
                            h_cal = capture.propagate_layer_u16(
                                l_idx,
                                h_cal,
                                p_l,
                                lw_q,
                                cfg,
                                torch_mod,
                                dev_t,
                                mb=4,
                                delta=policy.norm_delta,
                                use_triton=(dev_t.type == "cuda"),
                                in_place=True,
                            )
                            del lw_q
                    else:
                        assert h_cal is not None
                        h_cal, layer_recs[f"L{l_idx:02d}"] = (
                            _export_single_main_layer_stage_b_seq_quant(
                                l_idx,
                                reader,
                                cfg,
                                perm_l,
                                qz_k6,
                                torch_mod,
                                dev_t,
                                h_cal,
                                p_l,
                                sa_dir,
                                stage_b_dir,
                                stq_cache,
                                source_norms_already_folded=source_norms_already_folded,
                                want_calib_seqs=eff_calib_seqs,
                                dense_fisher=dense_fisher,
                                cs_eps=cs_eps,
                                cs_mode=cs_mode,
                                cs_max_block_rms=cs_max_block_rms,
                                affine_gptq=affine_gptq,
                                polish_scales=polish_scales,
                                calib_selector=calib_selector,
                                calib_digest=calib_digest,
                                upstream_sig=layer_upstream_sigs[l_idx],
                                mb=4,
                                bf16_sig=bf16_sig,
                                codec_sig=layer_codec_sigs[l_idx],
                                allowed_read_roots=stage_read_roots,
                                allowed_write_roots=allowed_write_roots,
                                policy=policy,
                            )
                        )
                    if l_idx == max_ple_lidx:
                        ple_u16_cal = None
                    if dev_t.type == "cuda":
                        torch_mod.cuda.empty_cache()
                    continue

                hess_l = None
                if h_cal is not None and l_idx <= last_calib_layer:
                    host_lw = capture.read_layer_host(reader, l_idx, cfg)
                    lw_dev = capture.host_layer_to_device(host_lw, torch_mod, dev_t)
                    del host_lw
                    if cached_l is not None:
                        h_cal = capture.propagate_layer_u16(
                            l_idx,
                            h_cal,
                            p_l,
                            lw_dev,
                            cfg,
                            torch_mod,
                            dev_t,
                            mb=4,
                            delta=(not source_norms_already_folded),
                            use_triton=(dev_t.type == "cuda"),
                            in_place=True,
                        )
                    else:
                        h_cal, hess_l = _capture_layer_dense_hessians(
                            h_cal,
                            p_l,
                            lw_dev,
                            cfg,
                            torch_mod,
                            dev_t,
                            delta=(not source_norms_already_folded),
                            mb=4,
                        )
                    del lw_dev
                    if l_idx == max_ple_lidx:
                        ple_u16_cal = None
                    if dev_t.type == "cuda":
                        torch_mod.cuda.empty_cache()

                if cached_l is not None:
                    layer_recs[f"L{l_idx:02d}"] = cached_l
                else:
                    layer_recs[f"L{l_idx:02d}"] = _export_single_main_layer_stage_b(
                        l_idx,
                        reader,
                        cfg,
                        perm_l,
                        qz_k6,
                        torch_mod,
                        dev_t,
                        hess_l,
                        stage_b_dir,
                        source_norms_already_folded=source_norms_already_folded,
                        want_calibrated=use_calib,
                        want_calib_seqs=eff_calib_seqs,
                        dense_fisher=dense_fisher,
                        cs_eps=cs_eps,
                        cs_mode=cs_mode,
                        cs_max_block_rms=cs_max_block_rms,
                        polish_scales=polish_scales,
                        calib_selector=calib_selector,
                        calib_digest=calib_digest,
                        bf16_sig=bf16_sig,
                        codec_sig=layer_codec_sigs[l_idx],
                        allowed_write_roots=allowed_write_roots,
                        policy=policy,
                    )
                del hess_l
                if dev_t.type == "cuda":
                    torch_mod.cuda.empty_cache()

            H_lm = None
            if (not sequential_quant_path) and h_cal is not None and root_cached is None:
                hh = capture.read_head_host(reader)
                hdev = capture.host_head_to_device(hh, torch_mod, dev_t)
                del hh
                d_hid = int(cfg["hidden_size"])
                H_acc = torch_mod.zeros((d_hid, d_hid), dtype=torch_mod.float64, device=dev_t)
                n_lm_tok = 0
                mb_lm = 8
                for s0 in range(0, int(h_cal.shape[0]), mb_lm):
                    x_mb = capture.head_hidden_to_x(
                        h_cal[s0 : s0 + mb_lm],
                        hdev,
                        cfg,
                        torch_mod,
                        dev_t,
                        delta=(not source_norms_already_folded),
                    )
                    x2 = x_mb.reshape(-1, d_hid).double()
                    H_acc.addmm_(x2.T, x2)
                    n_lm_tok += int(x2.shape[0])
                    del x_mb, x2
                H_lm = H_acc / max(float(n_lm_tok), 1.0)
                del hdev, H_acc

            root_rec = (
                root_cached
                if root_cached is not None
                else _export_root_stage_b(
                    reader,
                    cfg,
                    embed_bits,
                    qz_k6,
                    torch_mod,
                    dev_t,
                    H_lm,
                    stage_b_dir,
                    col_chunk=col_chunk,
                    source_norms_already_folded=source_norms_already_folded,
                    want_calibrated=use_calib,
                    want_calib_seqs=eff_calib_seqs,
                    dense_fisher=dense_fisher,
                    cs_eps=cs_eps,
                    cs_mode=cs_mode,
                    cs_max_block_rms=cs_max_block_rms,
                    sequential_quant_path=sequential_quant_path,
                    affine_gptq=affine_gptq,
                    polish_scales=polish_scales,
                    h_cal_final=(h_cal if sequential_quant_path else None),
                    emb_pack_precomputed=emb_pack_pre,
                    stage_a_all_sig=stage_a_all_sig,
                    upstream_sig=root_upstream_sig,
                    calib_selector=calib_selector,
                    calib_digest=calib_digest,
                    bf16_sig=bf16_sig,
                    codec_sig=root_codec_sig,
                    allowed_write_roots=allowed_write_roots,
                    policy=policy,
                )
            )
            del H_lm, h_cal, emb_pack_pre
            mtp_rec = (
                mtp_cached
                if mtp_cached is not None
                else _export_mtp_stage_b(
                    reader,
                    cfg,
                    mtp_expert_bpw,
                    mtp_layer0_dense,
                    qz_k6,
                    qz_mtp,
                    torch_mod,
                    dev_t,
                    stage_b_dir,
                    source_norms_already_folded=source_norms_already_folded,
                    bf16_sig=bf16_sig,
                    codec_sig=mtp_codec_sig,
                    allowed_write_roots=allowed_write_roots,
                    policy=policy,
                )
            )
    else:
        layer_recs = {f"L{l_idx:02d}": layer_cached[l_idx] for l_idx in range(n_layers)}
        assert root_cached is not None and mtp_cached is not None
        root_rec = root_cached
        mtp_rec = mtp_cached

    shard_info = None
    tok_info = None
    manifest_info = None
    if assemble_shards:
        _ = (expert_arm, ple_arm, expert_max_k_override)
        shard_info, tok_info, manifest_info = _assemble_stage_b_shards(
            md=md,
            out_dir=out_dir,
            job_dir=job_dir,
            sa_dir=sa_dir,
            stage_b_dir=stage_b_dir,
            n_layers=n_layers,
            cfg=cfg,
            src_cfg=src_cfg,
            embed_bits=embed_bits,
            mtp_layer0_dense=mtp_layer0_dense,
            max_shard_gb=max_shard_gb,
            tokenizer_src_dir=tokenizer_src_dir,
            emit_manifest=bool(emit_manifest),
            stage_read_roots=stage_read_roots,
            model_read_roots=model_read_roots,
            allowed_read_roots=allowed_read_roots,
            allowed_write_roots=allowed_write_roots,
            writer_cls=ShardedSafetensorsWriter,
            policy=policy,
        )

    out = {
        "stage": "B",
        "gate0": gate0,
        "calib_selector": calib_selector,
        "calib_audit": calib_audit,
        "cs_svh_enabled": bool(use_cs_layer),
        "cs_mode": cs_mode,
        "sequential_quant_path": bool(sequential_quant_path),
        "affine_gptq": bool(affine_gptq),
        "polish_scales": bool(polish_scales),
        "assemble_shards": bool(assemble_shards),
        "shards": shard_info,
        "root": root_rec,
        "mtp": mtp_rec,
        "tokenizer": tok_info,
        "manifest": manifest_info,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(
        stage_b_dir / "stage_b_summary.json", out, allowed_write_roots=allowed_write_roots
    )
    return out
