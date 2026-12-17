"""0-GPU CPU unit tests for PR 2 unified exporter wiring, norm conventions, 6-bit PLE, resume keys, and verify."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import zlib
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_format import (
    CODEBOOK_DIGEST_U32,
    Q4PLES1_HEADER_FMT,
    Q4PLES1_MAGIC,
    Q4PLES1_VERSION,
    trellis_w15_pair,
)
from erallm_quant import capture, cli, export, mckp_adapters, seq
from erallm_quant.calib import DOC_LEN
from erallm_quant.calib_bundle import CALIB_BUNDLE_SCHEMA_VERSION
from erallm_quant.config import PRESETS_DIR, UNIFIED_SCHEMA_VERSION, parse_config
from erallm_quant.dense.policy import (
    DEFAULT_LEGACY_POLICY,
    DenseExportPolicy,
    emit_aux_matrix,
    ple_arm_for_bits,
)
from erallm_quant.dense.resume_io import _maybe_fold_norm
from erallm_quant.dense.stage_b_assemble import _compute_stage_b_resume_sigs
from erallm_quant.driver.calib_wiring import load_dense_calib_bundle, load_expert_calib_bundle
from erallm_quant.export.io_atomic import (
    PLE_ARM_META,
    RMSNORM_PLUS_ONE_SUFFIXES,
    tensor_entry,
    write_safetensors_atomic,
)
from erallm_quant.export.packing_ple_verify import pack_affine_bf16_u16
from erallm_quant.export.ple_codec import resolve_ple_arm_name
from erallm_quant.policy import resolve_recipe


def _synthetic_text_cfg() -> dict[str, Any]:
    """Minimal 2-layer Qwen4-compatible hybrid geometry satisfying all verify tiling invariants."""
    return {
        "model_type": capture.MODEL_TYPE,
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "vocab_size": 256,
        "hc_count": 4,
        "hc_lowrank": 64,
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 64,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "indexer_n_heads": 1,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 64,
        "ple_layer_ids": [2],
        "ple_embed_dim": 128,
        "ple_conv_kernel_size": 4,
        "ple_eos_token_id": 2,
        "ngram_size": 5,
        "heads_per_ngram": 4,
        "ngram_vocab_size_base": 128,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 1,
        "rms_norm_eps": 1e-6,
        "output_gate_type": "sigmoid",
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
    }


def _write_minimal_q4ples1(path: Path, *, code_bits: int, total_rows: int = 16) -> None:
    """Write a structurally valid `Q4PLES1` file (including 6-bit 768b/96B) for 0-GPU verify."""
    n_heads, head_dim = 16, 128
    code_bytes = code_bits // 8
    pair = trellis_w15_pair(96)
    assert pair is not None
    pairs = np.tile(np.array([[pair[0], pair[1]]], dtype="<u4"), (n_heads, 1))
    shared_meta = (
        pairs.tobytes()
        + np.zeros((n_heads, head_dim), dtype=np.uint8).tobytes()
        + np.ones((n_heads,), dtype="<f4").tobytes()
        + np.tile(np.array([[0.0, 0.01]], dtype="<f4"), (n_heads, 1)).tobytes()
    )
    meta_crc = zlib.crc32(shared_meta) & 0xFFFFFFFF
    codes_off = 64 + len(shared_meta)
    scales_off = codes_off + total_rows * code_bytes
    hdr = struct.pack(
        Q4PLES1_HEADER_FMT,
        Q4PLES1_MAGIC,
        Q4PLES1_VERSION,
        n_heads,
        head_dim,
        15,
        code_bits,
        code_bytes,
        8,
        7,
        total_rows,
        codes_off,
        scales_off,
        CODEBOOK_DIGEST_U32,
        0,
        meta_crc,
        0,
    )
    path.write_bytes(hdr + shared_meta + bytes(total_rows * code_bytes) + bytes(total_rows))


def _add_trellis(dst: dict[str, Any], base: str, out_d: int, in_d: int) -> None:
    dst[f"{base}.trellis"] = tensor_entry(
        np.zeros((in_d // 16, out_d // 16, 96), dtype="<u2"), "U16"
    )
    dst[f"{base}.suh"] = tensor_entry(np.ones((in_d,), dtype="<f2"), "F16")
    dst[f"{base}.svh"] = tensor_entry(np.ones((out_d,), dtype="<f2"), "F16")


def _add_moe(dst: dict[str, Any], pfx: str, ne: int, inter: int, d: int) -> None:
    for pname, out_d, in_d in (
        ("gate_proj", inter, d),
        ("up_proj", inter, d),
        ("down_proj", d, inter),
    ):
        dst[f"{pfx}{pname}.g0.trellis"] = tensor_entry(
            np.zeros((ne, in_d // 16, out_d // 16, 64), dtype="<u2"), "U16"
        )
        dst[f"{pfx}{pname}.g0.suh"] = tensor_entry(np.ones((ne, in_d), dtype="<f2"), "F16")
        dst[f"{pfx}{pname}.g0.svh"] = tensor_entry(np.ones((ne, out_d), dtype="<f2"), "F16")


def _build_synthetic_checkpoint(
    out_dir: Path, *, policy: DenseExportPolicy, ple_code_bits: int, norm_val: float = 0.25
) -> dict[str, Any]:
    """Emit a synthetic 2-layer checkpoint matching `policy` and write/validate `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tc = _synthetic_text_cfg()
    d, hc, hc_lr = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"]
    h, ne, inter, sh_i, vocab = (
        hc * d,
        tc["num_experts"],
        tc["moe_intermediate_size"],
        tc["shared_expert_intermediate_size"],
        tc["vocab_size"],
    )
    gdn_nv, gdn_dv, gdn_ck = (
        tc["linear_num_value_heads"],
        tc["linear_value_head_dim"],
        tc["linear_conv_kernel_dim"],
    )
    gdn_ch = 2 * tc["linear_num_key_heads"] * tc["linear_key_head_dim"] + gdn_nv * gdn_dv
    qsa_hd = tc["head_dim"]
    qsa_out, qsa_kv = tc["num_attention_heads"] * qsa_hd, tc["num_key_value_heads"] * qsa_hd
    idx_hd = tc["indexer_head_dim"]
    idx_out = (tc["indexer_n_heads"] + tc["indexer_kv_heads"]) * idx_hd
    ple_dim, ple_ck = tc["ple_embed_dim"], tc["ple_conv_kernel_size"]
    ple_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def _bf16(shape: tuple[int, ...], val: float = 0.125) -> np.ndarray:
        return capture.f32_to_bf16_u16(np.full(shape, val, dtype=np.float32))

    def _norm(key: str, dim: int) -> None:
        arr = _maybe_fold_norm(
            _bf16((dim,), norm_val), key, False, norm_convention=policy.norm_convention
        )
        tensors[key] = tensor_entry(arr, "BF16")

    def _dense(base: str, n: int, k: int, codec: str, gs: int) -> None:
        if codec == "raw":
            tensors[f"{base}.weight"] = tensor_entry(_bf16((n, k)), "BF16")
        elif codec == "affine":
            p = pack_affine_bf16_u16(_bf16((n, k)), bits=8, group_size=gs)
            tensors[f"{base}.weight"] = tensor_entry(p["weight"], "U32")
            tensors[f"{base}.scales"] = tensor_entry(p["scales"], "BF16")
            tensors[f"{base}.biases"] = tensor_entry(p["biases"], "BF16")
        else:
            _add_trellis(tensors, base, n, k)

    # Root
    emit_aux_matrix(
        tensors, "language_model.model.embed_tokens", _bf16((vocab, d)), codec="affine", gs=64
    )
    _dense("language_model.lm_head", vocab, d, policy.lm_head_codec, policy.lm_head_group_size)
    _norm("language_model.model.hyper_connection_mixer.hc_norm.weight", h)
    emit_aux_matrix(
        tensors,
        "language_model.model.hyper_connection_mixer.input_mix_weight_down",
        _bf16((hc_lr, h)),
        codec=policy.aux_codec,
        gs=policy.aux_group_size,
    )
    emit_aux_matrix(
        tensors,
        "language_model.model.hyper_connection_mixer.input_mix_weight_up",
        _bf16((h, hc_lr)),
        codec=policy.aux_codec,
        gs=policy.aux_group_size,
    )

    for l_idx in range(2):
        lp = f"language_model.model.layers.{l_idx}."
        l_tr, l_ax = policy.layer_trunk_codec(l_idx), policy.layer_aux_codec(l_idx)
        for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
            _norm(f"{lp}{hc_n}.hc_norm.weight", h)
            tensors[f"{lp}{hc_n}.block_inject_weight.weight"] = tensor_entry(_bf16((hc, h)), "BF16")
            emit_aux_matrix(
                tensors,
                f"{lp}{hc_n}.input_mix_weight_down",
                _bf16((hc_lr, h)),
                codec=l_ax,
                gs=policy.aux_group_size,
            )
            emit_aux_matrix(
                tensors,
                f"{lp}{hc_n}.input_mix_weight_up",
                _bf16((h, hc_lr)),
                codec=l_ax,
                gs=policy.aux_group_size,
            )
        if l_idx == 0:
            for p, n, k in (
                ("in_proj_qkv", gdn_ch, d),
                ("in_proj_z", gdn_nv * gdn_dv, d),
                ("out_proj", d, gdn_nv * gdn_dv),
            ):
                _dense(f"{lp}linear_attn.{p}", n, k, l_tr, policy.trunk_group_size)
            for ab in ("in_proj_a", "in_proj_b"):
                emit_aux_matrix(
                    tensors, f"{lp}linear_attn.{ab}", _bf16((gdn_nv, d)), codec=l_ax, gs=128
                )
            tensors[f"{lp}linear_attn.conv1d.weight"] = tensor_entry(
                _bf16((gdn_ch, gdn_ck, 1)), "BF16"
            )
            tensors[f"{lp}linear_attn.A_log"] = tensor_entry(_bf16((gdn_nv,)), "BF16")
            tensors[f"{lp}linear_attn.dt_bias"] = tensor_entry(_bf16((gdn_nv,)), "BF16")
            tensors[f"{lp}linear_attn.norm.weight"] = tensor_entry(
                _bf16((gdn_dv,), norm_val), "BF16"
            )
        else:
            for p, n, k in (
                ("q_proj", 2 * qsa_out, d),
                ("k_proj", qsa_kv, d),
                ("v_proj", qsa_kv, d),
                ("o_proj", d, qsa_out),
                ("indexer.index_qk_proj", idx_out, d),
            ):
                _dense(f"{lp}self_attn.{p}", n, k, l_tr, policy.trunk_group_size)
            for nrel, dim in (
                ("self_attn.q_norm.weight", qsa_hd),
                ("self_attn.k_norm.weight", qsa_hd),
                ("self_attn.indexer.q_layernorm.weight", idx_hd),
                ("self_attn.indexer.k_layernorm.weight", idx_hd),
                ("ple.norm_key.weight", h),
                ("ple.norm_query.weight", h),
                ("ple.norm_conv.weight", h),
            ):
                _norm(f"{lp}{nrel}", dim)
            emit_aux_matrix(
                tensors,
                f"{lp}ple.key_proj",
                _bf16((h, ple_dim)),
                codec=l_ax,
                gs=policy.aux_group_size,
            )
            emit_aux_matrix(
                tensors,
                f"{lp}ple.value_proj",
                _bf16((d, ple_dim)),
                codec=l_ax,
                gs=policy.aux_group_size,
            )
            tensors[f"{lp}ple.conv1d.weight"] = tensor_entry(_bf16((h, ple_ck, 1)), "BF16")
            tensors[f"{lp}ple.ple_embedding.layer_multipliers"] = tensor_entry(
                np.ones((tc["ngram_size"],), dtype="<i8"), "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_heads_vocab_sizes"] = tensor_entry(
                np.ones((ple_heads,), dtype="<i8"), "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_heads_offsets"] = tensor_entry(
                np.arange(ple_heads, dtype="<i8"), "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_embedding.weight_scale"] = tensor_entry(
                _bf16((1,), 1.0), "BF16"
            )
        tensors[f"{lp}mlp.gate.weight"] = tensor_entry(_bf16((ne, d)), "BF16")
        tensors[f"{lp}mlp.shared_expert_gate.weight"] = tensor_entry(_bf16((1, d)), "BF16")
        for p, n, k in (("gate_proj", sh_i, d), ("up_proj", sh_i, d), ("down_proj", d, sh_i)):
            _dense(f"{lp}mlp.shared_expert.{p}", n, k, l_tr, policy.trunk_group_size)
        _add_moe(tensors, f"{lp}mlp.switch_mlp.", ne, inter, d)

    # MTP
    mtp, ml0 = "language_model.mtp.", "language_model.mtp.layers.0."
    for nrel, dim in (
        ("pre_fc_norm_embedding.weight", d),
        ("pre_fc_norm_hidden.weight", h),
        ("hyper_connection_mixer.hc_norm.weight", h),
    ):
        _norm(f"{mtp}{nrel}", dim)
    for arel, shp in (
        ("fc_embedding", (d, d)),
        ("fc_hidden", (d, d)),
        ("hyper_connection_mixer.input_mix_weight_down", (hc_lr, h)),
        ("hyper_connection_mixer.input_mix_weight_up", (h, hc_lr)),
    ):
        emit_aux_matrix(tensors, f"{mtp}{arel}", _bf16(shp), codec="affine", gs=64)
    for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
        _norm(f"{ml0}{hc_n}.hc_norm.weight", h)
        tensors[f"{ml0}{hc_n}.block_inject_weight.weight"] = tensor_entry(_bf16((hc, h)), "BF16")
        emit_aux_matrix(
            tensors, f"{ml0}{hc_n}.input_mix_weight_down", _bf16((hc_lr, h)), codec="affine", gs=64
        )
        emit_aux_matrix(
            tensors, f"{ml0}{hc_n}.input_mix_weight_up", _bf16((h, hc_lr)), codec="affine", gs=64
        )
    for nrel, dim in (
        ("self_attn.q_norm.weight", qsa_hd),
        ("self_attn.k_norm.weight", qsa_hd),
        ("self_attn.indexer.q_layernorm.weight", idx_hd),
        ("self_attn.indexer.k_layernorm.weight", idx_hd),
    ):
        _norm(f"{ml0}{nrel}", dim)
    tensors[f"{ml0}mlp.gate.weight"] = tensor_entry(_bf16((ne, d)), "BF16")
    tensors[f"{ml0}mlp.shared_expert_gate.weight"] = tensor_entry(_bf16((1, d)), "BF16")
    for p, n, k in (
        ("self_attn.q_proj", 2 * qsa_out, d),
        ("self_attn.k_proj", qsa_kv, d),
        ("self_attn.v_proj", qsa_kv, d),
        ("self_attn.o_proj", d, qsa_out),
        ("self_attn.indexer.index_qk_proj", idx_out, d),
        ("mlp.shared_expert.gate_proj", sh_i, d),
        ("mlp.shared_expert.up_proj", sh_i, d),
        ("mlp.shared_expert.down_proj", d, sh_i),
    ):
        _add_trellis(tensors, f"{ml0}{p}", n, k)
    _add_moe(tensors, f"{ml0}mlp.switch_mlp.", ne, inter, d)

    write_safetensors_atomic(
        out_dir / "model-00001-of-00001.safetensors", tensors, allowed_write_roots=(out_dir.parent,)
    )
    _write_minimal_q4ples1(out_dir / "ple_table.bin", code_bits=ple_code_bits)
    topo = export.build_architecture_topology(tc, norm_convention=policy.norm_convention)
    aff_specs = export.expected_affine_specs(
        tc,
        embed_bits=8,
        mtp_layer0_dense="stq_k6",
        trunk_codec=policy.trunk_codec,
        trunk_group_size=policy.trunk_group_size,
        lm_head_codec=policy.lm_head_codec,
        lm_head_group_size=policy.lm_head_group_size,
        bf16_prefix_layers=policy.bf16_prefix_layers,
        aux_codec=policy.aux_codec,
        aux_group_size=policy.aux_group_size,
    )
    export.write_and_validate_checkpoint_manifest(
        out_dir,
        architecture_id=capture.MODEL_TYPE,
        num_layers=2,
        hidden_size=d,
        eos_token_ids=(2,),
        topology=topo,
        affine_specs=aff_specs,
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(out_dir,),
        allowed_write_roots=(out_dir.parent,),
    )
    return tc


def test_ple_6bit_meta_and_norm_convention_all_12_families() -> None:
    """6-bit PLE arm metadata is registered; zero_centred keeps exact raw w across all 12 RMSNorm suffixes."""
    m6 = PLE_ARM_META["u_6p10_f6"]
    assert (m6["canon"], m6["code_bits"], m6["code_bytes"], m6["row_bytes"], m6["uniform_f"]) == (
        "ours_unif_6p10",
        768,
        96,
        97,
        6,
    )
    assert resolve_ple_arm_name("u_6p10_f6") == "ours_unif_6p10"
    assert [ple_arm_for_bits(b) for b in (3, 4, 5, 6)] == [
        "u_3p10_f3",
        "u_4p10_f4",
        "u_5p10_f5",
        "u_6p10_f6",
    ]
    with pytest.raises(ValueError, match="unsupported ple_bits"):
        ple_arm_for_bits(7)

    raw_w = capture.f32_to_bf16_u16(np.array([-0.25, 0.0, 0.5], dtype=np.float32))
    folded_exp = capture.f32_to_bf16_u16(np.array([0.75, 1.0, 1.5], dtype=np.float32))
    assert len(RMSNORM_PLUS_ONE_SUFFIXES) == 12
    for sfx in RMSNORM_PLUS_ONE_SUFFIXES:
        key = f"language_model.model.layers.0{sfx}"
        assert np.array_equal(
            _maybe_fold_norm(raw_w, key, False, norm_convention="plus_one_bf16"), folded_exp
        )
        assert np.array_equal(
            _maybe_fold_norm(raw_w, key, False, norm_convention="zero_centred"), raw_w
        )
        with pytest.raises(ValueError, match="incompatible"):
            _maybe_fold_norm(raw_w, key, True, norm_convention="zero_centred")

    gdn_key = "language_model.model.layers.0.linear_attn.norm.weight"
    assert np.array_equal(
        _maybe_fold_norm(raw_w, gdn_key, False, norm_convention="plus_one_bf16"), raw_w
    )
    assert np.array_equal(
        _maybe_fold_norm(raw_w, gdn_key, False, norm_convention="zero_centred"), raw_w
    )


def test_synthetic_unified_checkpoint_roundtrip_malformed_and_legacy_verify(tmp_path: Path) -> None:
    """Synthetic 2-layer unified (BF16 prefix + affine + zero_centred + PLE6) and legacy v1 checkpoints verify cleanly."""
    pol_high = DenseExportPolicy(
        norm_convention="zero_centred",
        trunk_codec="affine",
        trunk_group_size=64,
        lm_head_codec="affine",
        lm_head_group_size=64,
        bf16_prefix_layers=1,
        aux_codec="raw",
        aux_group_size=64,
        ple_bits=6,
    )
    ckpt_hi = tmp_path / "ckpt_hi"
    _build_synthetic_checkpoint(ckpt_hi, policy=pol_high, ple_code_bits=768)
    man_hi = json.loads((ckpt_hi / "manifest.json").read_text(encoding="utf-8"))
    assert man_hi["architecture"]["topology"]["norm_convention"] == "zero_centred"
    assert (
        man_hi["tensors"]["language_model.model.layers.0.linear_attn.in_proj_qkv.weight"]["codec"]
        == "raw"
    )
    assert man_hi["tensors"]["language_model.model.layers.1.self_attn.q_proj"]["codec"] == "affine"
    assert man_hi["tensors"]["language_model.lm_head"]["codec"] == "affine"
    assert man_hi["aux_containers"]["ple"]["code_bits"] == 768
    sd_hi = export.verify_exported_checkpoint(
        ckpt_hi,
        require_ple=True,
        require_tokenizer=False,
        require_license=False,
        allowed_read_roots=(tmp_path,),
    )
    assert sd_hi["verdict"] == "PASS"

    with capture.ShardedSafetensorsReader.from_single_file(
        ckpt_hi / "model-00001-of-00001.safetensors", allowed_read_roots=(tmp_path,)
    ) as rr:
        w0 = seq.dequant_exported_dense_or_affine(
            rr, "language_model.model.layers.0.linear_attn.in_proj_qkv", {"group_size": 64}
        )
        w1 = seq.dequant_exported_dense_or_affine(
            rr, "language_model.model.layers.1.self_attn.q_proj", {"group_size": 64}
        )
        assert np.allclose(capture.bf16_u16_to_f32(w0), 0.125, atol=0.0)
        assert np.allclose(capture.bf16_u16_to_f32(w1), 0.125, atol=1e-2)

    ckpt_v1 = tmp_path / "ckpt_v1"
    _build_synthetic_checkpoint(ckpt_v1, policy=DEFAULT_LEGACY_POLICY, ple_code_bits=384)
    man_v1 = json.loads((ckpt_v1 / "manifest.json").read_text(encoding="utf-8"))
    assert "norm_convention" not in man_v1["architecture"]["topology"]
    assert (
        export.verify_exported_checkpoint(
            ckpt_v1,
            require_ple=True,
            require_tokenizer=False,
            require_license=False,
            allowed_read_roots=(tmp_path,),
        )["verdict"]
        == "PASS"
    )

    bad_norm = copy.deepcopy(man_hi)
    bad_norm["architecture"]["topology"]["norm_convention"] = "bad_norm"
    (ckpt_hi / "manifest.json").write_text(json.dumps(bad_norm), encoding="utf-8")
    with pytest.raises(ValueError, match="norm_convention"):
        export.verify_exported_checkpoint(
            ckpt_hi,
            require_ple=True,
            require_tokenizer=False,
            require_license=False,
            allowed_read_roots=(tmp_path,),
        )

    bad_dup = copy.deepcopy(man_hi)
    bad_dup["tensors"]["language_model.lm_head.weight"] = {
        "codec": "raw",
        "dtype": "BF16",
        "shape": [256, 256],
        "shard": "model-00001-of-00001.safetensors",
    }
    (ckpt_hi / "manifest.json").write_text(json.dumps(bad_dup), encoding="utf-8")
    with pytest.raises(ValueError):
        export.verify_exported_checkpoint(
            ckpt_hi,
            require_ple=True,
            require_tokenizer=False,
            require_license=False,
            allowed_read_roots=(tmp_path,),
        )


def test_resume_keys_invalidate_on_policy_and_calib_changes() -> None:
    """Policy and calib_digest changes invalidate Stage B resume signatures; legacy v1 keeps identical keys."""
    base_kw: dict[str, Any] = dict(
        n_layers=2,
        bf16_sig="bf16sig",
        embed_bits=8,
        col_chunk=8192,
        mtp_expert_bpw=4.0,
        mtp_layer0_dense="stq_k6",
        source_norms_already_folded=False,
        use_calib=True,
        eff_calib_seqs=16,
        calib_selector="v3",
        calib_digest="caldig_a",
        layer_fisher_digests=[None, None],
        root_fisher_digest=None,
        use_cs_root=False,
        cs_eps=0.015,
        cs_mode="block128",
        cs_max_block_rms=2.0,
        sequential_quant_path=True,
        affine_gptq=True,
        polish_scales=True,
        perm_shas=["p0", "p1"],
        stage_a_sigs=["sa0", "sa1"],
        stage_a_all_sig="sa_all",
        ple_bin_sig="ple0",
        ple_strict_sig="ples0",
    )
    s_leg = _compute_stage_b_resume_sigs(**base_kw, policy=DEFAULT_LEGACY_POLICY)
    pol_zc = DenseExportPolicy(norm_convention="zero_centred", ple_bits=4)
    s_zc = _compute_stage_b_resume_sigs(**base_kw, policy=pol_zc)
    assert s_zc[2] != s_leg[2] and s_zc[3] != s_leg[3] and s_zc[4] != s_leg[4]

    pol_p1 = DenseExportPolicy(
        norm_convention="zero_centred",
        trunk_codec="affine",
        lm_head_codec="affine",
        aux_codec="raw",
        bf16_prefix_layers=1,
        ple_bits=6,
    )
    s_p1 = _compute_stage_b_resume_sigs(**base_kw, policy=pol_p1)
    assert s_p1[2][0] != s_zc[2][0] and s_p1[2][1] != s_zc[2][1] and s_p1[3] != s_zc[3]

    s_cal_b = _compute_stage_b_resume_sigs(**{**base_kw, "calib_digest": "caldig_b"}, policy=pol_p1)
    assert s_cal_b[2] != s_p1[2] and s_cal_b[3] != s_p1[3]


def test_calib_bundle_wiring_and_v2_atomic_all_cli_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """calib_wiring audits bundles against public_kld_npz; v2 --stage all runs atomic experts->export under one lock."""
    base = tmp_path / "site"
    sv = {
        "research_root": str(base / "res"),
        "calib_root": str(base / "cal"),
        "lock_path": str(base / "locks" / "quant.lock"),
        "candidate_root": str(base / "out"),
        "cache_root": str(base / "cache"),
    }
    for k in ("research_root", "calib_root", "candidate_root", "cache_root"):
        Path(sv[k]).mkdir(parents=True, exist_ok=True)
    Path(sv["lock_path"]).parent.mkdir(parents=True, exist_ok=True)
    site_p = tmp_path / "site.json"
    site_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "s2",
                "vars": sv,
                "allowed_read_roots": [sv["research_root"], sv["calib_root"], sv["candidate_root"]],
                "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
                "allowed_cache_roots": [sv["cache_root"]],
                "allowed_lock_paths": [sv["lock_path"]],
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(77)
    cal_toks = rng.integers(100, 20_000, size=(6, DOC_LEN), dtype=np.int64)
    ev_toks = rng.integers(30_000, 60_000, size=(2, DOC_LEN), dtype=np.int64)
    pub_p = Path(sv["calib_root"]) / "public_kld.npz"
    np.savez(pub_p, input_ids=ev_toks)
    bdir = Path(sv["calib_root"]) / "b1"
    bdir.mkdir(parents=True, exist_ok=True)
    tok_p = bdir / "tokens.npz"
    np.savez(tok_p, input_ids=cal_toks)
    mp = bdir / "bundle.json"
    mp.write_text(
        json.dumps(
            {
                "schema_version": CALIB_BUNDLE_SCHEMA_VERSION,
                "bundle_id": "e_ap_test",
                "tokens_file": "tokens.npz",
                "tokens_sha256": hashlib.sha256(tok_p.read_bytes()).hexdigest(),
                "n_seqs": 6,
                "window_len": DOC_LEN,
                "domain_mixture": {"code": 2, "math": 4},
                "tokenizer_revision": "qwen4-35b-a3b-r1",
                "generation": {"seed": 7, "temperature": 0.7, "top_p": 0.95},
                "source_license": "Apache-2.0",
                "source_provenance": "synthetic test",
            }
        ),
        encoding="utf-8",
    )

    raw = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    pol = resolve_recipe(6.1)
    raw["schema_version"] = UNIFIED_SCHEMA_VERSION
    raw["calib"].update(
        {
            "public_kld_npz": str(pub_p),
            "expert_calib_bundle": str(mp),
            "dense_calib_bundle": str(mp),
            "dense_calib_seqs": 4,
        }
    )
    raw["budget"]["min_calib_seqs"] = 4
    raw["dense"].update(
        {
            "no_assemble": False,
            "ple_arm": "u_6p10_f6",
            "norm_convention": pol.norm_convention,
            "trunk_codec": pol.trunk_codec,
            "trunk_group_size": pol.trunk_group_size,
            "lm_head_codec": pol.lm_head_codec,
            "lm_head_group_size": pol.lm_head_group_size,
            "bf16_prefix_layers": pol.bf16_prefix_layers,
            "aux_codec": pol.aux_codec,
            "aux_group_size": pol.aux_group_size,
            "ple_bits": pol.ple_bits,
        }
    )
    cfg = parse_config(raw, site=site_p)
    exp_res = load_expert_calib_bundle(cfg, pub_p, cfg.site_allowed_read_roots)
    assert exp_res is not None
    e_ids, e_offs, e_aud = exp_res
    assert e_ids.shape == (6, DOC_LEN)
    assert e_offs == {"code": (0, 2 * DOC_LEN), "math": (2 * DOC_LEN, 6 * DOC_LEN)}
    w_tok = mckp_adapters.domain_macro_weights(e_offs, 6 * DOC_LEN)
    assert w_tok.shape == (6 * DOC_LEN,)
    assert e_aud["bundle_id"] == "e_ap_test" and e_aud["public_kld_zero_overlap_verified"] is True
    assert len(e_aud["domain_ordered_calib_digest"]) == 16
    assert e_aud["domain_ordered_calib_digest"] != e_aud["calib_digest"]
    assert e_aud["total_tokens"] == 6 * DOC_LEN

    den_res = load_dense_calib_bundle(cfg, pub_p, cfg.site_allowed_read_roots)
    assert den_res is not None
    d_ids, d_aud = den_res
    assert d_ids.shape == (4, DOC_LEN)
    assert d_aud["calib_digest"] == hashlib.sha256(d_ids.tobytes()).hexdigest()[:16]
    assert d_aud["domain_mixture"] == {"code": 2, "math": 2}
    assert d_aud["source_domain_mixture"] == {"code": 2, "math": 4}
    assert d_aud["row_order"] == "sorted_domain_contiguous"

    with pytest.raises(ValueError, match=r"requires calib\.public_kld_npz"):
        load_expert_calib_bundle(cfg, None, cfg.site_allowed_read_roots)

    cfg_file = tmp_path / "v2_61.json"
    cfg_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    out_ckpt = Path(sv["candidate_root"]) / "ckpt_61"
    assert (
        cli.main(
            [
                "run",
                "--config",
                str(cfg_file),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_ckpt),
                "--stage",
                "all",
                "--dry-run",
            ]
        )
        == 0
    )
    dry = json.loads(capsys.readouterr().out)
    assert dry["inprocess_stages"] == ["experts", "export"]
    assert dry["inprocess_export"]["policy"]["ple_bits"] == 6
    assert not Path(dry["inprocess_export"]["experts_dir"]).is_relative_to(out_ckpt)

    lock_calls = 0

    def _fake_lock(_cfg: Any) -> Any:
        nonlocal lock_calls
        lock_calls += 1
        return nullcontext()

    with (
        mock.patch.object(cli.driver, "acquire_site_lock", side_effect=_fake_lock),
        mock.patch.object(
            cli.driver, "run_experts", return_value={"backends": {"triton": 1}}
        ) as m_exp,
        mock.patch.object(
            cli.driver,
            "run_export",
            return_value={"stage_d": {"verdict": "PASS"}, "backends": {"triton": 2}},
        ) as m_ex,
    ):
        assert (
            cli.main(
                [
                    "run",
                    "--config",
                    str(cfg_file),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(out_ckpt),
                    "--stage",
                    "all",
                ]
            )
            == 0
        )
    live = json.loads(capsys.readouterr().out)
    assert lock_calls == 1 and live["stages"] == ["experts", "export"] and live["verdict"] == "PASS"
    assert m_exp.call_args.kwargs["arm_name"] == cfg.dense.expert_arm
    assert (
        m_exp.call_args.kwargs["acquire_lock"] is False
        and m_ex.call_args.kwargs["acquire_lock"] is False
    )
    assert Path(m_ex.call_args.kwargs["wave3_experts_dir"]) == Path(
        m_exp.call_args.kwargs["out_dir"]
    )
