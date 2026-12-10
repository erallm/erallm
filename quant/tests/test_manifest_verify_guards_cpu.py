"""0-GPU CPU regression tests for native v1 manifest, Stage D verification, and path guards."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import erallm_format
from erallm_quant import capture, export, trellis
from erallm_quant.export.manifest_adapter import (
    build_architecture_topology,
    collect_checkpoint_tensors,
    write_and_validate_checkpoint_manifest,
)

_EXPECTED_REQUIRED_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {
        "layer_types",
        "hc_count",
        "hc_lowrank",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "rms_norm_eps",
        "output_gate_type",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_parameters",
        "vocab_size",
        "ple_layer_ids",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "ngram_size",
        "heads_per_ngram",
    }
)
_EXPECTED_PLE_TOPOLOGY_KEYS: frozenset[str] = frozenset(
    {
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "split_ngram_parts",
    }
)
_QWEN4_INDEXER_KEYS: frozenset[str] = frozenset(
    {"indexer_n_heads", "indexer_kv_heads", "indexer_head_dim"}
)


def _write_valid_ple_table(path: Path, *, code_bits: int = 512, total_rows: int = 32) -> Path:
    rng = np.random.default_rng(20261209)
    n_heads = 16
    code_bytes = code_bits // 8
    mult, mask = trellis.trellis_w15_pair_strict((code_bits // 128) * 16)
    pairs = np.tile(np.array([mult, mask], dtype="<u4"), (n_heads, 1))
    hdr = export.pack_ple_bin_header(
        code_bits=code_bits,
        total_rows=total_rows,
        uniform_f=4,
        trellis_pairs_16=pairs,
        mu_fp8_u8=np.zeros((n_heads, 128), dtype=np.uint8),
        mu_scale_f32=np.full((n_heads,), 0.01, dtype=np.float32),
        scale_lo_f32=np.full((n_heads,), -4.0, dtype=np.float32),
        scale_step_f32=np.full((n_heads,), 0.03, dtype=np.float32),
    )
    codes = rng.integers(0, 256, size=(total_rows, code_bytes), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(total_rows,), dtype=np.uint8)
    path.write_bytes(hdr + codes.tobytes() + scales.tobytes())
    return path


def _add_dense_k6(
    dst: dict[str, tuple[str, list[int], bytes]], base: str, k_in: int, n_out: int
) -> None:
    dst[f"{base}.trellis"] = export.tensor_entry(
        np.zeros((k_in // 16, n_out // 16, 96), dtype=np.uint16), "U16"
    )
    dst[f"{base}.suh"] = export.tensor_entry(np.ones((k_in,), dtype=np.float16), "F16")
    dst[f"{base}.svh"] = export.tensor_entry(np.ones((n_out,), dtype=np.float16), "F16")


def _add_moe_group(
    dst: dict[str, tuple[str, list[int], bytes]],
    base: str,
    ne: int,
    k_in: int,
    n_out: int,
    *,
    rate_n: int = 64,
) -> None:
    dst[f"{base}.trellis"] = export.tensor_entry(
        np.zeros((ne, k_in // 16, n_out // 16, rate_n), dtype=np.uint16), "U16"
    )
    dst[f"{base}.suh"] = export.tensor_entry(np.ones((ne, k_in), dtype=np.float16), "F16")
    dst[f"{base}.svh"] = export.tensor_entry(np.ones((ne, n_out), dtype=np.float16), "F16")


def _add_affine(
    dst: dict[str, tuple[str, list[int], bytes]],
    base: str,
    n_rows: int,
    k_cols: int,
    *,
    bits: int = 8,
    group_size: int = 64,
) -> None:
    ng = k_cols // group_size
    wc = (ng * group_size * bits) // 32
    dst[f"{base}.weight"] = export.tensor_entry(np.zeros((n_rows, wc), dtype=np.uint32), "U32")
    dst[f"{base}.scales"] = export.tensor_entry(
        np.full((n_rows, ng), 0x3C00, dtype=np.uint16), "BF16"
    )
    dst[f"{base}.biases"] = export.tensor_entry(np.zeros((n_rows, ng), dtype=np.uint16), "BF16")


def _bf16(shape: tuple[int, ...]) -> tuple[str, list[int], bytes]:
    return export.tensor_entry(np.full(shape, 0x3F80, dtype=np.uint16), "BF16")


def _write_minimal_tokenizer(ckpt_dir: Path, *, gen_eos: Any) -> None:
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 125, "content": "<|im_start|>", "special": True},
            {"id": 126, "content": "<|im_end|>", "special": True},
            {"id": 127, "content": "<|endoftext|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (ckpt_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": gen_eos}), encoding="utf-8"
    )
    (ckpt_dir / "LICENSE").write_text("Apache-2.0 synthetic test license\n", encoding="utf-8")


def _write_synthetic_qwen4_checkpoint_cpu(
    ckpt_dir: Path,
    *,
    text_eos: int = 248044,
    gen_eos: Any = (248046, 248044),
    manifest_eos: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], erallm_format.Manifest]:
    """Build a complete, Stage-D-passing synthetic 2-layer `qwen4_moe` checkpoint on pure CPU."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    d, hc, hc_lr = 256, 4, 64
    h = hc * d
    ne, inter, sh_i, vocab = 32, 128, 128, 128
    nk, nv, dk, dv, gdn_ck = 2, 2, 64, 64, 4
    gdn_vd = nv * dv
    gdn_ch = 2 * nk * dk + gdn_vd
    nq, nkv, hd = 2, 2, 64
    qsa_out = nq * hd
    qsa_qrows, qsa_kvrows = 2 * qsa_out, nkv * hd
    idx_nh, idx_nkv, idx_hd = 1, 1, 64
    idx_out = (idx_nh + idx_nkv) * idx_hd
    ple_dim, ple_ck = 2048, 4

    tc: dict[str, Any] = {
        "model_type": capture.TEXT_MODEL_TYPE,
        "vocab_size": vocab,
        "hidden_size": d,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hc_count": hc,
        "hc_lowrank": hc_lr,
        "num_experts": ne,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": sh_i,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": dk,
        "linear_value_head_dim": dv,
        "linear_conv_kernel_dim": gdn_ck,
        "output_gate_type": "sigmoid",
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "indexer_n_heads": idx_nh,
        "indexer_kv_heads": idx_nkv,
        "indexer_head_dim": idx_hd,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
        },
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_dim,
        "ple_conv_kernel_size": ple_ck,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 16,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 1,
        "seed": 42,
        "eos_token_id": text_eos,
    }
    ple_c = capture.derive_ple_constants(
        vocab_size=vocab,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=16,
        make_divisible_by=16,
        split_ngram_parts=1,
        seed=42,
    )

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    _add_dense_k6(tensors, "language_model.lm_head", d, vocab)
    _add_affine(tensors, "language_model.model.embed_tokens", vocab, d, bits=8, group_size=64)
    tensors["language_model.model.hyper_connection_mixer.hc_norm.weight"] = _bf16((h,))
    _add_affine(
        tensors, "language_model.model.hyper_connection_mixer.input_mix_weight_down", hc_lr, h
    )
    _add_affine(
        tensors, "language_model.model.hyper_connection_mixer.input_mix_weight_up", h, hc_lr
    )

    for l_idx, lt in enumerate(tc["layer_types"]):
        lp = f"language_model.model.layers.{l_idx}."
        for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
            tensors[f"{lp}{hc_n}.hc_norm.weight"] = _bf16((h,))
            tensors[f"{lp}{hc_n}.block_inject_weight.weight"] = _bf16((hc, h))
            _add_affine(tensors, f"{lp}{hc_n}.input_mix_weight_down", hc_lr, h)
            _add_affine(tensors, f"{lp}{hc_n}.input_mix_weight_up", h, hc_lr)
        if lt == "linear_attention":
            _add_dense_k6(tensors, f"{lp}linear_attn.in_proj_qkv", d, gdn_ch)
            _add_dense_k6(tensors, f"{lp}linear_attn.in_proj_z", d, gdn_vd)
            _add_dense_k6(tensors, f"{lp}linear_attn.out_proj", gdn_vd, d)
            _add_affine(tensors, f"{lp}linear_attn.in_proj_a", nv, d, bits=8, group_size=128)
            _add_affine(tensors, f"{lp}linear_attn.in_proj_b", nv, d, bits=8, group_size=128)
            tensors[f"{lp}linear_attn.conv1d.weight"] = _bf16((gdn_ch, gdn_ck, 1))
            tensors[f"{lp}linear_attn.A_log"] = _bf16((nv,))
            tensors[f"{lp}linear_attn.dt_bias"] = _bf16((nv,))
            tensors[f"{lp}linear_attn.norm.weight"] = _bf16((dv,))
        else:
            _add_dense_k6(tensors, f"{lp}self_attn.q_proj", d, qsa_qrows)
            _add_dense_k6(tensors, f"{lp}self_attn.k_proj", d, qsa_kvrows)
            _add_dense_k6(tensors, f"{lp}self_attn.v_proj", d, qsa_kvrows)
            _add_dense_k6(tensors, f"{lp}self_attn.o_proj", qsa_out, d)
            _add_dense_k6(tensors, f"{lp}self_attn.indexer.index_qk_proj", d, idx_out)
            tensors[f"{lp}self_attn.q_norm.weight"] = _bf16((hd,))
            tensors[f"{lp}self_attn.k_norm.weight"] = _bf16((hd,))
            tensors[f"{lp}self_attn.indexer.q_layernorm.weight"] = _bf16((idx_hd,))
            tensors[f"{lp}self_attn.indexer.k_layernorm.weight"] = _bf16((idx_hd,))
        if (l_idx + 1) in tc["ple_layer_ids"]:
            _add_affine(tensors, f"{lp}ple.key_proj", h, ple_dim)
            _add_affine(tensors, f"{lp}ple.value_proj", d, ple_dim)
            tensors[f"{lp}ple.norm_key.weight"] = _bf16((h,))
            tensors[f"{lp}ple.norm_query.weight"] = _bf16((h,))
            tensors[f"{lp}ple.norm_conv.weight"] = _bf16((h,))
            tensors[f"{lp}ple.conv1d.weight"] = _bf16((h, ple_ck, 1))
            tensors[f"{lp}ple.ple_embedding.layer_multipliers"] = export.tensor_entry(
                ple_c["layer_multipliers"], "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_heads_vocab_sizes"] = export.tensor_entry(
                ple_c["ngram_heads_vocab_sizes"], "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_heads_offsets"] = export.tensor_entry(
                ple_c["ngram_heads_offsets"], "I64"
            )
            tensors[f"{lp}ple.ple_embedding.ngram_embedding.weight_scale"] = _bf16((1,))
        tensors[f"{lp}mlp.gate.weight"] = _bf16((ne, d))
        tensors[f"{lp}mlp.shared_expert_gate.weight"] = _bf16((1, d))
        _add_dense_k6(tensors, f"{lp}mlp.shared_expert.gate_proj", d, sh_i)
        _add_dense_k6(tensors, f"{lp}mlp.shared_expert.up_proj", d, sh_i)
        _add_dense_k6(tensors, f"{lp}mlp.shared_expert.down_proj", sh_i, d)
        _add_moe_group(tensors, f"{lp}mlp.switch_mlp.gate_proj.g0", ne, d, inter)
        _add_moe_group(tensors, f"{lp}mlp.switch_mlp.up_proj.g0", ne, d, inter)
        _add_moe_group(tensors, f"{lp}mlp.switch_mlp.down_proj.g0", ne, inter, d)

    mtp = "language_model.mtp."
    tensors[f"{mtp}pre_fc_norm_embedding.weight"] = _bf16((d,))
    tensors[f"{mtp}pre_fc_norm_hidden.weight"] = _bf16((h,))
    _add_affine(tensors, f"{mtp}fc_embedding", d, d)
    _add_affine(tensors, f"{mtp}fc_hidden", d, d)
    tensors[f"{mtp}hyper_connection_mixer.hc_norm.weight"] = _bf16((h,))
    _add_affine(tensors, f"{mtp}hyper_connection_mixer.input_mix_weight_down", hc_lr, h)
    _add_affine(tensors, f"{mtp}hyper_connection_mixer.input_mix_weight_up", h, hc_lr)
    ml0 = f"{mtp}layers.0."
    for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
        tensors[f"{ml0}{hc_n}.hc_norm.weight"] = _bf16((h,))
        tensors[f"{ml0}{hc_n}.block_inject_weight.weight"] = _bf16((hc, h))
        _add_affine(tensors, f"{ml0}{hc_n}.input_mix_weight_down", hc_lr, h)
        _add_affine(tensors, f"{ml0}{hc_n}.input_mix_weight_up", h, hc_lr)
    tensors[f"{ml0}self_attn.q_norm.weight"] = _bf16((hd,))
    tensors[f"{ml0}self_attn.k_norm.weight"] = _bf16((hd,))
    tensors[f"{ml0}self_attn.indexer.q_layernorm.weight"] = _bf16((idx_hd,))
    tensors[f"{ml0}self_attn.indexer.k_layernorm.weight"] = _bf16((idx_hd,))
    tensors[f"{ml0}mlp.gate.weight"] = _bf16((ne, d))
    tensors[f"{ml0}mlp.shared_expert_gate.weight"] = _bf16((1, d))
    _add_dense_k6(tensors, f"{ml0}self_attn.q_proj", d, qsa_qrows)
    _add_dense_k6(tensors, f"{ml0}self_attn.k_proj", d, qsa_kvrows)
    _add_dense_k6(tensors, f"{ml0}self_attn.v_proj", d, qsa_kvrows)
    _add_dense_k6(tensors, f"{ml0}self_attn.o_proj", qsa_out, d)
    _add_dense_k6(tensors, f"{ml0}self_attn.indexer.index_qk_proj", d, idx_out)
    _add_dense_k6(tensors, f"{ml0}mlp.shared_expert.gate_proj", d, sh_i)
    _add_dense_k6(tensors, f"{ml0}mlp.shared_expert.up_proj", d, sh_i)
    _add_dense_k6(tensors, f"{ml0}mlp.shared_expert.down_proj", sh_i, d)
    _add_moe_group(tensors, f"{ml0}mlp.switch_mlp.gate_proj", ne, d, inter)
    _add_moe_group(tensors, f"{ml0}mlp.switch_mlp.up_proj", ne, d, inter)
    _add_moe_group(tensors, f"{ml0}mlp.switch_mlp.down_proj", ne, inter, d)

    export.write_safetensors_atomic(
        ckpt_dir / "model-00001-of-00001.safetensors",
        tensors,
        metadata={"format": "pt", "codec": erallm_format.CODEC_ID},
        allowed_write_roots=(ckpt_dir.parent,),
    )
    _write_valid_ple_table(
        ckpt_dir / "ple_table.bin", code_bits=512, total_rows=int(ple_c["raw_total_rows"])
    )
    _write_minimal_tokenizer(
        ckpt_dir, gen_eos=list(gen_eos) if isinstance(gen_eos, tuple) else gen_eos
    )

    eff_eos = (
        manifest_eos
        if manifest_eos is not None
        else ((int(gen_eos),) if isinstance(gen_eos, int) else tuple(int(x) for x in gen_eos))
    )
    _, manifest = write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id=capture.MODEL_TYPE,
        num_layers=2,
        hidden_size=d,
        eos_token_ids=eff_eos,
        topology=build_architecture_topology(tc),
        affine_specs=export.expected_affine_specs(tc, embed_bits=8, mtp_layer0_dense="stq_k6"),
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(ckpt_dir.parent,),
    )
    return tc, manifest


def test_stage_d_fails_closed_on_missing_required_topology_keys(tmp_path: Path) -> None:
    """Item 3: Stage D never skips architecture checks on missing hc_count or any required topology key."""
    base_dir = tmp_path / "ckpt_qwen4_base"
    _write_synthetic_qwen4_checkpoint_cpu(base_dir)
    ver_ok = export.verify_exported_checkpoint(base_dir, allowed_read_roots=(tmp_path,))
    assert ver_ok["verdict"] == "PASS"

    orig_man = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))

    # First check the exact review trigger: removing only hc_count must fail closed, never skip.
    hc_dir = tmp_path / "ckpt_no_hc_count"
    shutil.copytree(base_dir, hc_dir)
    man_no_hc = copy.deepcopy(orig_man)
    del man_no_hc["architecture"]["topology"]["hc_count"]
    (hc_dir / "manifest.json").write_text(json.dumps(man_no_hc, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="hc_count"):
        export.verify_exported_checkpoint(hc_dir, allowed_read_roots=(tmp_path,))

    # Verify shared constant exists and matches expected required sets.
    assert getattr(capture, "REQUIRED_TOPOLOGY_KEYS", None) == _EXPECTED_REQUIRED_TOPOLOGY_KEYS
    assert getattr(capture, "REQUIRED_PLE_TOPOLOGY_KEYS", None) == _EXPECTED_PLE_TOPOLOGY_KEYS

    # Removing every single required topology key (base + PLE + ple_eos_token_id + indexer) fails closed.
    all_req_keys = sorted(
        _EXPECTED_REQUIRED_TOPOLOGY_KEYS
        | _EXPECTED_PLE_TOPOLOGY_KEYS
        | {"ple_eos_token_id"}
        | _QWEN4_INDEXER_KEYS
    )
    mut_dir = tmp_path / "ckpt_mut_topo"
    shutil.copytree(base_dir, mut_dir)
    for key in all_req_keys:
        man_mut = copy.deepcopy(orig_man)
        assert key in man_mut["architecture"]["topology"], f"baseline missing {key!r}"
        del man_mut["architecture"]["topology"][key]
        (mut_dir / "manifest.json").write_text(json.dumps(man_mut, indent=2), encoding="utf-8")
        with pytest.raises(ValueError):
            export.verify_exported_checkpoint(mut_dir, allowed_read_roots=(tmp_path,))

    # validate_text_config uses the same shared required key set.
    for key in sorted(
        _EXPECTED_REQUIRED_TOPOLOGY_KEYS | _EXPECTED_PLE_TOPOLOGY_KEYS | {"eos_token_id"}
    ):
        bad_cfg = copy.deepcopy(capture.Q4_35B_CFG)
        del bad_cfg[key]
        with pytest.raises(ValueError):
            capture.validate_text_config(bad_cfg)


def test_manifest_rewrite_preserves_existing_manifest_on_failure(tmp_path: Path) -> None:
    """Item 4: failed rewrite with missing shard or bad aux container leaves existing manifest byte-identical."""
    ckpt_dir = tmp_path / "ckpt_rewrite"
    ckpt_dir.mkdir()
    shard_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    _add_dense_k6(shard_tensors, "layers.0.self_attn.o_proj", 128, 128)
    export.write_safetensors_atomic(
        ckpt_dir / "model-00001-of-00001.safetensors",
        shard_tensors,
        allowed_write_roots=(tmp_path,),
    )
    mp, orig_manifest = write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id="synthetic_moe_v1",
        num_layers=1,
        hidden_size=128,
        eos_token_ids=(1,),
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(tmp_path,),
    )
    orig_bytes = mp.read_bytes()

    # Case 1: rewrite referencing a missing shard must fail before modifying manifest.json.
    bad_tensors = {
        "layers.0.self_attn.o_proj": erallm_format.EncodedTensorSpec(
            codec=erallm_format.CODEC_TRELLIS_W15,
            rate_n=96,
            shape=(128, 128),
            shard="model-99999-of-99999.safetensors",
        )
    }
    with pytest.raises(ValueError, match="missing file"):
        write_and_validate_checkpoint_manifest(
            ckpt_dir,
            architecture_id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            eos_token_ids=(1,),
            tensors=bad_tensors,
            allowed_read_roots=(ckpt_dir,),
            allowed_write_roots=(tmp_path,),
        )
    assert mp.read_bytes() == orig_bytes
    assert erallm_format.open_checkpoint(ckpt_dir) == orig_manifest

    # Case 2: rewrite referencing a missing aux container must also leave manifest.json untouched.
    bad_aux = {
        "ple": erallm_format.AuxContainerSpec(
            container=erallm_format.CONTAINER_Q4PLES1,
            version=1,
            file="missing_ple.bin",
            codec=erallm_format.CODEC_TRELLIS_W15,
            codebook_digest=erallm_format.CODEBOOK_DIGEST_SHA256,
            code_bits=512,
            scale_bits=8,
            total_rows=32,
            n_heads=16,
            head_dim=128,
            sha256="0" * 64,
        )
    }
    with pytest.raises(ValueError, match="missing file"):
        write_and_validate_checkpoint_manifest(
            ckpt_dir,
            architecture_id="synthetic_moe_v1",
            num_layers=1,
            hidden_size=128,
            eos_token_ids=(1,),
            aux_containers=bad_aux,
            allowed_read_roots=(ckpt_dir,),
            allowed_write_roots=(tmp_path,),
        )
    assert mp.read_bytes() == orig_bytes
    assert erallm_format.open_checkpoint(ckpt_dir) == orig_manifest


def test_collect_tensors_and_verify_reject_unknown_raw_tensor(tmp_path: Path) -> None:
    """Item 5: unknown tensors (e.g. unexpected.weight U16) fail closed instead of becoming raw."""
    bad_raw_dir = tmp_path / "ckpt_unexpected_u16"
    bad_raw_dir.mkdir()
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    _add_dense_k6(tensors, "layers.0.self_attn.o_proj", 128, 128)
    tensors["unexpected.weight"] = export.tensor_entry(np.zeros((16, 16), dtype=np.uint16), "U16")
    export.write_safetensors_atomic(
        bad_raw_dir / "model-00001-of-00001.safetensors",
        tensors,
        allowed_write_roots=(tmp_path,),
    )
    with pytest.raises(ValueError, match="unexpected\\.weight"):
        collect_checkpoint_tensors(bad_raw_dir, allowed_read_roots=(bad_raw_dir,))

    # Unknown BF16 tensor and unknown trellis/affine names also fail closed.
    bad_bf16_dir = tmp_path / "ckpt_unexpected_bf16"
    bad_bf16_dir.mkdir()
    export.write_safetensors_atomic(
        bad_bf16_dir / "model-00001-of-00001.safetensors",
        {"unexpected.bias": _bf16((16,))},
        allowed_write_roots=(tmp_path,),
    )
    with pytest.raises(ValueError, match="unexpected\\.bias"):
        collect_checkpoint_tensors(bad_bf16_dir, allowed_read_roots=(bad_bf16_dir,))

    bad_tr_dir = tmp_path / "ckpt_unexpected_trellis"
    bad_tr_dir.mkdir()
    tr_t: dict[str, tuple[str, list[int], bytes]] = {}
    _add_dense_k6(tr_t, "unexpected.proj", 128, 128)
    export.write_safetensors_atomic(
        bad_tr_dir / "model-00001-of-00001.safetensors",
        tr_t,
        allowed_write_roots=(tmp_path,),
    )
    with pytest.raises(ValueError, match="unexpected\\.proj"):
        collect_checkpoint_tensors(bad_tr_dir, allowed_read_roots=(bad_tr_dir,))

    # Stage D also rejects an unexpected raw tensor injected into a qwen4_moe manifest + shard.
    q4_dir = tmp_path / "ckpt_q4_injected"
    _write_synthetic_qwen4_checkpoint_cpu(q4_dir)
    raw_st = export.read_all_tensors_raw(
        q4_dir / "model-00001-of-00001.safetensors", allowed_read_roots=(tmp_path,)
    )
    raw_st["unexpected.weight"] = export.tensor_entry(np.zeros((16, 16), dtype=np.uint16), "U16")
    export.write_safetensors_atomic(
        q4_dir / "model-00001-of-00001.safetensors",
        raw_st,
        metadata={"format": "pt", "codec": erallm_format.CODEC_ID},
        allowed_write_roots=(tmp_path,),
    )
    man = json.loads((q4_dir / "manifest.json").read_text(encoding="utf-8"))
    man["tensors"]["unexpected.weight"] = {
        "codec": erallm_format.CODEC_RAW,
        "dtype": "U16",
        "shape": [16, 16],
        "shard": "model-00001-of-00001.safetensors",
    }
    (q4_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        export.verify_exported_checkpoint(q4_dir, allowed_read_roots=(tmp_path,))


def test_verify_accepts_scalar_eos_zero_and_rejects_bool_eos(tmp_path: Path) -> None:
    """Item 6: scalar eos_token_id=0 passes Stage D, while bool/None/empty/out-of-range fail closed."""
    ckpt_zero = tmp_path / "ckpt_eos_zero"
    _write_synthetic_qwen4_checkpoint_cpu(ckpt_zero, text_eos=0, gen_eos=0, manifest_eos=(0,))
    ver = export.verify_exported_checkpoint(
        ckpt_zero, require_ple=True, require_tokenizer=True, allowed_read_roots=(tmp_path,)
    )
    assert ver["verdict"] == "PASS"

    gc_p = ckpt_zero / "generation_config.json"
    for bad_eos in (None, True, False, [], [True], [False], -1, 2**32, "0"):
        gc_p.write_text(json.dumps({"eos_token_id": bad_eos}), encoding="utf-8")
        with pytest.raises(ValueError):
            export.verify_exported_checkpoint(
                ckpt_zero, require_ple=True, require_tokenizer=True, allowed_read_roots=(tmp_path,)
            )


def test_verify_exported_checkpoint_rejects_symlinked_dir_and_ancestors(tmp_path: Path) -> None:
    """Item 8: verify_exported_checkpoint rejects symlinked checkpoint_dir and symlinked ancestors lexically."""
    cand = tmp_path / "cand_root"
    real_ckpt = cand / "real_ckpt"
    _write_synthetic_qwen4_checkpoint_cpu(real_ckpt)

    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(cand)
    sym_ckpt = cand / "sym_ckpt"
    sym_ckpt.symlink_to(real_ckpt)

    for bad_path in (sym_ckpt, sym_parent / "real_ckpt"):
        with pytest.raises(ValueError, match="symlink"):
            export.verify_exported_checkpoint(bad_path, allowed_read_roots=(cand,))
        with pytest.raises(ValueError, match="symlink"):
            export.verify_exported_checkpoint(bad_path)

    ok = export.verify_exported_checkpoint(real_ckpt, allowed_read_roots=(cand,))
    assert ok["verdict"] == "PASS"


def test_reload_topology_roundtrip_distinct_values_and_top_level_isolation(tmp_path: Path) -> None:
    """Item 1 audit (CPU): every topology field comes from text_config, never shadowed by top-level config."""
    tc_distinct: dict[str, Any] = {
        "model_type": "custom_text_arch",
        "num_hidden_layers": 3,
        "hidden_size": 512,
        "layer_types": ["full_attention", "linear_attention", "full_attention"],
        "hc_count": 2,
        "hc_lowrank": 128,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 384,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "norm_topk_prob": False,
        "rms_norm_eps": 2.5e-5,
        "output_gate_type": "silu",
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 96,
        "linear_conv_kernel_dim": 3,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "indexer_n_heads": 6,
        "indexer_kv_heads": 2,
        "indexer_head_dim": 96,
        "indexer_budget": 1024,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 250_000.0,
            "partial_rotary_factor": 0.5,
        },
        "vocab_size": 32000,
        "ple_layer_ids": [3],
        "ple_embed_dim": 1024,
        "ple_conv_kernel_size": 2,
        "ngram_size": 4,
        "heads_per_ngram": 4,
        "ngram_vocab_size_base": 64,
        "make_ngram_vocab_size_divisible_by": 32,
        "split_ngram_parts": 4,
        "seed": 9001,
        "eos_token_id": 248044,
    }
    # Deliberately supply conflicting values at top-level src_cfg for every overlapping key.
    src_cfg: dict[str, Any] = {
        "model_type": "synthetic_moe_v1",
        "eos_token_id": [248046, 248044],
        "vocab_size": 999999,
        "hidden_size": 9999,
        "num_hidden_layers": 99,
        "rms_norm_eps": 1e-2,
        "hc_count": 9,
        "head_dim": 999,
        "rope_parameters": {"rope_type": "wrong", "rope_theta": 1.0, "partial_rotary_factor": 0.1},
        "seed": 1111,
        "text_config": tc_distinct,
    }
    ckpt_dir = tmp_path / "ckpt_topo_distinct"
    ckpt_dir.mkdir()
    shard_t: dict[str, tuple[str, list[int], bytes]] = {}
    _add_dense_k6(shard_t, "layers.0.self_attn.o_proj", 128, 128)
    export.write_safetensors_atomic(
        ckpt_dir / "model-00001-of-00001.safetensors",
        shard_t,
        allowed_write_roots=(tmp_path,),
    )
    topo = build_architecture_topology(tc_distinct, src_cfg=src_cfg)
    eos_ids = export.resolve_eos_token_ids(src_cfg)
    _, man = write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id="synthetic_moe_v1",
        num_layers=int(tc_distinct["num_hidden_layers"]),
        hidden_size=int(tc_distinct["hidden_size"]),
        eos_token_ids=eos_ids,
        topology=topo,
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(tmp_path,),
    )
    assert man.eos_token_ids == (248046, 248044)
    reloaded = export.topology_to_text_config(man)
    for k, expected_v in tc_distinct.items():
        if k == "eos_token_id":
            assert reloaded["ple_eos_token_id"] == expected_v
            assert "eos_token_id" not in reloaded
        else:
            assert reloaded[k] == expected_v, (
                f"field {k!r} mismatch: {reloaded.get(k)!r} != {expected_v!r}"
            )


def test_verify_requires_generation_config_eos_to_match_manifest(tmp_path: Path) -> None:
    """B4-R2 P2: generation_config.json EOS list must equal manifest.eos_token_ids (scalar 0 == [0])."""
    ckpt = tmp_path / "ckpt_eos_match"
    _write_synthetic_qwen4_checkpoint_cpu(ckpt, text_eos=0, gen_eos=0, manifest_eos=(0,))
    gc_p = ckpt / "generation_config.json"
    for same in (0, [0]):
        gc_p.write_text(json.dumps({"eos_token_id": same}), encoding="utf-8")
        ver = export.verify_exported_checkpoint(
            ckpt, require_ple=True, require_tokenizer=True, allowed_read_roots=(tmp_path,)
        )
        assert ver["verdict"] == "PASS"
    for tampered in ([248046, 248044], [0, 1], 1):
        gc_p.write_text(json.dumps({"eos_token_id": tampered}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"manifest\.eos_token_ids"):
            export.verify_exported_checkpoint(
                ckpt, require_ple=True, require_tokenizer=True, allowed_read_roots=(tmp_path,)
            )


def test_license_copy_and_verify_guards(tmp_path: Path) -> None:
    """S6-020: export copies upstream LICENSE; verify requires non-empty non-symlink LICENSE unless exempted."""
    src = tmp_path / "bf16_src"
    tok_src = tmp_path / "tok_src"
    out = tmp_path / "out_dir"
    job = tmp_path / "job_dir"
    src.mkdir()
    tok_src.mkdir()
    (src / "LICENSE").write_text("Apache-2.0 weights license\n", encoding="utf-8")
    (tok_src / "LICENSE").write_text("Other tokenizer license\n", encoding="utf-8")
    _write_minimal_tokenizer(tok_src, gen_eos=[127])
    info = export.ensure_tokenizer_and_aux_files(
        src,
        out,
        job,
        tokenizer_src_dir=tok_src,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(tmp_path,),
        eos_token_ids=(127,),
    )
    assert "LICENSE" in info["copied_files"]
    assert (out / "LICENSE").read_text(encoding="utf-8") == "Apache-2.0 weights license\n"

    ckpt = tmp_path / "ckpt_lic"
    _write_synthetic_qwen4_checkpoint_cpu(ckpt)
    lic = ckpt / "LICENSE"
    lic.unlink()
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        export.verify_exported_checkpoint(ckpt, allowed_read_roots=(tmp_path,))
    ok_exempt = export.verify_exported_checkpoint(
        ckpt, require_license=False, allowed_read_roots=(tmp_path,)
    )
    assert ok_exempt["verdict"] == "PASS"
    lic.write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        export.verify_exported_checkpoint(ckpt, allowed_read_roots=(tmp_path,))
    lic.unlink()
    outside = tmp_path / "outside_lic"
    outside.write_text("Apache-2.0\n", encoding="utf-8")
    lic.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        export.verify_exported_checkpoint(ckpt, allowed_read_roots=(tmp_path,))


def test_verify_rejects_overlapping_and_negative_ple_head_offsets(tmp_path: Path) -> None:
    """Stage D PLE head check rejects overlapping or negative offsets even when max(off+sz)==sum(sz)."""
    ckpt = tmp_path / "ckpt_ple_off"
    _write_synthetic_qwen4_checkpoint_cpu(ckpt)
    k_sz = "language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
    k_of = "language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    shard_p = ckpt / "model-00001-of-00001.safetensors"
    tensors = export.read_all_tensors_raw(shard_p, allowed_read_roots=(tmp_path,))
    h_sz = np.frombuffer(tensors[k_sz][2], dtype=np.dtype("<i8"))
    total = int(np.sum(h_sz))
    last_off = total - int(h_sz[-1])
    bad_offsets = (
        np.array([0] * 15 + [last_off], dtype="<i8"),
        np.array([-5] + [0] * 14 + [last_off], dtype="<i8"),
    )
    for bad_of in bad_offsets:
        assert int(np.max(bad_of + h_sz)) == total
        patched = dict(tensors)
        patched[k_of] = export.tensor_entry(bad_of, "I64")
        export.write_safetensors_atomic(
            shard_p, patched, metadata={"format": "pt"}, allowed_write_roots=(tmp_path,)
        )
        with pytest.raises(ValueError, match="non-contiguous PLE head layout"):
            export.verify_exported_checkpoint(
                ckpt, require_ple=True, allowed_read_roots=(tmp_path,)
            )
