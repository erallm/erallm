"""Shared 2-layer synthetic full-export world and Stage C/STQ helpers for `erallm-quant` torch tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from _synth_helpers import FastSyntheticTileQuantizer

from erallm_quant import calib, capture, dense, export, seq, trellis
from erallm_quant.config import PRESETS_DIR, SiteProfile, parse_config, resolve_template
from erallm_quant.export import tokenizer_cfg


def build_fast_stq_qz(
    rate_n: int, torch_mod: Any, device: Any, viterbi_backend: str = "auto", **_kwargs: Any
) -> Any:
    """Build a single fast deterministic L=15 tile quantizer matching `dense.build_stq_tile_quantizer`."""
    _ = viterbi_backend
    return FastSyntheticTileQuantizer(int(rate_n), torch_mod.device(device))


class FastViterbi128Stub:
    """Fast deterministic 128-dim L=15 circular shift-register encoder for Stage C CPU unit tests."""

    backend = "cpu_stub"

    def encode_states(self, Y_u: np.ndarray, lut_f32: np.ndarray, fresh: np.ndarray) -> np.ndarray:
        _ = (lut_f32, fresh)
        return np.zeros((int(Y_u.shape[0]), int(Y_u.shape[1])), dtype=np.int32)


def _st_entry(arr: np.ndarray, dtype_str: str) -> tuple[str, list[int], bytes]:
    return export.tensor_entry(arr, dtype_str)


def _make_tiny_tokenizer_json() -> dict[str, Any]:
    b2u, _ = tokenizer_cfg._gpt2_bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab[b2u[ord("a")] + b2u[ord("b")]] = 256
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 257,
                "content": "<|im_start|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 258,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 259,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {"type": "BPE", "vocab": vocab, "merges": [[b2u[ord("a")], b2u[ord("b")]]]},
    }


def build_export_2layer_world(root: Path, *, seed: int = 20261208) -> dict[str, Any]:
    """Build a synthetic 2-layer sharded BF16 world satisfying unmodified `verify_exported_checkpoint`."""
    rng = np.random.default_rng(seed)

    def _bf(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return capture.f32_to_bf16_u16((rng.standard_normal(shape) * scale).astype(np.float32))

    d, hc, hc_lr = 256, 4, 64
    h = hc * d
    ne, topk, inter, sh_i, vocab = 32, 2, 128, 128, 128
    nk, nv, dk, dv, gdn_ck = 2, 2, 64, 64, 4
    gdn_vd = nv * dv
    gdn_ch = 2 * nk * dk + gdn_vd
    nq, nkv, hd = 2, 2, 64
    qsa_out = nq * hd
    qsa_qrows, qsa_kvrows = 2 * qsa_out, nkv * hd
    idx_nh, idx_nkv, idx_hd = 1, 1, 64
    idx_out = (idx_nh + idx_nkv) * idx_hd
    ple_dim, ple_ck, eos_id = 2048, 4, 127

    tc: dict[str, Any] = {
        "model_type": capture.TEXT_MODEL_TYPE,
        "vocab_size": vocab,
        "hidden_size": d,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hc_count": hc,
        "hc_lowrank": hc_lr,
        "num_experts": ne,
        "num_experts_per_tok": topk,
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
        "eos_token_id": eos_id,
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
    ple_total_rows = int(ple_c["raw_total_rows"])
    ple_shard_rows = int(ple_c["shard_rows"])

    bf16_dir = root / "bf16_mini"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = {
        "model_type": capture.MODEL_TYPE,
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "eos_token_id": [eos_id],
        "text_config": tc,
    }
    (bf16_dir / "config.json").write_text(json.dumps(src_cfg, indent=2), encoding="utf-8")
    (bf16_dir / "tokenizer.json").write_text(
        json.dumps(_make_tiny_tokenizer_json(), indent=2), encoding="utf-8"
    )
    (bf16_dir / "generation_config.json").write_text(
        json.dumps(
            {"bos_token_id": eos_id, "eos_token_id": [eos_id], "pad_token_id": eos_id}, indent=2
        ),
        encoding="utf-8",
    )
    (bf16_dir / "LICENSE").write_text("Apache-2.0 synthetic test license\n", encoding="utf-8")

    sh1: dict[str, tuple[str, list[int], bytes]] = {
        "model.language_model.embed_tokens.weight": _st_entry(_bf((vocab, d), 0.10), "BF16"),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": _st_entry(
            _bf((h,), 0.05), "BF16"
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": _st_entry(
            _bf((hc_lr, h), 0.05), "BF16"
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": _st_entry(
            _bf((h, hc_lr), 0.05), "BF16"
        ),
        "lm_head.weight": _st_entry(_bf((vocab, d), 0.08), "BF16"),
    }
    sh2: dict[str, tuple[str, list[int], bytes]] = {}
    for l_idx, lt in enumerate(tc["layer_types"]):
        dst = sh1 if l_idx == 0 else sh2
        sp = f"model.language_model.layers.{l_idx}."
        for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
            dst[f"{sp}{hc_n}.hc_norm.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[f"{sp}{hc_n}.block_inject_weight.weight"] = _st_entry(_bf((hc, h), 0.05), "BF16")
            dst[f"{sp}{hc_n}.input_mix_weight_down.weight"] = _st_entry(
                _bf((hc_lr, h), 0.05), "BF16"
            )
            dst[f"{sp}{hc_n}.input_mix_weight_up.weight"] = _st_entry(_bf((h, hc_lr), 0.05), "BF16")
        if lt == "linear_attention":
            dst[f"{sp}linear_attn.in_proj_qkv.weight"] = _st_entry(_bf((gdn_ch, d), 0.07), "BF16")
            dst[f"{sp}linear_attn.in_proj_z.weight"] = _st_entry(_bf((gdn_vd, d), 0.07), "BF16")
            dst[f"{sp}linear_attn.out_proj.weight"] = _st_entry(_bf((d, gdn_vd), 0.07), "BF16")
            dst[f"{sp}linear_attn.in_proj_a.weight"] = _st_entry(_bf((nv, d), 0.05), "BF16")
            dst[f"{sp}linear_attn.in_proj_b.weight"] = _st_entry(_bf((nv, d), 0.05), "BF16")
            dst[f"{sp}linear_attn.conv1d.weight"] = _st_entry(
                _bf((gdn_ch, 1, gdn_ck), 0.05), "BF16"
            )
            dst[f"{sp}linear_attn.A_log"] = _st_entry(
                capture.f32_to_bf16_u16(np.full((nv,), -1.0, dtype=np.float32)), "BF16"
            )
            dst[f"{sp}linear_attn.dt_bias"] = _st_entry(
                capture.f32_to_bf16_u16(np.full((nv,), 0.1, dtype=np.float32)), "BF16"
            )
            dst[f"{sp}linear_attn.norm.weight"] = _st_entry(
                capture.f32_to_bf16_u16(np.ones((dv,), dtype=np.float32)), "BF16"
            )
        else:
            dst[f"{sp}self_attn.q_proj.weight"] = _st_entry(_bf((qsa_qrows, d), 0.07), "BF16")
            dst[f"{sp}self_attn.k_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.07), "BF16")
            dst[f"{sp}self_attn.v_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.07), "BF16")
            dst[f"{sp}self_attn.o_proj.weight"] = _st_entry(_bf((d, qsa_out), 0.07), "BF16")
            dst[f"{sp}self_attn.indexer.index_qk_proj.weight"] = _st_entry(
                _bf((idx_out, d), 0.07), "BF16"
            )
            dst[f"{sp}self_attn.q_norm.weight"] = _st_entry(_bf((hd,), 0.05), "BF16")
            dst[f"{sp}self_attn.k_norm.weight"] = _st_entry(_bf((hd,), 0.05), "BF16")
            dst[f"{sp}self_attn.indexer.q_layernorm.weight"] = _st_entry(
                _bf((idx_hd,), 0.05), "BF16"
            )
            dst[f"{sp}self_attn.indexer.k_layernorm.weight"] = _st_entry(
                _bf((idx_hd,), 0.05), "BF16"
            )
        if (l_idx + 1) in tc["ple_layer_ids"]:
            dst[f"{sp}ple.key_proj.weight"] = _st_entry(_bf((h, ple_dim), 0.05), "BF16")
            dst[f"{sp}ple.value_proj.weight"] = _st_entry(_bf((d, ple_dim), 0.05), "BF16")
            dst[f"{sp}ple.norm_key.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[f"{sp}ple.norm_query.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[f"{sp}ple.norm_conv.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[f"{sp}ple.conv1d.weight"] = _st_entry(_bf((h, 1, ple_ck), 0.05), "BF16")
            dst[f"{sp}ple.ple_embedding.layer_multipliers"] = _st_entry(
                ple_c["layer_multipliers"], "I64"
            )
            dst[f"{sp}ple.ple_embedding.ngram_heads_vocab_sizes"] = _st_entry(
                ple_c["ngram_heads_vocab_sizes"], "I64"
            )
            dst[f"{sp}ple.ple_embedding.ngram_heads_offsets"] = _st_entry(
                ple_c["ngram_heads_offsets"], "I64"
            )
            dst[f"{sp}ple.ple_embedding.ngram_embedding.shard_0.weight"] = _st_entry(
                _bf((ple_shard_rows, 128), 0.08), "BF16"
            )
        dst[f"{sp}mlp.gate.weight"] = _st_entry(_bf((ne, d), 0.06), "BF16")
        dst[f"{sp}mlp.shared_expert_gate.weight"] = _st_entry(_bf((1, d), 0.06), "BF16")
        dst[f"{sp}mlp.shared_expert.gate_proj.weight"] = _st_entry(_bf((sh_i, d), 0.07), "BF16")
        dst[f"{sp}mlp.shared_expert.up_proj.weight"] = _st_entry(_bf((sh_i, d), 0.07), "BF16")
        dst[f"{sp}mlp.shared_expert.down_proj.weight"] = _st_entry(_bf((d, sh_i), 0.07), "BF16")
        dst[f"{sp}mlp.experts.gate_up_proj"] = _st_entry(_bf((ne, 2 * inter, d), 0.07), "BF16")
        dst[f"{sp}mlp.experts.down_proj"] = _st_entry(_bf((ne, d, inter), 0.07), "BF16")

    sh2["mtp.pre_fc_norm_embedding.weight"] = _st_entry(_bf((d,), 0.05), "BF16")
    sh2["mtp.pre_fc_norm_hidden.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
    sh2["mtp.fc_embedding.weight"] = _st_entry(_bf((d, d), 0.05), "BF16")
    sh2["mtp.fc_hidden.weight"] = _st_entry(_bf((d, d), 0.05), "BF16")
    sh2["mtp.hyper_connection_mixer.hc_norm.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
    sh2["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _st_entry(
        _bf((hc_lr, h), 0.05), "BF16"
    )
    sh2["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _st_entry(
        _bf((h, hc_lr), 0.05), "BF16"
    )
    ml = "mtp.layers.0."
    for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
        sh2[f"{ml}{hc_n}.hc_norm.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
        sh2[f"{ml}{hc_n}.block_inject_weight.weight"] = _st_entry(_bf((hc, h), 0.05), "BF16")
        sh2[f"{ml}{hc_n}.input_mix_weight_down.weight"] = _st_entry(_bf((hc_lr, h), 0.05), "BF16")
        sh2[f"{ml}{hc_n}.input_mix_weight_up.weight"] = _st_entry(_bf((h, hc_lr), 0.05), "BF16")
    sh2[f"{ml}self_attn.q_proj.weight"] = _st_entry(_bf((qsa_qrows, d), 0.07), "BF16")
    sh2[f"{ml}self_attn.k_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.07), "BF16")
    sh2[f"{ml}self_attn.v_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.07), "BF16")
    sh2[f"{ml}self_attn.o_proj.weight"] = _st_entry(_bf((d, qsa_out), 0.07), "BF16")
    sh2[f"{ml}self_attn.indexer.index_qk_proj.weight"] = _st_entry(_bf((idx_out, d), 0.07), "BF16")
    sh2[f"{ml}self_attn.q_norm.weight"] = _st_entry(_bf((hd,), 0.05), "BF16")
    sh2[f"{ml}self_attn.k_norm.weight"] = _st_entry(_bf((hd,), 0.05), "BF16")
    sh2[f"{ml}self_attn.indexer.q_layernorm.weight"] = _st_entry(_bf((idx_hd,), 0.05), "BF16")
    sh2[f"{ml}self_attn.indexer.k_layernorm.weight"] = _st_entry(_bf((idx_hd,), 0.05), "BF16")
    sh2[f"{ml}mlp.gate.weight"] = _st_entry(_bf((ne, d), 0.06), "BF16")
    sh2[f"{ml}mlp.shared_expert_gate.weight"] = _st_entry(_bf((1, d), 0.06), "BF16")
    sh2[f"{ml}mlp.shared_expert.gate_proj.weight"] = _st_entry(_bf((sh_i, d), 0.07), "BF16")
    sh2[f"{ml}mlp.shared_expert.up_proj.weight"] = _st_entry(_bf((sh_i, d), 0.07), "BF16")
    sh2[f"{ml}mlp.shared_expert.down_proj.weight"] = _st_entry(_bf((d, sh_i), 0.07), "BF16")
    sh2[f"{ml}mlp.experts.gate_up_proj"] = _st_entry(_bf((ne, 2 * inter, d), 0.07), "BF16")
    sh2[f"{ml}mlp.experts.down_proj"] = _st_entry(_bf((ne, d, inter), 0.07), "BF16")

    export.write_safetensors_atomic(bf16_dir / "model-00001-of-00002.safetensors", sh1)
    export.write_safetensors_atomic(bf16_dir / "model-00002-of-00002.safetensors", sh2)
    wm = {k: "model-00001-of-00002.safetensors" for k in sh1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in sh2})
    tot_b = sum(len(v[2]) for v in sh1.values()) + sum(len(v[2]) for v in sh2.values())
    (bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": tot_b}, "weight_map": wm}, indent=2),
        encoding="utf-8",
    )

    w3_dir = root / "wave3_experts_mini"
    expert_arm = "exp_4p00_mckp"
    (w3_dir / "arms" / expert_arm / "codes").mkdir(parents=True, exist_ok=True)
    (w3_dir / "arms" / expert_arm / "marks").mkdir(parents=True, exist_ok=True)
    tk_gu, tn_gu = d // 16, inter // 16
    tk_dn, tn_dn = inter // 16, d // 16
    n_tiles = tk_gu * tn_gu

    def _valid_tb_words(n_e: int, k_rate: int) -> np.ndarray:
        nw = trellis.NW_BY_K[k_rate]
        fr = rng.integers(0, 1 << k_rate, size=(n_e * n_tiles, 256), dtype=np.int64)
        mask15 = (1 << 15) - 1
        cur = np.zeros(n_e * n_tiles, dtype=np.int64)
        for t in range(256):
            cur = ((cur << k_rate) | fr[:, t]) & mask15
        st = np.empty((n_e * n_tiles, 256), dtype=np.int64)
        for t in range(256):
            cur = ((cur << k_rate) | fr[:, t]) & mask15
            st[:, t] = cur
        return trellis.pack_words(st, nw).reshape(n_e, n_tiles, nw // 2)

    for l_idx in (0, 1):
        g0_ex = np.arange(0, ne, 2, dtype=np.int32)
        g1_ex = np.arange(1, ne, 2, dtype=np.int32)
        used_u = int(g0_ex.size * (2 * 4 + 4) + g1_ex.size * (2 * 3 + 4))
        pack: dict[str, Any] = {"n_groups": np.int32(2)}
        ck_gu = np.zeros((ne, 2), dtype=np.int64)
        ck_dn = np.zeros((ne, 2), dtype=np.int64)
        for gi, (exs, k_gu, k_d) in enumerate(((g0_ex, 4, 4), (g1_ex, 3, 4))):
            eg = int(exs.size)
            pack[f"g{gi}__k_gu"], pack[f"g{gi}__k_d"], pack[f"g{gi}__experts"] = (
                np.int32(k_gu),
                np.int32(k_d),
                exs,
            )
            gw, uw, dw = (
                _valid_tb_words(eg, k_gu),
                _valid_tb_words(eg, k_gu),
                _valid_tb_words(eg, k_d),
            )
            gsu = rng.uniform(0.05, 0.15, size=(eg, d)).astype(np.float16)
            gsv = rng.uniform(0.05, 0.15, size=(eg, inter)).astype(np.float16)
            usu = rng.uniform(0.05, 0.15, size=(eg, d)).astype(np.float16)
            usv = rng.uniform(0.05, 0.15, size=(eg, inter)).astype(np.float16)
            dsu = rng.uniform(0.05, 0.15, size=(eg, inter)).astype(np.float16)
            dsv = rng.uniform(0.05, 0.15, size=(eg, d)).astype(np.float16)
            pack[f"g{gi}__g_words"], pack[f"g{gi}__g_suh"], pack[f"g{gi}__g_svh"] = gw, gsu, gsv
            pack[f"g{gi}__u_words"], pack[f"g{gi}__u_suh"], pack[f"g{gi}__u_svh"] = uw, usu, usv
            pack[f"g{gi}__d_words"], pack[f"g{gi}__d_suh"], pack[f"g{gi}__d_svh"] = dw, dsu, dsv

            tr_g = seq.words_u32_to_trellis_u16(gw, tk_gu, tn_gu, trellis.NW_BY_K[k_gu])
            tr_u = seq.words_u32_to_trellis_u16(uw, tk_gu, tn_gu, trellis.NW_BY_K[k_gu])
            tr_d = seq.words_u32_to_trellis_u16(dw, tk_dn, tn_dn, trellis.NW_BY_K[k_d])
            for le, orig_e in enumerate(exs.tolist()):
                wg = seq.decode_stq_u16_matrix_bf16_u16_cpu(tr_g[le], gsu[le], gsv[le])
                wu = seq.decode_stq_u16_matrix_bf16_u16_cpu(tr_u[le], usu[le], usv[le])
                wd = seq.decode_stq_u16_matrix_bf16_u16_cpu(tr_d[le], dsu[le], dsv[le])
                ck_gu[orig_e] = dense.expert_checksum_one_u16_np(np.concatenate([wg, wu], axis=0))
                ck_dn[orig_e] = dense.expert_checksum_one_u16_np(wd)

        cp = w3_dir / "arms" / expert_arm / "codes" / f"codes_L{l_idx:02d}.npz"
        np.savez(cp, **pack)
        mark = {
            "arm": expert_arm,
            "layer": l_idx,
            "used_units": used_u,
            "n_groups": 2,
            "decode_roundtrip_0ulp": True,
            "codes_file": cp.name,
            "codes_sha256": export.file_sha256(cp),
            "checksums": {"gu": ck_gu.tolist(), "dn": ck_dn.tolist()},
        }
        (w3_dir / "arms" / expert_arm / "marks" / f"done_L{l_idx:02d}.json").write_text(
            json.dumps(mark, indent=2), encoding="utf-8"
        )

    fisher_p = root / "dense_fisher_mini.npz"
    np.savez(
        fisher_p,
        **cast(
            Any,
            {
                "L00.linear_attn.in_proj_qkv": rng.uniform(0.1, 2.0, size=(gdn_ch,)),
                "L00.linear_attn.in_proj_z": rng.uniform(0.1, 2.0, size=(gdn_vd,)),
                "L00.linear_attn.out_proj": rng.uniform(0.1, 2.0, size=(d,)),
                "L00.mlp.shared_expert.gate_proj": rng.uniform(0.1, 2.0, size=(sh_i,)),
                "L00.mlp.shared_expert.up_proj": rng.uniform(0.1, 2.0, size=(sh_i,)),
                "L00.mlp.shared_expert.down_proj": rng.uniform(0.1, 2.0, size=(d,)),
                "L01.self_attn.q_proj": rng.uniform(0.1, 2.0, size=(qsa_qrows,)),
                "L01.self_attn.k_proj": rng.uniform(0.1, 2.0, size=(qsa_kvrows,)),
                "L01.self_attn.v_proj": rng.uniform(0.1, 2.0, size=(qsa_kvrows,)),
                "L01.self_attn.o_proj": rng.uniform(0.1, 2.0, size=(d,)),
                "L01.self_attn.indexer.index_qk_proj": rng.uniform(0.1, 2.0, size=(idx_out,)),
                "L01.mlp.shared_expert.gate_proj": rng.uniform(0.1, 2.0, size=(sh_i,)),
                "L01.mlp.shared_expert.up_proj": rng.uniform(0.1, 2.0, size=(sh_i,)),
                "L01.mlp.shared_expert.down_proj": rng.uniform(0.1, 2.0, size=(d,)),
                "lm_head": rng.uniform(0.1, 2.0, size=(vocab,)),
            },
        ),
    )

    ple_dir = root / "ple_reuse_mini"
    ple_dir.mkdir(parents=True, exist_ok=True)
    ple_arm, ple_cb = "u_3p10_f3", 384
    ple_cbytes = ple_cb // 8
    _, _, mult, mask = seq.build_trellis_w15_lut_f32(ple_cb / 128.0)
    pairs16 = np.tile(np.array([mult, mask], dtype="<u4"), (16, 1))
    hdr_prefix = export.pack_ple_bin_header(
        code_bits=ple_cb,
        total_rows=ple_total_rows,
        uniform_f=3,
        trellis_pairs_16=pairs16,
        mu_fp8_u8=np.zeros((16, 128), dtype=np.uint8),
        mu_scale_f32=np.full((16,), 0.01, dtype=np.float32),
        scale_lo_f32=np.full((16,), -4.0, dtype=np.float32),
        scale_step_f32=np.full((16,), 0.03, dtype=np.float32),
    )
    ple_bin = ple_dir / "ple_table.bin"
    ple_bin.write_bytes(
        hdr_prefix
        + rng.integers(0, 256, size=(ple_total_rows, ple_cbytes), dtype=np.uint8).tobytes()
        + rng.integers(0, 256, size=(ple_total_rows,), dtype=np.uint8).tobytes()
    )
    ple_json = ple_dir / "ple_table.json"
    ple_json.write_text(
        json.dumps(
            {
                "format": "q4ples1_v1",
                "arm": "ours_unif_3p10",
                "code_bits": ple_cb,
                "code_bytes": ple_cbytes,
                "total_rows": ple_total_rows,
                "head_vocab_sizes": ple_c["ngram_heads_vocab_sizes"].tolist(),
                "head_offsets": ple_c["ngram_heads_offsets"].tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    infra_dir = root / "infra_mini"
    infra_dir.mkdir(parents=True, exist_ok=True)
    np.savez(infra_dir / "calib4x_ml_ids.npz", placeholder=np.zeros((1, 1), dtype=np.int64))
    pub_npz = root / "public_kld_mini.npz"
    np.savez(pub_npz, blocks=np.arange(16, dtype=np.int64).reshape(1, 16))

    cal_ids = rng.integers(0, vocab - 1, size=(2, 16), dtype=np.int64)
    cal_dig = hashlib.sha256(np.ascontiguousarray(cal_ids, dtype=np.int64).tobytes()).hexdigest()[
        :16
    ]
    cal_audit = {
        "selector": calib.CALIB_SELECTOR_V3,
        "total_seqs": 168,
        "calib_digest": cal_dig,
        "domain_seqs": {
            k: 24 for k in ("wiki", "code", "chat", "math", "longctx", "prose", "multilingual")
        },
        "multilingual_lang_seqs": {lg: 4 for lg in ("zh", "ja", "ko", "es", "fr", "de")},
        "skipped_public_kld_windows": {"total": 0},
        "zero_leakage_verified": True,
        "public_kld_checked": True,
        "public_kld_zero_overlap_verified": True,
    }

    return {
        "tc": tc,
        "src_cfg": src_cfg,
        "bf16_dir": bf16_dir,
        "wave3_dir": w3_dir,
        "expert_arm": expert_arm,
        "ple_arm": ple_arm,
        "fisher_npz": fisher_p,
        "ple_bin": ple_bin,
        "ple_json": ple_json,
        "infra_dir": infra_dir,
        "pub_npz": pub_npz,
        "cal_ids": cal_ids,
        "cal_audit": cal_audit,
    }


def make_export_recipe(
    world: dict[str, Any],
    root: Path,
    *,
    stage_a_dir: Path,
    sequential_quant_path: bool = True,
    affine_gptq: bool = True,
    polish_scales: bool = True,
    no_assemble: bool = True,
    use_fisher: bool = True,
    use_ple_bin: bool = True,
    calib_seqs: int = 168,
    device: str = "cpu",
) -> Any:
    cand_root = root.parent / f"{root.name}_cand"
    site_root = root.parent / f"{root.name}_site"
    cand_root.mkdir(parents=True, exist_ok=True)
    site_root.mkdir(parents=True, exist_ok=True)
    lock_path = site_root / "export_cpu.lock"
    cache_root = site_root / "cache"
    site = SiteProfile(
        name="export-torch-local",
        vars=(
            ("cache_root", str(cache_root)),
            ("calib_root", str(root)),
            ("candidate_root", str(cand_root)),
            ("lock_path", str(lock_path)),
            ("research_root", str(root)),
            ("venv", str(site_root / "venv")),
            ("workspace", str(site_root / "ws")),
        ),
        allowed_read_roots=(str(root), str(cand_root), str(site_root)),
        allowed_write_roots=(str(cand_root),),
        allowed_cache_roots=(
            str(cache_root),
            str(site_root / "ws" / "fast_viterbi_cache"),
            str(site_root / "torch_ext"),
        ),
        allowed_lock_paths=(str(lock_path),),
        forbidden_write_roots=(str(world["bf16_dir"]), str(world["wave3_dir"])),
    )
    raw = resolve_template(
        json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8")), site.vars_dict()
    )
    raw["name"] = "synth_export_cpu"
    raw["device"] = device
    raw["bf16_dir"] = str(world["bf16_dir"])
    raw["infra_dir"] = str(world["infra_dir"])
    raw["out_dir"] = None
    raw["calib"]["public_kld_npz"] = str(world["pub_npz"])
    raw["calib"]["dense_calib_seqs"] = int(calib_seqs)
    raw["dense"]["stage_a_dir"] = str(stage_a_dir)
    raw["dense"]["expert_arm"] = world["expert_arm"]
    raw["dense"]["ple_arm"] = world["ple_arm"]
    raw["dense"]["embed_bits"] = 8
    raw["dense"]["mtp_expert_bpw"] = 4.0
    raw["dense"]["expert_max_k"] = 6
    raw["dense"]["sequential_quant_path"] = sequential_quant_path
    raw["dense"]["affine_gptq"] = affine_gptq
    raw["dense"]["polish_scales"] = polish_scales
    raw["dense"]["no_assemble"] = no_assemble
    raw["dense"]["dense_fisher_npz"] = str(world["fisher_npz"]) if use_fisher else None
    raw["dense"]["ple_bin_path"] = str(world["ple_bin"]) if use_ple_bin else None
    raw["dense"]["cs_mode"] = "block128"
    raw["dense"]["cs_eps"] = 0.015
    raw["dense"]["cs_max_block_rms"] = 2.0
    raw["launch"]["env"]["TORCH_EXTENSIONS_DIR"] = str(site_root / "torch_ext")
    raw["launch"]["env"]["FAST_VITERBI_CACHE"] = str(site_root / "ws" / "fast_viterbi_cache")
    raw["budget"] = {
        "max_active_non_ple_gib": 2.0,
        "max_total_gib": 4.0,
        "max_groups_per_layer": 8,
        "min_calib_seqs": 168,
    }
    return parse_config(raw, site=site)
