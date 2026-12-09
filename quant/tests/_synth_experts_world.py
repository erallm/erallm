"""Shared 2-layer synthetic experts world and recipe helpers for `erallm-quant` torch tests."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from _synth_helpers import FastSyntheticTileQuantizer

from erallm_quant import capture, export, seq, trellis
from erallm_quant.config import PRESETS_DIR, SiteProfile, parse_config, resolve_template


def compare_npz_members_bitwise(path_a: Path, path_b: Path) -> list[str]:
    """Return list of member differences (empty == 100% bitwise equal arrays/dtypes/shapes)."""
    diffs: list[str] = []
    with np.load(path_a, allow_pickle=False) as za, np.load(path_b, allow_pickle=False) as zb:
        if sorted(za.files) != sorted(zb.files):
            return [f"keys differ: {sorted(za.files)} vs {sorted(zb.files)}"]
        for k in sorted(za.files):
            a = np.asarray(za[k])
            b = np.asarray(zb[k])
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                diffs.append(f"{k}: ({a.dtype},{a.shape}) vs ({b.dtype},{b.shape})")
    return diffs


def build_fast_w15_quants(
    device: Any,
    rates: tuple[int, ...] = trellis.RATES_ALL,
    **_kw: Any,
) -> dict[int, Any]:
    """Build fast deterministic L=15 tail-biting tile quantizers matching `build_quants_w15_wave1`."""
    return {
        trellis.NW_BY_K[int(k)]: FastSyntheticTileQuantizer(trellis.NW_BY_K[int(k)], device)
        for k in rates
    }


def _write_safetensors_raw(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for name in sorted(tensors):
        dt, shape, raw = tensors[name]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for ch in chunks:
            fh.write(ch)


def _st_entry(arr: np.ndarray, dtype_str: str) -> tuple[str, list[int], bytes]:
    return export.tensor_entry(arr, dtype_str)


def _pack_affine_entries(
    dst: dict[str, tuple[str, list[int], bytes]],
    base: str,
    bf16_u16: np.ndarray,
    *,
    bits: int = 8,
    gs: int = 64,
) -> None:
    f = capture.bf16_u16_to_f32(bf16_u16)
    n_rows, k_cols = int(f.shape[0]), int(f.shape[1])
    ng = k_cols // int(gs)
    fg = f.reshape(n_rows, ng, int(gs))
    lo = fg.min(axis=2, keepdims=True)
    hi = fg.max(axis=2, keepdims=True)
    qmax = float((1 << int(bits)) - 1)
    scale = np.maximum((hi - lo) / qmax, np.float32(1e-6)).astype(np.float32)
    q = np.clip(np.round((fg - lo) / scale), 0.0, qmax).astype(np.uint32).reshape(n_rows, k_cols)
    per = 32 // int(bits)
    q_pack = q.reshape(n_rows, k_cols // per, per)
    shifts = (np.arange(per, dtype=np.uint32) * np.uint32(bits))[None, None, :]
    w_u32 = np.bitwise_or.reduce(q_pack << shifts, axis=2, dtype=np.uint32)
    dst[f"{base}.weight"] = _st_entry(w_u32, "U32")
    dst[f"{base}.scales"] = _st_entry(capture.f32_to_bf16_u16(scale[:, :, 0]), "BF16")
    dst[f"{base}.biases"] = _st_entry(capture.f32_to_bf16_u16(lo[:, :, 0]), "BF16")


def _add_stq_entries(
    dst: dict[str, tuple[str, list[int], bytes]],
    rng: np.random.Generator,
    base: str,
    k_in: int,
    n_out: int,
    rate_n: int = 64,
) -> None:
    tr = rng.integers(0, 65536, size=(k_in // 16, n_out // 16, rate_n), dtype=np.uint16)
    su = rng.uniform(0.05, 0.2, size=(k_in,)).astype(np.float16)
    sv = rng.uniform(0.05, 0.2, size=(n_out,)).astype(np.float16)
    dst[f"{base}.trellis"] = _st_entry(tr, "U16")
    dst[f"{base}.suh"] = _st_entry(su, "F16")
    dst[f"{base}.svh"] = _st_entry(sv, "F16")


def _write_synthetic_ple_table(
    base_dir: Path,
    head_sizes: list[int],
    head_offsets: list[int],
    *,
    rng: np.random.Generator,
    code_bits: int = 512,
) -> None:
    _ = head_offsets
    n_heads = len(head_sizes)
    head_dim = seq.PLE_HEAD_DIM
    code_bytes = code_bits // 8
    total_rows = int(sum(head_sizes))
    _, mult, mask = seq.trellis_w15_pair_for_bpp(code_bits / float(head_dim))
    trellis_pairs = np.tile(np.array([[mult, mask]], dtype="<u4"), (n_heads, 1))
    mu_fp8_u8 = rng.integers(0, 120, size=(n_heads, head_dim), dtype=np.uint8)
    mu_scale_f32 = rng.uniform(0.005, 0.02, size=(n_heads,)).astype("<f4")
    lo_st = np.stack(
        [np.full((n_heads,), -3.5, dtype="<f4"), np.full((n_heads,), 0.02, dtype="<f4")],
        axis=1,
    )
    meta = trellis_pairs.tobytes() + mu_fp8_u8.tobytes() + mu_scale_f32.tobytes() + lo_st.tobytes()
    crc = zlib.crc32(meta) & 0xFFFFFFFF
    codes_off = seq.PLE_BIN_HEADER_BYTES + len(meta)
    scales_off = codes_off + total_rows * code_bytes
    hdr = struct.pack(
        seq.PLE_BIN_HEADER_FMT,
        seq.PLE_BIN_MAGIC,
        seq.PLE_BIN_VERSION,
        n_heads,
        head_dim,
        trellis.TRELLIS_W15_WINDOW,
        code_bits,
        code_bytes,
        8,
        0,
        total_rows,
        codes_off,
        scales_off,
        int(trellis.TRELLIS_W15_DIGEST, 16),
        0,
        crc,
        0,
    )
    codes_u8 = rng.integers(0, 256, size=(total_rows, code_bytes), dtype=np.uint8)
    scales_u8 = rng.integers(10, 240, size=(total_rows,), dtype=np.uint8)
    with open(base_dir / "ple_table.bin", "wb") as fh:
        fh.write(hdr)
        fh.write(meta)
        fh.write(codes_u8.tobytes())
        fh.write(scales_u8.tobytes())


def build_experts_2layer_world(root: Path, *, seed: int = 20261207) -> dict[str, Any]:
    """Create a tiny 2-layer sharded BF16 world (L00=GDN, L01=QSA+PLE) for experts driver tests."""
    rng = np.random.default_rng(seed)
    d, hc, hc_lr = 128, 4, 64
    h = hc * d
    ne, topk, inter, sh_i, vocab = 8, 2, 128, 128, 128
    gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_ck = 2, 2, 64, 64, 4
    gdn_vd = gdn_nv * gdn_dv
    gdn_ch = 2 * gdn_nk * gdn_dk + gdn_vd
    qsa_nq, qsa_nkv, qsa_hd = 2, 2, 64
    qsa_out = qsa_nq * qsa_hd
    qsa_qrows, qsa_kvrows = 2 * qsa_out, qsa_nkv * qsa_hd
    ple_embed_dim, ple_conv_k = 2048, 4

    tc: dict[str, Any] = {
        "model_type": capture.TEXT_MODEL_TYPE,
        "num_hidden_layers": 2,
        "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hidden_size": d,
        "hc_count": hc,
        "hc_lowrank": hc_lr,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": sh_i,
        "num_experts": ne,
        "num_experts_per_tok": topk,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "output_gate_type": "sigmoid",
        "linear_num_key_heads": gdn_nk,
        "linear_num_value_heads": gdn_nv,
        "linear_key_head_dim": gdn_dk,
        "linear_value_head_dim": gdn_dv,
        "linear_conv_kernel_dim": gdn_ck,
        "num_attention_heads": qsa_nq,
        "num_key_value_heads": qsa_nkv,
        "head_dim": qsa_hd,
        "indexer_budget": 2048,
        "partial_rotary_factor": 0.25,
        "max_position_embeddings": 256,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.25,
        },
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": ple_conv_k,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 16,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 1,
        "seed": capture.PLE_SEED,
        "vocab_size": vocab,
        "bos_token_id": 1,
        "eos_token_id": 1,
        "tie_word_embeddings": False,
    }
    ple_c = capture.derive_ple_constants(
        vocab_size=vocab,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=16,
        make_divisible_by=16,
        split_ngram_parts=1,
        seed=capture.PLE_SEED,
    )
    ple_shard_rows = int(ple_c["shard_rows"])
    ple_row_dim = ple_embed_dim // len(ple_c["ngram_heads_offsets"])

    def _bf(shape: tuple[int, ...], std: float = 0.05) -> np.ndarray:
        return capture.f32_to_bf16_u16(rng.normal(0.0, std, size=shape).astype(np.float32))

    def _bf_pos(shape: tuple[int, ...], lo: float = 0.8, hi: float = 1.2) -> np.ndarray:
        return capture.f32_to_bf16_u16(rng.uniform(lo, hi, size=shape).astype(np.float32))

    bf16_dir = root / "bf16_mini"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    (bf16_dir / "config.json").write_text(
        json.dumps({"model_type": capture.MODEL_TYPE, "text_config": tc}, indent=2),
        encoding="utf-8",
    )
    shard0_t: dict[str, tuple[str, list[int], bytes]] = {}
    shard1_t: dict[str, tuple[str, list[int], bytes]] = {}
    emb_u16 = _bf((vocab, d), 0.12)
    shard0_t["model.language_model.embed_tokens.weight"] = _st_entry(emb_u16, "BF16")
    ple_pre = "model.language_model.layers.1.ple.ple_embedding"
    shard1_t[f"{ple_pre}.layer_multipliers"] = _st_entry(ple_c["layer_multipliers"], "I64")
    shard1_t[f"{ple_pre}.ngram_heads_vocab_sizes"] = _st_entry(
        ple_c["ngram_heads_vocab_sizes"], "I64"
    )
    shard1_t[f"{ple_pre}.ngram_heads_offsets"] = _st_entry(ple_c["ngram_heads_offsets"], "I64")
    shard1_t[f"{ple_pre}.ngram_embedding.shard_0.weight"] = _st_entry(
        _bf((ple_shard_rows, ple_row_dim), 0.04), "BF16"
    )

    for l_idx in (0, 1):
        pre = f"model.language_model.layers.{l_idx}."
        dst = shard0_t if l_idx == 0 else shard1_t
        for hc_nm in ("attn_hyper_connection", "mlp_hyper_connection"):
            dst[pre + f"{hc_nm}.hc_norm.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[pre + f"{hc_nm}.input_mix_weight_down.weight"] = _st_entry(
                _bf((hc_lr, h), 0.04), "BF16"
            )
            dst[pre + f"{hc_nm}.input_mix_weight_up.weight"] = _st_entry(
                _bf((h, hc_lr), 0.04), "BF16"
            )
            dst[pre + f"{hc_nm}.block_inject_weight.weight"] = _st_entry(_bf((hc, h), 0.05), "BF16")
        dst[pre + "mlp.gate.weight"] = _st_entry(_bf((ne, d), 0.15), "BF16")
        dst[pre + "mlp.shared_expert.gate_proj.weight"] = _st_entry(_bf((sh_i, d), 0.05), "BF16")
        dst[pre + "mlp.shared_expert.up_proj.weight"] = _st_entry(_bf((sh_i, d), 0.05), "BF16")
        dst[pre + "mlp.shared_expert.down_proj.weight"] = _st_entry(_bf((d, sh_i), 0.05), "BF16")
        dst[pre + "mlp.shared_expert_gate.weight"] = _st_entry(_bf((1, d), 0.05), "BF16")
        dst[pre + "mlp.experts.gate_up_proj"] = _st_entry(_bf((ne, 2 * inter, d), 0.06), "BF16")
        dst[pre + "mlp.experts.down_proj"] = _st_entry(_bf((ne, d, inter), 0.06), "BF16")
        if l_idx == 0:
            dst[pre + "linear_attn.in_proj_qkv.weight"] = _st_entry(_bf((gdn_ch, d), 0.05), "BF16")
            dst[pre + "linear_attn.in_proj_z.weight"] = _st_entry(_bf((gdn_vd, d), 0.05), "BF16")
            dst[pre + "linear_attn.in_proj_a.weight"] = _st_entry(_bf((gdn_nv, d), 0.05), "BF16")
            dst[pre + "linear_attn.in_proj_b.weight"] = _st_entry(_bf((gdn_nv, d), 0.05), "BF16")
            dst[pre + "linear_attn.out_proj.weight"] = _st_entry(_bf((d, gdn_vd), 0.05), "BF16")
            dst[pre + "linear_attn.conv1d.weight"] = _st_entry(
                _bf((gdn_ch, 1, gdn_ck), 0.05), "BF16"
            )
            dst[pre + "linear_attn.A_log"] = _st_entry(_bf((gdn_nv,), 0.2), "BF16")
            dst[pre + "linear_attn.dt_bias"] = _st_entry(_bf((gdn_nv,), 0.1), "BF16")
            dst[pre + "linear_attn.norm.weight"] = _st_entry(_bf_pos((gdn_dv,)), "BF16")
        else:
            dst[pre + "self_attn.q_proj.weight"] = _st_entry(_bf((qsa_qrows, d), 0.05), "BF16")
            dst[pre + "self_attn.k_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.05), "BF16")
            dst[pre + "self_attn.v_proj.weight"] = _st_entry(_bf((qsa_kvrows, d), 0.05), "BF16")
            dst[pre + "self_attn.o_proj.weight"] = _st_entry(_bf((d, qsa_out), 0.05), "BF16")
            dst[pre + "self_attn.q_norm.weight"] = _st_entry(_bf((qsa_hd,), 0.05), "BF16")
            dst[pre + "self_attn.k_norm.weight"] = _st_entry(_bf((qsa_hd,), 0.05), "BF16")
            dst[pre + "ple.key_proj.weight"] = _st_entry(_bf((h, ple_embed_dim), 0.03), "BF16")
            dst[pre + "ple.value_proj.weight"] = _st_entry(_bf((d, ple_embed_dim), 0.03), "BF16")
            dst[pre + "ple.norm_key.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[pre + "ple.norm_query.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[pre + "ple.norm_conv.weight"] = _st_entry(_bf((h,), 0.05), "BF16")
            dst[pre + "ple.conv1d.weight"] = _st_entry(_bf((h, 1, ple_conv_k), 0.05), "BF16")

    _write_safetensors_raw(bf16_dir / "model-00001-of-00002.safetensors", shard0_t)
    _write_safetensors_raw(bf16_dir / "model-00002-of-00002.safetensors", shard1_t)
    wm_bf16 = {k: "model-00001-of-00002.safetensors" for k in shard0_t}
    wm_bf16.update({k: "model-00002-of-00002.safetensors" for k in shard1_t})
    (bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm_bf16}, indent=2), encoding="utf-8"
    )

    seqs_ordered = rng.integers(2, vocab, size=(6, 32), dtype=np.int64)
    offs = {"wiki": (0, 96), "multilingual": (96, 192)}
    cal_audit = {
        "total_seqs": 6,
        "window_len": 32,
        "domain_ordered_calib_digest": hashlib.sha256(seqs_ordered.tobytes()).hexdigest(),
        "domains": {"wiki": 3, "multilingual": 3},
    }

    fisher_dir = root / "fisher_mini"
    (fisher_dir / "experts").mkdir(parents=True, exist_ok=True)
    for l_idx in (0, 1):
        n_ftok = 64
        r_inds = np.stack(
            [rng.choice(ne, size=topk, replace=False) for _ in range(n_ftok)], axis=0
        ).astype(np.int64)
        raw_s = rng.uniform(0.2, 1.0, size=(n_ftok, topk)).astype(np.float32)
        np.savez(
            fisher_dir / "experts" / f"fisher_experts_L{l_idx:02d}.npz",
            mm_bf16_u16=_bf((n_ftok, d), 0.12),
            g_bf16_u16=_bf((n_ftok, d), 0.08),
            r_inds=r_inds,
            r_scores=raw_s / raw_s.sum(axis=1, keepdims=True),
        )
    fisher_summary_p = fisher_dir / "fisher_summary.json"
    fisher_summary_p.write_text(
        json.dumps({"layer_g_rms": {"L00": 0.42, "L01": 0.91}}, indent=2), encoding="utf-8"
    )

    base_ckpt = root / "base_ckpt_mini"
    base_ckpt.mkdir(parents=True, exist_ok=True)
    _write_synthetic_ple_table(
        base_ckpt,
        [int(x) for x in ple_c["ngram_heads_vocab_sizes"]],
        [int(x) for x in ple_c["ngram_heads_offsets"]],
        rng=rng,
        code_bits=512,
    )
    exp_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    _pack_affine_entries(exp_tensors, "language_model.model.embed_tokens", emb_u16, bits=8, gs=64)
    for l_idx in (0, 1):
        lp = f"language_model.model.layers.{l_idx}."
        for hc_nm in ("attn_hyper_connection", "mlp_hyper_connection"):
            exp_tensors[f"{lp}{hc_nm}.hc_norm.weight"] = _st_entry(_bf_pos((h,)), "BF16")
            exp_tensors[f"{lp}{hc_nm}.block_inject_weight.weight"] = _st_entry(
                _bf((hc, h), 0.05), "BF16"
            )
            _pack_affine_entries(
                exp_tensors,
                f"{lp}{hc_nm}.input_mix_weight_down",
                _bf((hc_lr, h), 0.04),
                bits=8,
                gs=64,
            )
            _pack_affine_entries(
                exp_tensors,
                f"{lp}{hc_nm}.input_mix_weight_up",
                _bf((h, hc_lr), 0.04),
                bits=8,
                gs=64,
            )
        exp_tensors[f"{lp}mlp.gate.weight"] = _st_entry(_bf((ne, d), 0.45), "BF16")
        _pack_affine_entries(
            exp_tensors, f"{lp}mlp.shared_expert.gate_proj", _bf((sh_i, d), 0.05), bits=8, gs=64
        )
        _pack_affine_entries(
            exp_tensors, f"{lp}mlp.shared_expert.up_proj", _bf((sh_i, d), 0.05), bits=8, gs=64
        )
        _pack_affine_entries(
            exp_tensors, f"{lp}mlp.shared_expert.down_proj", _bf((d, sh_i), 0.05), bits=8, gs=64
        )
        exp_tensors[f"{lp}mlp.shared_expert_gate.weight"] = _st_entry(_bf((1, d), 0.05), "BF16")
        sw = f"{lp}mlp.switch_mlp."
        for proj_nm, k_in, n_out in (
            ("gate_proj", d, inter),
            ("up_proj", d, inter),
            ("down_proj", inter, d),
        ):
            exp_tensors[f"{sw}{proj_nm}.g0.trellis"] = _st_entry(
                rng.integers(0, 65536, size=(ne, k_in // 16, n_out // 16, 48), dtype=np.uint16),
                "U16",
            )
            exp_tensors[f"{sw}{proj_nm}.g0.suh"] = _st_entry(
                rng.uniform(0.05, 0.2, size=(ne, k_in)).astype(np.float16), "F16"
            )
            exp_tensors[f"{sw}{proj_nm}.g0.svh"] = _st_entry(
                rng.uniform(0.05, 0.2, size=(ne, n_out)).astype(np.float16), "F16"
            )
        if l_idx == 0:
            _add_stq_entries(exp_tensors, rng, f"{lp}linear_attn.in_proj_qkv", d, gdn_ch, rate_n=64)
            _add_stq_entries(exp_tensors, rng, f"{lp}linear_attn.in_proj_z", d, gdn_vd, rate_n=64)
            _add_stq_entries(exp_tensors, rng, f"{lp}linear_attn.out_proj", gdn_vd, d, rate_n=64)
            _pack_affine_entries(
                exp_tensors, f"{lp}linear_attn.in_proj_a", _bf((gdn_nv, d), 0.05), bits=8, gs=64
            )
            _pack_affine_entries(
                exp_tensors, f"{lp}linear_attn.in_proj_b", _bf((gdn_nv, d), 0.05), bits=8, gs=64
            )
            exp_tensors[f"{lp}linear_attn.conv1d.weight"] = _st_entry(
                _bf((gdn_ch, gdn_ck, 1), 0.05), "BF16"
            )
            exp_tensors[f"{lp}linear_attn.A_log"] = _st_entry(_bf((gdn_nv,), 0.2), "BF16")
            exp_tensors[f"{lp}linear_attn.dt_bias"] = _st_entry(_bf((gdn_nv,), 0.1), "BF16")
            exp_tensors[f"{lp}linear_attn.norm.weight"] = _st_entry(_bf_pos((gdn_dv,)), "BF16")
        else:
            _add_stq_entries(exp_tensors, rng, f"{lp}self_attn.q_proj", d, qsa_qrows, rate_n=64)
            _add_stq_entries(exp_tensors, rng, f"{lp}self_attn.k_proj", d, qsa_kvrows, rate_n=64)
            _add_stq_entries(exp_tensors, rng, f"{lp}self_attn.v_proj", d, qsa_kvrows, rate_n=64)
            _add_stq_entries(exp_tensors, rng, f"{lp}self_attn.o_proj", qsa_out, d, rate_n=64)
            exp_tensors[f"{lp}self_attn.q_norm.weight"] = _st_entry(_bf_pos((qsa_hd,)), "BF16")
            exp_tensors[f"{lp}self_attn.k_norm.weight"] = _st_entry(_bf_pos((qsa_hd,)), "BF16")
            _pack_affine_entries(
                exp_tensors, f"{lp}ple.key_proj", _bf((h, ple_embed_dim), 0.03), bits=8, gs=64
            )
            _pack_affine_entries(
                exp_tensors, f"{lp}ple.value_proj", _bf((d, ple_embed_dim), 0.03), bits=8, gs=64
            )
            for nrel in ("ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight"):
                exp_tensors[f"{lp}{nrel}"] = _st_entry(_bf_pos((h,)), "BF16")
            exp_tensors[f"{lp}ple.conv1d.weight"] = _st_entry(_bf((h, ple_conv_k, 1), 0.05), "BF16")
    _write_safetensors_raw(base_ckpt / "model-00001-of-00001.safetensors", exp_tensors)
    export.write_and_validate_checkpoint_manifest(
        base_ckpt,
        architecture_id=capture.MODEL_TYPE,
        num_layers=int(tc["num_hidden_layers"]),
        hidden_size=int(tc["hidden_size"]),
        eos_token_ids=(int(tc["eos_token_id"]),),
        topology=export.build_architecture_topology(tc),
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(base_ckpt,),
        allowed_write_roots=(root,),
    )

    ov_dir = root / "stage_b_override_mini"
    ov_dir.mkdir(parents=True, exist_ok=True)
    root_t: dict[str, tuple[str, list[int], bytes]] = {}
    _pack_affine_entries(
        root_t, "language_model.model.embed_tokens", _bf((vocab, d), 0.11), bits=8, gs=64
    )
    _write_safetensors_raw(ov_dir / "root.safetensors", root_t)
    for l_idx in (0, 1):
        lp = f"language_model.model.layers.{l_idx}."
        ov_t = {
            k: v
            for k, v in exp_tensors.items()
            if k.startswith(lp)
            and ".mlp.switch_mlp." not in k
            and not k.endswith(".mlp.gate.weight")
        }
        ov_t[f"{lp}mlp.shared_expert_gate.weight"] = _st_entry(_bf((1, d), 0.09), "BF16")
        _write_safetensors_raw(ov_dir / f"dense_L{l_idx:02d}.safetensors", ov_t)

    infra_dir = root / "infra_mini"
    infra_dir.mkdir(parents=True, exist_ok=True)
    calib_dir = root / "calib_mini"
    calib_dir.mkdir(parents=True, exist_ok=True)
    pub_npz = calib_dir / "public_kld_mini.npz"
    np.savez(pub_npz, blocks=np.arange(16, dtype=np.int64).reshape(1, 16))

    return {
        "tc": tc,
        "bf16_dir": bf16_dir,
        "fisher_dir": fisher_dir,
        "fisher_summary": fisher_summary_p,
        "base_ckpt": base_ckpt,
        "ov_dir": ov_dir,
        "infra_dir": infra_dir,
        "pub_npz": pub_npz,
        "seqs": seqs_ordered,
        "offs": offs,
        "cal_audit": cal_audit,
    }


def make_experts_recipe(
    world: dict[str, Any],
    root: Path,
    *,
    name: str,
    pair_grid: str = "grid_9pair_gu2to4_dn2to4",
    units_per_layer: int | None = 72,
    sequential_quant_path: bool = False,
    allocation: dict[str, Any] | None = None,
    polish_scales: bool = True,
    yaqa_fisher: bool = True,
    safe_yaqa: bool = True,
    cs_svh: bool = False,
    h_in_mode: str = "w64_pbunion_cold",
    loost_cold_thresh: int = 64,
    device: str = "cpu",
) -> Any:
    cand_root = root / "cand_root"
    cand_root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "cpu_test.lock"
    cache_root = root / "cache"
    site = SiteProfile(
        name="experts-torch-local",
        vars=(
            ("cache_root", str(cache_root)),
            ("calib_root", str(root)),
            ("candidate_root", str(cand_root)),
            ("lock_path", str(lock_path)),
            ("research_root", str(root)),
            ("venv", str(root / "venv")),
            ("workspace", str(root / "ws")),
        ),
        allowed_read_roots=(str(root),),
        allowed_write_roots=(str(cand_root),),
        allowed_cache_roots=(
            str(cache_root),
            str(root / "ws" / "fast_viterbi_cache"),
            str(root / "torch_ext"),
        ),
        allowed_lock_paths=(str(lock_path),),
        forbidden_write_roots=(
            str(world["bf16_dir"]),
            str(world["base_ckpt"]),
            str(world["ov_dir"]),
        ),
    )
    raw = resolve_template(
        json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8")), site.vars_dict()
    )
    raw["name"] = name
    raw["device"] = device
    raw["bf16_dir"] = str(world["bf16_dir"])
    raw["infra_dir"] = str(world["infra_dir"])
    raw["out_dir"] = None
    raw["calib"]["public_kld_npz"] = str(world["pub_npz"])
    raw["calib"]["expert_calib_seqs"] = 6
    raw["experts"]["pair_grid"] = pair_grid
    raw["experts"]["units_per_layer"] = units_per_layer
    raw["experts"]["units_by_layer_json"] = None
    raw["experts"]["fisher_dir"] = str(world["fisher_dir"]) if (yaqa_fisher or cs_svh) else None
    raw["experts"]["yaqa_fisher"] = yaqa_fisher
    raw["experts"]["safe_yaqa"] = safe_yaqa
    raw["experts"]["cs_svh"] = cs_svh
    raw["experts"]["polish_scales"] = polish_scales
    raw["experts"]["h_in_mode"] = h_in_mode
    raw["experts"]["loost_cold_thresh"] = loost_cold_thresh
    raw["experts"]["sequential_quant_path"] = sequential_quant_path
    raw["experts"]["base_ckpt"] = str(world["base_ckpt"]) if sequential_quant_path else None
    raw["experts"]["override_stage_b_dir"] = str(world["ov_dir"]) if sequential_quant_path else None
    raw["dense"]["stage_a_dir"] = str(root / "dense_mini" / "dummy_sa")
    raw["dense"]["dense_fisher_npz"] = str(root / "dense_mini" / "dummy_df.npz")
    raw["dense"]["ple_bin_path"] = str(world["base_ckpt"] / "ple_table.bin")
    raw["launch"]["env"]["TORCH_EXTENSIONS_DIR"] = str(root / "torch_ext")
    raw["launch"]["env"]["FAST_VITERBI_CACHE"] = str(root / "ws" / "fast_viterbi_cache")
    raw["allocation"] = (
        allocation if allocation is not None else {"mode": "inline", "cost": {"cost_mode": "orig"}}
    )
    return parse_config(raw, site=site)


def write_scaled_v2_preset(
    preset_name: str,
    world: dict[str, Any],
    scratch: Path,
    *,
    name: str,
    units_per_layer: int,
    pool_u_range: list[list[Any]],
    u_ref: int,
    u_step: int,
) -> tuple[Path, Path, Path]:
    """Load shipped preset JSON and scale ONLY paths/device/8-expert unit budgets for 2L CPU."""
    cand_root = scratch / "cand_root"
    cand_root.mkdir(parents=True, exist_ok=True)
    lock_path = scratch / "cpu_v2.lock"
    cache_root = scratch / "cache"
    site = SiteProfile(
        name="v2-torch-local",
        vars=(
            ("cache_root", str(cache_root)),
            ("calib_root", str(scratch)),
            ("candidate_root", str(cand_root)),
            ("lock_path", str(lock_path)),
            ("research_root", str(scratch)),
            ("venv", str(scratch / "venv")),
            ("workspace", str(scratch / "ws")),
        ),
        allowed_read_roots=(str(scratch),),
        allowed_write_roots=(str(cand_root),),
        allowed_cache_roots=(
            str(cache_root),
            str(scratch / "ws" / "fast_viterbi_cache"),
            str(scratch / "torch_ext"),
        ),
        allowed_lock_paths=(str(lock_path),),
        forbidden_write_roots=(
            str(world["bf16_dir"]),
            str(world["base_ckpt"]),
            str(world["ov_dir"]),
        ),
    )
    site_p = scratch / f"site_{name}.json"
    site_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": site.name,
                "vars": dict(site.vars),
                "allowed_read_roots": list(site.allowed_read_roots),
                "allowed_write_roots": list(site.allowed_write_roots),
                "allowed_cache_roots": list(site.allowed_cache_roots),
                "allowed_lock_paths": list(site.allowed_lock_paths),
                "forbidden_write_roots": list(site.forbidden_write_roots),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    raw = resolve_template(
        json.loads((PRESETS_DIR / preset_name).read_text(encoding="utf-8")), site.vars_dict()
    )
    raw["name"] = name
    raw["device"] = "cpu"
    raw["bf16_dir"] = str(world["bf16_dir"])
    raw["infra_dir"] = str(world["infra_dir"])
    raw["out_dir"] = None
    raw["calib"]["public_kld_npz"] = str(world["pub_npz"])
    raw["calib"]["expert_calib_seqs"] = 6
    raw["experts"]["units_per_layer"] = int(units_per_layer)
    raw["experts"]["fisher_dir"] = str(world["fisher_dir"])
    raw["experts"]["loost_cold_thresh"] = 64
    if raw["experts"]["sequential_quant_path"]:
        raw["experts"]["base_ckpt"] = str(world["base_ckpt"])
        raw["experts"]["override_stage_b_dir"] = str(world["ov_dir"])
    raw["allocation"]["envelope"]["pool_u_range"] = pool_u_range
    raw["allocation"]["envelope"]["units_run"] = int(units_per_layer)
    raw["allocation"]["cross_layer"]["fisher_summary_json"] = str(world["fisher_summary"])
    raw["allocation"]["cross_layer"]["u_ref"] = int(u_ref)
    raw["allocation"]["cross_layer"]["u_step"] = int(u_step)
    raw["dense"]["stage_a_dir"] = str(scratch / "dense_mini" / "dummy_sa")
    raw["dense"]["dense_fisher_npz"] = str(scratch / "dense_mini" / "dummy_df.npz")
    raw["dense"]["ple_bin_path"] = str(world["base_ckpt"] / "ple_table.bin")
    raw["launch"]["env"]["TORCH_EXTENSIONS_DIR"] = str(scratch / "torch_ext")
    raw["launch"]["env"]["FAST_VITERBI_CACHE"] = str(scratch / "ws" / "fast_viterbi_cache")
    cfg_p = scratch / f"cfg_{name}.json"
    cfg_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return cfg_p, site_p, cand_root
