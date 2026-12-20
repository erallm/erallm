"""Stage D strict exported native `erallm-checkpoint` v1 verifier (`verify_exported_checkpoint`)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from erallm_format import (
    CODEC_AFFINE,
    CODEC_RAW,
    CODEC_TRELLIS_W15,
    Manifest,
    open_checkpoint,
)
from erallm_quant import capture, seq
from erallm_quant.capture.io import read_safetensors_header_with_metadata
from erallm_quant.config import check_not_tmp, check_read_path, reject_symlink_chain

from .io_atomic import (
    _ST_DTYPES_EXACT,
    GIB_1024,
    STQ_SUPPORTED_RATES,
    TILE,
    TRELLIS_W15_DIGEST,
    TRELLIS_W15_WINDOW,
    assert_trellis_w15_digest,
    atomic_write_json,
    dual_units,
)
from .manifest_adapter import _parse_eos_value, topology_to_text_config
from .packing_ple_verify import expected_dense_stq_kn, parse_and_verify_q4ples1_bin


def _collect_manifest_shards(manifest: Manifest) -> list[str]:
    shards: set[str] = set()
    for spec in manifest.tensors.values():
        if spec.shard is not None:
            shards.add(spec.shard)
        if spec.groups is not None:
            for grp in spec.groups:
                shards.add(grp.shard)
    return sorted(shards)


def _scan_and_verify_shards(
    od: Path,
    shard_names: list[str],
    eff_read_roots: tuple[str | Path, ...],
) -> tuple[dict[str, dict[str, Any]], int]:
    headers: dict[str, dict[str, Any]] = {}
    shard_file_bytes = 0
    for sname in shard_names:
        sp_rel = Path(sname)
        if sp_rel.is_absolute() or ".." in sp_rel.parts or len(sp_rel.parts) != 1:
            raise ValueError(f"shard name escapes checkpoint dir: {sname!r}")
        sp = check_read_path(od / sp_rel, eff_read_roots, f"shard {sname!r}")
        if not sp.is_file():
            raise FileNotFoundError(f"missing safetensors shard referenced by manifest: {sp}")
        flen = int(sp.stat().st_size)
        shard_file_bytes += flen
        hdr, st_meta, base = read_safetensors_header_with_metadata(sp)
        legacy_tok = "spec" + "1"
        if st_meta is not None:
            if not isinstance(st_meta, dict):
                raise ValueError(f"shard {sname!r}: __metadata__ must be a JSON object")
            for mk, mv in st_meta.items():
                if not isinstance(mk, str) or not isinstance(mv, str):
                    raise ValueError(
                        f"shard {sname!r}: __metadata__ entries must be string->string"
                    )
                if legacy_tok in mk.lower() or legacy_tok in mv.lower():
                    raise ValueError(
                        f"shard {sname!r}: forbidden legacy naming in __metadata__[{mk!r}]={mv!r}"
                    )
                if mk == "codec" and mv not in (CODEC_TRELLIS_W15, CODEC_AFFINE, CODEC_RAW):
                    raise ValueError(
                        f"shard {sname!r}: unsupported __metadata__['codec']={mv!r}"
                    )
        spans: list[tuple[int, int, str]] = []
        for tk, meta in hdr.items():
            if tk in headers:
                raise ValueError(f"duplicate tensor key across shards: {tk}")
            if not isinstance(meta, dict):
                raise ValueError(f"{tk} in {sname}: header metadata must be an object")
            offs = meta.get("data_offsets")
            if (
                not isinstance(offs, (list, tuple))
                or len(offs) != 2
                or isinstance(offs[0], bool)
                or isinstance(offs[1], bool)
                or not isinstance(offs[0], int)
                or not isinstance(offs[1], int)
            ):
                raise ValueError(f"{tk} in {sname}: invalid data_offsets {offs!r}")
            o0, o1 = int(offs[0]), int(offs[1])
            if o0 < 0 or o1 < o0 or base + o1 > flen:
                raise ValueError(
                    f"{tk} in {sname}: invalid data_offsets [{o0}, {o1}] for file_len {flen}"
                )
            dt = meta.get("dtype")
            if not isinstance(dt, str) or dt not in _ST_DTYPES_EXACT:
                raise ValueError(f"{tk} in {sname}: unsupported safetensors dtype {dt!r}")
            raw_shape = meta.get("shape")
            if not isinstance(raw_shape, list) or any(
                isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in raw_shape
            ):
                raise ValueError(f"{tk} in {sname}: invalid shape {raw_shape!r}")
            shape = [int(x) for x in raw_shape]
            _, itemsize = _ST_DTYPES_EXACT[dt]
            exp_bytes = math.prod(shape) * itemsize
            if (o1 - o0) != exp_bytes:
                raise ValueError(
                    f"{tk} in {sname}: data_offsets length {o1 - o0} != dtype/shape length {exp_bytes} ({dt} {shape})"
                )
            spans.append((o0, o1, tk))
            headers[tk] = {
                "file": sname,
                "dtype": dt,
                "shape": shape,
                "abs_off": base + o0,
                "bytes": o1 - o0,
            }
        if not spans:
            raise ValueError(f"shard {sname!r} has 0 tensors")
        spans.sort(key=lambda x: (x[0], x[1]))
        if spans[0][0] != 0:
            raise ValueError(
                f"shard {sname!r} first tensor {spans[0][2]!r} starts at {spans[0][0]} != 0"
            )
        for i in range(1, len(spans)):
            prev_o0, prev_o1, prev_k = spans[i - 1]
            cur_o0, _, cur_k = spans[i]
            if cur_o0 < prev_o1:
                raise ValueError(
                    f"shard {sname!r} overlapping tensor spans: {prev_k!r} [{prev_o0}, {prev_o1}) overlaps {cur_k!r} at {cur_o0}"
                )
            if cur_o0 > prev_o1:
                raise ValueError(
                    f"shard {sname!r} unmapped gap [{prev_o1}, {cur_o0}) between {prev_k!r} and {cur_k!r}"
                )
        if base + spans[-1][1] != flen:
            raise ValueError(
                f"shard {sname!r} trailing unindexed bytes: data end {base + spans[-1][1]} != file_len {flen}"
            )
    return headers, shard_file_bytes


def _verify_manifest_vs_headers(
    manifest: Manifest,
    headers: dict[str, dict[str, Any]],
) -> tuple[set[str], int]:
    claimed: set[str] = set()
    dense_trellis_bases: set[str] = set()
    n_affine = 0

    def _check_key(key: str, shard: str, dtype: str, shape: list[int]) -> None:
        meta = headers.get(key)
        if meta is None:
            raise KeyError(f"manifest tensor key {key!r} missing from safetensors shards")
        if meta["file"] != shard:
            raise ValueError(
                f"{key}: manifest maps to shard {shard!r}, but tensor resides in {meta['file']!r}"
            )
        if meta["dtype"] != dtype or meta["shape"] != shape:
            raise ValueError(
                f"{key}: expected {dtype} {shape}, got {meta['dtype']} {meta['shape']}"
            )
        claimed.add(key)

    for name, spec in manifest.tensors.items():
        if spec.codec == CODEC_TRELLIS_W15:
            if spec.groups is not None:
                _, out_dim, in_dim = spec.shape
                in_t, out_t = in_dim // TILE, out_dim // TILE
                for grp in spec.groups:
                    if grp.rate_n not in STQ_SUPPORTED_RATES:
                        raise ValueError(f"{name} g{grp.group_id}: unsupported rate_n={grp.rate_n}")
                    g_stem = f"{name}.g{grp.group_id}"
                    if f"{g_stem}.trellis" in headers:
                        stem = g_stem
                    elif (
                        len(spec.groups) == 1 and grp.group_id == 0 and f"{name}.trellis" in headers
                    ):
                        stem = name
                    else:
                        raise KeyError(f"{name}: missing safetensors group g{grp.group_id} trellis")
                    _check_key(
                        f"{stem}.trellis", grp.shard, "U16", [grp.count, in_t, out_t, grp.rate_n]
                    )
                    _check_key(f"{stem}.suh", grp.shard, "F16", [grp.count, in_dim])
                    _check_key(f"{stem}.svh", grp.shard, "F16", [grp.count, out_dim])
            else:
                assert spec.shard is not None and spec.rate_n is not None
                if spec.rate_n not in STQ_SUPPORTED_RATES:
                    raise ValueError(f"{name}: unsupported rate_n={spec.rate_n}")
                out_dim, in_dim = spec.shape
                _check_key(
                    f"{name}.trellis",
                    spec.shard,
                    "U16",
                    [in_dim // TILE, out_dim // TILE, spec.rate_n],
                )
                _check_key(f"{name}.suh", spec.shard, "F16", [in_dim])
                _check_key(f"{name}.svh", spec.shard, "F16", [out_dim])
                dense_trellis_bases.add(name)
        elif spec.codec == CODEC_AFFINE:
            assert spec.shard is not None and spec.bits is not None and spec.group_size is not None
            lead = list(spec.shape[:-1])
            in_dim = int(spec.shape[-1])
            ng = in_dim // spec.group_size
            wc = (ng * spec.group_size * spec.bits) // 32
            _check_key(f"{name}.weight", spec.shard, "U32", [*lead, wc])
            _check_key(f"{name}.scales", spec.shard, "BF16", [*lead, ng])
            _check_key(f"{name}.biases", spec.shard, "BF16", [*lead, ng])
            n_affine += 1
        elif spec.codec == CODEC_RAW:
            assert spec.shard is not None and spec.dtype is not None
            _check_key(name, spec.shard, spec.dtype, list(spec.shape))
        else:
            raise ValueError(f"{name}: unsupported codec {spec.codec!r}")

    unclaimed = sorted(set(headers.keys()) - claimed)
    if unclaimed:
        raise ValueError(
            f"safetensors shards contain tensors undeclared in manifest: {unclaimed[:5]}"
        )
    return dense_trellis_bases, n_affine


def _verify_qwen4_completeness(
    manifest: Manifest,
    tc: dict[str, Any],
) -> tuple[int, str, dict[str, Any], dict[int, int]]:
    nl = int(tc["num_hidden_layers"])
    d = int(tc["hidden_size"])
    hc = int(tc["hc_count"])
    h = hc * d
    hc_lr = int(tc["hc_lowrank"])
    ne = int(tc["num_experts"])
    inter = int(tc["moe_intermediate_size"])
    sh_i = int(tc["shared_expert_intermediate_size"])
    ple_dim = int(tc["ple_embed_dim"])
    ple_heads = (int(tc["ngram_size"]) - 1) * int(tc["heads_per_ngram"])
    vocab = int(tc["vocab_size"])
    layer_types = list(tc["layer_types"])
    if (
        hc != 4
        or d % 256 != 0
        or hc_lr % 64 != 0
        or inter % 128 != 0
        or sh_i % 128 != 0
        or ne % 32 != 0
        or ne > 512
    ):
        raise ValueError("ModelCfg tiling invariants violated")
    if len(layer_types) != nl:
        raise ValueError(f"layer_types len {len(layer_types)} != num_hidden_layers {nl}")
    if "norm_convention" in tc:
        norm_conv = tc["norm_convention"]
        if norm_conv not in ("plus_one_bf16", "zero_centred"):
            raise ValueError(
                f"unsupported architecture.topology.norm_convention={norm_conv!r} "
                "(expected 'plus_one_bf16' or 'zero_centred')"
            )

    tensors = manifest.tensors
    expected_keys: set[str] = set()

    def _require_raw(key: str, dtype: str, shape: tuple[int, ...]) -> None:
        sp = tensors.get(key)
        if sp is None:
            raise KeyError(f"missing required raw tensor {key}")
        if sp.codec != CODEC_RAW or sp.dtype != dtype or sp.shape != shape:
            raise ValueError(
                f"{key}: expected raw {dtype} {shape}, got {sp.codec} {sp.dtype} {sp.shape}"
            )
        expected_keys.add(key)

    def _require_dense_k6(key: str) -> None:
        sp = tensors.get(key)
        if sp is None:
            raise KeyError(f"missing required dense STQ-K6 tensor {key}")
        exp_kn = expected_dense_stq_kn(key, tc)
        if sp.codec != CODEC_TRELLIS_W15 or sp.groups is not None or sp.rate_n != 96:
            raise ValueError(f"{key}: expected dense trellis-w15 rate_n=96, got {sp}")
        if exp_kn is not None and sp.shape != (exp_kn[1], exp_kn[0]):
            raise ValueError(f"{key}: shape {sp.shape} != expected {(exp_kn[1], exp_kn[0])}")
        expected_keys.add(key)

    def _require_affine(
        key: str, exp_n: int, exp_k: int, exp_gs: int, allowed_bits: tuple[int, ...] = (8,)
    ) -> int:
        sp = tensors.get(key)
        if sp is None:
            raise KeyError(f"missing required affine tensor {key}")
        if (
            sp.codec != CODEC_AFFINE
            or sp.shape != (exp_n, exp_k)
            or sp.group_size != exp_gs
            or sp.bits not in allowed_bits
        ):
            raise ValueError(
                f"{key}: expected affine shape={(exp_n, exp_k)} gs={exp_gs} bits in {allowed_bits}, got {sp}"
            )
        assert sp.bits is not None
        expected_keys.add(key)
        return int(sp.bits)

    def _require_dense_matrix(key: str) -> None:
        raw_key = f"{key}.weight"
        sp_q = tensors.get(key)
        sp_r = tensors.get(raw_key)
        if sp_q is not None and sp_r is not None:
            raise ValueError(f"{key}: cannot declare both quantized {key} and raw {raw_key}")
        exp_kn = expected_dense_stq_kn(key, tc)
        exp_shape = (exp_kn[1], exp_kn[0]) if exp_kn is not None else None
        if sp_r is not None:
            if sp_r.codec != CODEC_RAW or sp_r.dtype != "BF16":
                raise ValueError(f"{raw_key}: expected raw BF16, got {sp_r}")
            if exp_shape is not None and sp_r.shape != exp_shape:
                raise ValueError(f"{raw_key}: shape {sp_r.shape} != expected {exp_shape}")
            expected_keys.add(raw_key)
            return
        if sp_q is None:
            raise KeyError(f"missing required dense tensor {key}")
        if sp_q.codec == CODEC_TRELLIS_W15:
            if sp_q.groups is not None or sp_q.rate_n != 96:
                raise ValueError(f"{key}: expected dense trellis-w15 rate_n=96, got {sp_q}")
        elif sp_q.codec == CODEC_AFFINE:
            if sp_q.bits != 8 or sp_q.group_size != 64:
                raise ValueError(f"{key}: expected dense affine 8-bit gs=64, got {sp_q}")
        else:
            raise ValueError(f"{key}: unsupported dense codec {sp_q.codec!r}")
        if exp_shape is not None and sp_q.shape != exp_shape:
            raise ValueError(f"{key}: shape {sp_q.shape} != expected {exp_shape}")
        expected_keys.add(key)

    def _require_aux_matrix(key: str, exp_n: int, exp_k: int, exp_gs: int) -> None:
        raw_key = f"{key}.weight"
        sp_q = tensors.get(key)
        sp_r = tensors.get(raw_key)
        if sp_q is not None and sp_r is not None:
            raise ValueError(f"{key}: cannot declare both affine {key} and raw {raw_key}")
        if sp_r is not None:
            _require_raw(raw_key, "BF16", (exp_n, exp_k))
            return
        _require_affine(key, exp_n, exp_k, exp_gs)

    def _require_moe_layer(pfx: str) -> dict[str, Any]:
        g_sp = tensors.get(f"{pfx}gate_proj")
        u_sp = tensors.get(f"{pfx}up_proj")
        d_sp = tensors.get(f"{pfx}down_proj")
        if g_sp is None or u_sp is None or d_sp is None:
            raise KeyError(f"{pfx}: missing gate_proj/up_proj/down_proj ragged tensors")
        if g_sp.groups is None or u_sp.groups is None or d_sp.groups is None:
            raise ValueError(f"{pfx}: switch_mlp tensors must declare ragged groups")
        if (
            g_sp.shape != (ne, inter, d)
            or u_sp.shape != (ne, inter, d)
            or d_sp.shape != (ne, d, inter)
        ):
            raise ValueError(
                f"{pfx}: switch_mlp shapes {(g_sp.shape, u_sp.shape, d_sp.shape)} mismatch geometry"
            )
        expected_keys.update((f"{pfx}gate_proj", f"{pfx}up_proj", f"{pfx}down_proj"))
        return {
            "n_groups_g": len(g_sp.groups),
            "n_groups_d": len(d_sp.groups),
            "rates_g": [g.rate_n for g in g_sp.groups],
            "rates_d": [g.rate_n for g in d_sp.groups],
        }

    _require_dense_matrix("language_model.lm_head")
    emb_bits = _require_affine(
        "language_model.model.embed_tokens", vocab, d, exp_gs=64, allowed_bits=(4, 8)
    )
    _require_raw("language_model.model.hyper_connection_mixer.hc_norm.weight", "BF16", (h,))
    _require_aux_matrix(
        "language_model.model.hyper_connection_mixer.input_mix_weight_down", hc_lr, h, 64
    )
    _require_aux_matrix(
        "language_model.model.hyper_connection_mixer.input_mix_weight_up", h, hc_lr, 64
    )

    gdn_nv = int(tc["linear_num_value_heads"])
    gdn_dv = int(tc["linear_value_head_dim"])
    gdn_ch = 2 * int(tc["linear_num_key_heads"]) * int(tc["linear_key_head_dim"]) + gdn_nv * gdn_dv
    gdn_ck = int(tc["linear_conv_kernel_dim"])
    qsa_hd = int(tc["head_dim"])
    idx_hd = int(tc["indexer_head_dim"])
    ple_ck = int(tc["ple_conv_kernel_size"])

    moe_group_hist: dict[int, int] = {}
    for l_idx in range(nl):
        lp = f"language_model.model.layers.{l_idx}."
        for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
            _require_raw(f"{lp}{hc_n}.hc_norm.weight", "BF16", (h,))
            _require_raw(f"{lp}{hc_n}.block_inject_weight.weight", "BF16", (hc, h))
            _require_aux_matrix(f"{lp}{hc_n}.input_mix_weight_down", hc_lr, h, 64)
            _require_aux_matrix(f"{lp}{hc_n}.input_mix_weight_up", h, hc_lr, 64)
        if layer_types[l_idx] == "linear_attention":
            for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                _require_dense_matrix(f"{lp}linear_attn.{p}")
            for p in ("in_proj_a", "in_proj_b"):
                _require_aux_matrix(f"{lp}linear_attn.{p}", gdn_nv, d, 128)
            _require_raw(f"{lp}linear_attn.conv1d.weight", "BF16", (gdn_ch, gdn_ck, 1))
            _require_raw(f"{lp}linear_attn.A_log", "BF16", (gdn_nv,))
            _require_raw(f"{lp}linear_attn.dt_bias", "BF16", (gdn_nv,))
            _require_raw(f"{lp}linear_attn.norm.weight", "BF16", (gdn_dv,))
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
                _require_dense_matrix(f"{lp}self_attn.{p}")
            _require_raw(f"{lp}self_attn.q_norm.weight", "BF16", (qsa_hd,))
            _require_raw(f"{lp}self_attn.k_norm.weight", "BF16", (qsa_hd,))
            _require_raw(f"{lp}self_attn.indexer.q_layernorm.weight", "BF16", (idx_hd,))
            _require_raw(f"{lp}self_attn.indexer.k_layernorm.weight", "BF16", (idx_hd,))
        if (l_idx + 1) in tc.get("ple_layer_ids", []):
            _require_aux_matrix(f"{lp}ple.key_proj", h, ple_dim, 64)
            _require_aux_matrix(f"{lp}ple.value_proj", d, ple_dim, 64)
            _require_raw(f"{lp}ple.norm_key.weight", "BF16", (h,))
            _require_raw(f"{lp}ple.norm_query.weight", "BF16", (h,))
            _require_raw(f"{lp}ple.norm_conv.weight", "BF16", (h,))
            _require_raw(f"{lp}ple.conv1d.weight", "BF16", (h, ple_ck, 1))
            _require_raw(
                f"{lp}ple.ple_embedding.layer_multipliers", "I64", (int(tc["ngram_size"]),)
            )
            _require_raw(f"{lp}ple.ple_embedding.ngram_heads_vocab_sizes", "I64", (ple_heads,))
            _require_raw(f"{lp}ple.ple_embedding.ngram_heads_offsets", "I64", (ple_heads,))
            _require_raw(f"{lp}ple.ple_embedding.ngram_embedding.weight_scale", "BF16", (1,))
        _require_raw(f"{lp}mlp.gate.weight", "BF16", (ne, d))
        _require_raw(f"{lp}mlp.shared_expert_gate.weight", "BF16", (1, d))
        for p in ("gate_proj", "up_proj", "down_proj"):
            _require_dense_matrix(f"{lp}mlp.shared_expert.{p}")
        mp = _require_moe_layer(f"{lp}mlp.switch_mlp.")
        moe_group_hist[mp["n_groups_g"]] = moe_group_hist.get(mp["n_groups_g"], 0) + 1

    mtp = "language_model.mtp."
    _require_raw(f"{mtp}pre_fc_norm_embedding.weight", "BF16", (d,))
    _require_raw(f"{mtp}pre_fc_norm_hidden.weight", "BF16", (h,))
    _require_affine(f"{mtp}fc_embedding", d, d, 64)
    _require_affine(f"{mtp}fc_hidden", d, d, 64)
    _require_raw(f"{mtp}hyper_connection_mixer.hc_norm.weight", "BF16", (h,))
    _require_affine(f"{mtp}hyper_connection_mixer.input_mix_weight_down", hc_lr, h, 64)
    _require_affine(f"{mtp}hyper_connection_mixer.input_mix_weight_up", h, hc_lr, 64)

    ml0 = f"{mtp}layers.0."
    for hc_n in ("attn_hyper_connection", "mlp_hyper_connection"):
        _require_raw(f"{ml0}{hc_n}.hc_norm.weight", "BF16", (h,))
        _require_raw(f"{ml0}{hc_n}.block_inject_weight.weight", "BF16", (hc, h))
        _require_affine(f"{ml0}{hc_n}.input_mix_weight_down", hc_lr, h, 64)
        _require_affine(f"{ml0}{hc_n}.input_mix_weight_up", h, hc_lr, 64)
    _require_raw(f"{ml0}self_attn.q_norm.weight", "BF16", (qsa_hd,))
    _require_raw(f"{ml0}self_attn.k_norm.weight", "BF16", (qsa_hd,))
    _require_raw(f"{ml0}self_attn.indexer.q_layernorm.weight", "BF16", (idx_hd,))
    _require_raw(f"{ml0}self_attn.indexer.k_layernorm.weight", "BF16", (idx_hd,))
    _require_raw(f"{ml0}mlp.gate.weight", "BF16", (ne, d))
    _require_raw(f"{ml0}mlp.shared_expert_gate.weight", "BF16", (1, d))

    q_spec = tensors.get(f"{ml0}self_attn.q_proj")
    mtp_dense_mode = (
        "stq_k6" if (q_spec is not None and q_spec.codec == CODEC_TRELLIS_W15) else "affine8"
    )
    if mtp_dense_mode == "stq_k6":
        for p in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.indexer.index_qk_proj",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ):
            _require_dense_k6(f"{ml0}{p}")
    else:
        qsa_out = int(tc["num_attention_heads"]) * qsa_hd
        qsa_kv = int(tc["num_key_value_heads"]) * qsa_hd
        idx_out = (int(tc["indexer_n_heads"]) + int(tc["indexer_kv_heads"])) * idx_hd
        _require_affine(f"{ml0}self_attn.q_proj", 2 * qsa_out, d, 128)
        _require_affine(f"{ml0}self_attn.k_proj", qsa_kv, d, 128)
        _require_affine(f"{ml0}self_attn.v_proj", qsa_kv, d, 128)
        _require_affine(f"{ml0}self_attn.o_proj", d, qsa_out, 64)
        _require_affine(f"{ml0}self_attn.indexer.index_qk_proj", idx_out, d, 128)
        _require_affine(f"{ml0}mlp.shared_expert.gate_proj", sh_i, d, 128)
        _require_affine(f"{ml0}mlp.shared_expert.up_proj", sh_i, d, 128)
        _require_affine(f"{ml0}mlp.shared_expert.down_proj", d, sh_i, 128)
    mtp_moe_info = _require_moe_layer(f"{ml0}mlp.switch_mlp.")
    extra_tensors = sorted(set(tensors.keys()) - expected_keys)
    if extra_tensors:
        raise ValueError(
            f"unexpected tensor(s) in {capture.MODEL_TYPE} manifest: {extra_tensors[:5]}"
        )
    return emb_bits, mtp_dense_mode, mtp_moe_info, moe_group_hist


def verify_exported_checkpoint(
    out_dir: str | Path,
    max_active_non_ple_gib: float | None = None,
    max_total_gib: float | None = None,
    require_ple: bool = True,
    write_summary: bool = False,
    *,
    require_tokenizer: bool = True,
    require_license: bool | None = None,
    reported_out_dir: str | Path | None = None,
    allowed_read_roots: Iterable[str | Path] = (),
    allowed_write_roots: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Pure-CPU zero-torch native `erallm-checkpoint` v1 verifier (Stage D)."""
    t0 = time.perf_counter()
    assert_trellis_w15_digest()
    for cap_name, cap_val in (
        ("max_active_non_ple_gib", max_active_non_ple_gib),
        ("max_total_gib", max_total_gib),
    ):
        if cap_val is not None and (
            isinstance(cap_val, bool)
            or not isinstance(cap_val, (int, float))
            or not math.isfinite(float(cap_val))
            or float(cap_val) < 0.0
        ):
            raise ValueError(f"{cap_name} must be finite >= 0 or None, got {cap_val!r}")
    raw_od = Path(out_dir).expanduser()
    reject_symlink_chain(raw_od, allowed_read_roots, "checkpoint_dir", check_raw_parent=True)
    od = check_not_tmp(raw_od)
    if not od.is_dir():
        raise FileNotFoundError(f"exported checkpoint dir not found: {od}")
    eff_read_roots = tuple(allowed_read_roots) or (od,)
    check_read_path(raw_od, eff_read_roots, "checkpoint_dir")

    for legacy_name in ("config.json", "model.safetensors.index.json"):
        if (od / legacy_name).exists():
            raise ValueError(
                f"unexpected legacy file {legacy_name!r} in native erallm-checkpoint dir {od}"
            )

    reject_symlink_chain(raw_od / "manifest.json", eff_read_roots, "manifest.json")
    check_read_path(od / "manifest.json", eff_read_roots, "manifest.json")
    manifest = open_checkpoint(od)

    shard_names = _collect_manifest_shards(manifest)
    if not shard_names:
        raise ValueError("manifest references 0 safetensors shards")
    on_disk_shards = sorted(p.name for p in od.glob("*.safetensors") if p.is_file())
    if on_disk_shards != shard_names:
        extra_disk = sorted(set(on_disk_shards) - set(shard_names))
        missing_disk = sorted(set(shard_names) - set(on_disk_shards))
        raise ValueError(
            f"safetensors shards on disk do not match manifest: extra={extra_disk}, missing={missing_disk}"
        )

    headers, shard_file_bytes = _scan_and_verify_shards(od, shard_names, eff_read_roots)
    dense_trellis_bases, n_affine = _verify_manifest_vs_headers(manifest, headers)

    tc = topology_to_text_config(manifest)
    emb_bits_actual: int | None = None
    mtp_dense_mode: str | None = None
    mtp_moe_info: dict[str, Any] | None = None
    moe_group_hist: dict[int, int] = {}
    if manifest.architecture.id == capture.MODEL_TYPE:
        capture.validate_required_topology_keys(
            manifest.architecture.topology,
            require_ple_eos_key="ple_eos_token_id",
            extra_keys=capture.QWEN4_INDEXER_TOPOLOGY_KEYS,
            context="manifest.architecture.topology",
        )
        emb_bits_actual, mtp_dense_mode, mtp_moe_info, moe_group_hist = _verify_qwen4_completeness(
            manifest, tc
        )

    def _pread_arr(key: str, dtype: np.dtype[Any], slice_bytes: int | None = None) -> np.ndarray:
        m = headers[key]
        sf = check_read_path(od / m["file"], eff_read_roots, f"shard {m['file']!r}")
        with open(sf, "rb") as fh:
            fh.seek(m["abs_off"])
            raw = fh.read(m["bytes"] if slice_bytes is None else slice_bytes)
        return np.frombuffer(raw, dtype=dtype).copy()

    spot_base = "language_model.model.layers.0.mlp.shared_expert.down_proj"
    if spot_base not in dense_trellis_bases and dense_trellis_bases:
        spot_base = sorted(dense_trellis_bases)[0]
    if spot_base in dense_trellis_bases:
        tr0 = _pread_arr(f"{spot_base}.trellis", np.dtype("<u2")).reshape(
            headers[f"{spot_base}.trellis"]["shape"]
        )
        su0 = _pread_arr(f"{spot_base}.suh", np.dtype("<f2"))
        sv0 = _pread_arr(f"{spot_base}.svh", np.dtype("<f2"))
        w0_dec = seq.decode_stq_u16_matrix_f64_cpu(tr0, su0, sv0)
        if not np.isfinite(w0_dec).all():
            raise FloatingPointError(f"{spot_base}: non-finite decoded trellis-w15 values")

    ple_aux = manifest.aux_containers.get("ple")
    ple_info: dict[str, Any] | None = None
    ple_bytes = 0
    if ple_aux is not None:
        ple_bin = check_read_path(od / ple_aux.file, eff_read_roots, ple_aux.file)
        expected_ple_rows = int(ple_aux.total_rows)
        ple_head_sizes: list[int] | None = None
        ple_lids = [int(x) for x in tc.get("ple_layer_ids", [])]
        if ple_lids:
            pl_idx = ple_lids[0] - 1
            k_sz = f"language_model.model.layers.{pl_idx}.ple.ple_embedding.ngram_heads_vocab_sizes"
            k_of = f"language_model.model.layers.{pl_idx}.ple.ple_embedding.ngram_heads_offsets"
            if k_sz in headers and k_of in headers:
                h_sz = _pread_arr(k_sz, np.dtype("<i8"))
                h_of = _pread_arr(k_of, np.dtype("<i8"))
                if h_sz.shape != (16,) or h_of.shape != (16,) or bool((h_sz <= 0).any()):
                    raise ValueError(
                        f"invalid PLE head vocab metadata: sizes={h_sz.tolist()} offsets={h_of.tolist()}"
                    )
                expect_of = np.cumsum(np.concatenate(([0], h_sz[:-1])), dtype=np.int64)
                if not np.array_equal(h_of, expect_of):
                    raise ValueError(
                        f"non-contiguous PLE head layout: offsets={h_of.tolist()} != expected {expect_of.tolist()}"
                    )
                meta_rows = int(np.sum(h_sz))
                if meta_rows != expected_ple_rows:
                    raise ValueError(
                        f"PLE aux_container total_rows={expected_ple_rows} != metadata rows={meta_rows}"
                    )
                ple_head_sizes = [int(x) for x in h_sz.tolist()]
        ple_info = parse_and_verify_q4ples1_bin(
            ple_bin,
            expected_head_dim=int(ple_aux.head_dim),
            expected_code_bits=int(ple_aux.code_bits),
            expected_total_rows=expected_ple_rows,
            spotcheck_rows=16,
            head_vocab_sizes=ple_head_sizes,
            allowed_read_roots=eff_read_roots,
        )
        if reported_out_dir is not None:
            ple_info["path"] = str(Path(reported_out_dir) / ple_aux.file)
        ple_bytes = int(ple_info["bytes"])
    else:
        if (od / "ple_table.bin").exists():
            raise ValueError(
                f"ple_table.bin present on disk but undeclared in manifest.aux_containers: {od}"
            )
        if require_ple:
            raise FileNotFoundError(f"manifest missing required 'ple' aux_container in {od}")

    tok_summary: dict[str, int] | None = None
    if require_tokenizer:
        tj_p = check_read_path(od / "tokenizer.json", eff_read_roots, "tokenizer.json")
        if not tj_p.is_file():
            raise FileNotFoundError(f"missing required tokenizer.json in {od}")
        tok_obj = json.loads(tj_p.read_text(encoding="utf-8"))
        vocab_map = tok_obj.get("model", {}).get("vocab", {})
        merges_arr = tok_obj.get("model", {}).get("merges", [])
        added_arr = tok_obj.get("added_tokens", [])
        if not vocab_map or not merges_arr:
            raise ValueError("tokenizer.json missing non-empty model.vocab or model.merges")
        added_contents = {e.get("content") for e in added_arr}
        for req_tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            if req_tok not in added_contents and req_tok not in vocab_map:
                raise ValueError(f"tokenizer.json missing required Qwen4 control token {req_tok!r}")
        gc_p = check_read_path(
            od / "generation_config.json", eff_read_roots, "generation_config.json"
        )
        if not gc_p.is_file():
            raise FileNotFoundError(f"missing generation_config.json in {od}")
        gc_obj = json.loads(gc_p.read_text(encoding="utf-8"))
        if not isinstance(gc_obj, dict):
            raise ValueError("generation_config.json must be a JSON object")
        gc_eos_raw = gc_obj.get("eos_token_id")
        if gc_eos_raw is None:
            raise ValueError("generation_config.json missing eos_token_id")
        if isinstance(gc_eos_raw, bool):
            raise ValueError(
                f"generation_config.json eos_token_id must not be bool: {gc_eos_raw!r}"
            )
        gc_eos_parsed = _parse_eos_value(gc_eos_raw)
        if not gc_eos_parsed:
            raise ValueError("generation_config.json eos_token_id must not be empty")
        if tuple(gc_eos_parsed) != tuple(manifest.eos_token_ids):
            raise ValueError(
                f"generation_config.json eos_token_id {list(gc_eos_parsed)} != "
                f"manifest.eos_token_ids {list(manifest.eos_token_ids)}"
            )
        tok_summary = {
            "vocab_size": len(vocab_map),
            "merges": len(merges_arr),
            "added_tokens": len(added_arr),
        }

    eff_require_license = (
        bool(require_tokenizer) if require_license is None else bool(require_license)
    )
    if eff_require_license:
        reject_symlink_chain(raw_od / "LICENSE", eff_read_roots, "LICENSE")
        lic_p = check_read_path(od / "LICENSE", eff_read_roots, "LICENSE")
        if not lic_p.is_file() or lic_p.stat().st_size == 0:
            raise FileNotFoundError(f"missing required non-empty LICENSE in {od}")

    meta_files = (
        "LICENSE",
        "manifest.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "chat_template.jinja",
    )
    meta_bytes = sum(int((od / fn).stat().st_size) for fn in meta_files if (od / fn).is_file())
    active_non_ple_bytes = int(shard_file_bytes)
    total_disk_bytes = int(shard_file_bytes + ple_bytes + meta_bytes)
    act_gib = active_non_ple_bytes / GIB_1024
    tot_gib = total_disk_bytes / GIB_1024

    if max_active_non_ple_gib is not None and act_gib > float(max_active_non_ple_gib):
        raise AssertionError(
            f"active_non_ple_gib {act_gib:.4f} GiB exceeds cap {float(max_active_non_ple_gib):.4f} GiB"
        )
    if max_total_gib is not None and tot_gib > float(max_total_gib):
        raise AssertionError(
            f"total_disk_gib {tot_gib:.4f} GiB exceeds cap {float(max_total_gib):.4f} GiB"
        )

    summary = {
        "mode": "verify",
        "verdict": "PASS",
        "format": manifest.format,
        "format_version": manifest.format_version,
        "architecture": manifest.architecture.id,
        "out_dir": str(reported_out_dir if reported_out_dir is not None else od),
        "codebook": f"trellis-w15 (window={TRELLIS_W15_WINDOW}, digest={TRELLIS_W15_DIGEST})",
        "num_layers": int(manifest.architecture.num_layers),
        "embed_bits": emb_bits_actual,
        "mtp_layer0_dense": mtp_dense_mode,
        "mtp_moe": mtp_moe_info,
        "n_shards": len(shard_names),
        "n_manifest_tensors": len(manifest.tensors),
        "n_safetensors_keys": len(headers),
        "n_dense_stq_k6": len(dense_trellis_bases),
        "n_affine_tensors": n_affine,
        "moe_group_count_hist": {str(k): v for k, v in sorted(moe_group_hist.items())},
        "ple_table": ple_info,
        "tokenizer": tok_summary,
        "footprint": {
            "active_non_ple": dual_units(active_non_ple_bytes),
            "ple_q4ples1_bin": dual_units(ple_bytes),
            "metadata_and_tokenizer": dual_units(meta_bytes),
            "total_disk": dual_units(total_disk_bytes),
        },
        "caps_gib": {
            "max_active_non_ple_gib": max_active_non_ple_gib,
            "max_total_gib": max_total_gib,
            "active_non_ple_gib": round(act_gib, 4),
            "total_disk_gib": round(tot_gib, 4),
            "within_caps": True,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if write_summary:
        atomic_write_json(
            od / "verify_summary.json", summary, allowed_write_roots=allowed_write_roots
        )
    return summary
