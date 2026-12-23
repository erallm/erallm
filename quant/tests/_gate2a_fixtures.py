"""Compact CPU test fixture builders for Gate 2 PR 2A streaming planner tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from erallm_quant.planner import ModelInventory

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def write_header_only_safetensors(
    path: Path, tensors: dict[str, tuple[tuple[int, ...], str]]
) -> None:
    """Write a valid safetensors JSON header with zero-length offsets (no weight bytes on disk)."""
    hdr: dict[str, Any] = {}
    for name, (shape, dtype) in sorted(tensors.items()):
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 0]}
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def make_site(tmp_path: Path, extra_read_roots: tuple[Path, ...] = ()) -> Path:
    base = tmp_path / "site_root"
    sv = {
        "research_root": str(base / "res"),
        "calib_root": str(base / "cal"),
        "lock_path": str(base / "locks" / "quant.lock"),
        "candidate_root": str(base / "out"),
        "cache_root": str(base / "cache"),
    }
    for key in ("research_root", "calib_root", "candidate_root", "cache_root"):
        Path(sv[key]).mkdir(parents=True, exist_ok=True)
    Path(sv["lock_path"]).parent.mkdir(parents=True, exist_ok=True)
    read_roots = [sv["research_root"], sv["calib_root"], sv["candidate_root"]] + [
        str(p) for p in extra_read_roots
    ]
    site_obj = {
        "schema_version": 1,
        "name": "gate2a_site",
        "vars": sv,
        "allowed_read_roots": read_roots,
        "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
        "allowed_cache_roots": [sv["cache_root"]],
        "allowed_lock_paths": [sv["lock_path"]],
    }
    sp = tmp_path / "gate2a_site.json"
    sp.write_text(json.dumps(site_obj), encoding="utf-8")
    return sp


def expand_qwen4_specs() -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], str]]]:
    raw = json.loads((FIXTURES_DIR / "qwen4_shape_fixture.json").read_text(encoding="utf-8"))
    tc = raw["config"]["text_config"]
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        k: (tuple(v[0]), str(v[1])) for k, v in raw["root_tensors"].items()
    }
    for l_idx, lt in enumerate(tc["layer_types"]):
        p = f"model.language_model.layers.{l_idx}."
        for k, v in raw["layer_common_tensors"].items():
            specs[f"{p}{k}"] = (tuple(v[0]), str(v[1]))
        lt_map = (
            raw["linear_attention_tensors"]
            if lt == "linear_attention"
            else raw["full_attention_tensors"]
        )
        for k, v in lt_map.items():
            specs[f"{p}{k}"] = (tuple(v[0]), str(v[1]))
        if (l_idx + 1) in tc["ple_layer_ids"]:
            for k, v in raw["ple_layer_extra_tensors"].items():
                specs[f"{p}{k}"] = (tuple(v[0]), str(v[1]))
            sh_shape = tuple(raw["ple_shards"]["shape"])
            sh_dt = str(raw["ple_shards"]["dtype"])
            for sh in range(int(raw["ple_shards"]["count"])):
                specs[f"{p}ple.ple_embedding.ngram_embedding.shard_{sh}.weight"] = (sh_shape, sh_dt)
    for k, v in raw["mtp_root_tensors"].items():
        specs[k] = (tuple(v[0]), str(v[1]))
    mp = "mtp.layers.0."
    for k, v in raw["layer_common_tensors"].items():
        specs[f"{mp}{k}"] = (tuple(v[0]), str(v[1]))
    for k, v in raw["full_attention_tensors"].items():
        specs[f"{mp}{k}"] = (tuple(v[0]), str(v[1]))
    return raw, specs


def expand_qwen4_fixture() -> tuple[dict[str, Any], ModelInventory]:
    raw, specs = expand_qwen4_specs()
    inv = ModelInventory.from_header_specs(
        raw["config"],
        specs,
        model_id=raw["model_id"],
        asset_bytes=int(raw["asset_bytes"]),
    )
    return raw, inv


def build_full_qwen4_header_dir(model_dir: Path) -> Path:
    """Create a 2-shard header-only full 40-layer Qwen4-35B-A3B model directory on disk."""
    raw, specs = expand_qwen4_specs()
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(raw["config"], indent=2), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    keys = sorted(specs)
    mid = len(keys) // 2
    sh1 = {k: specs[k] for k in keys[:mid]}
    sh2 = {k: specs[k] for k in keys[mid:]}
    write_header_only_safetensors(model_dir / "model-00001-of-00002.safetensors", sh1)
    write_header_only_safetensors(model_dir / "model-00002-of-00002.safetensors", sh2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in sh1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in sh2})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return model_dir


def build_dense_specs(
    *,
    n_layers: int = 32,
    hidden: int = 4096,
    kv_dim: int = 1024,
    ffn: int = 14336,
    vocab: int = 128256,
    tied: bool = False,
    duplicate_tied_lm_head: bool = False,
    bad_trunk_layer: int | None = None,
    bad_trunk_in_dim: int | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], str]]]:
    cfg: dict[str, Any] = {
        "model_type": "llama",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "tie_word_embeddings": tied,
    }
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "model.embed_tokens.weight": ((vocab, hidden), "BF16"),
        "model.norm.weight": ((hidden,), "BF16"),
    }
    if not tied or duplicate_tied_lm_head:
        specs["lm_head.weight"] = ((vocab, hidden), "BF16")
    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}."
        k_in = (
            bad_trunk_in_dim
            if (bad_trunk_layer == l_idx and bad_trunk_in_dim is not None)
            else hidden
        )
        specs[f"{p}input_layernorm.weight"] = ((hidden,), "BF16")
        specs[f"{p}post_attention_layernorm.weight"] = ((hidden,), "BF16")
        specs[f"{p}self_attn.q_proj.weight"] = ((hidden, hidden), "BF16")
        specs[f"{p}self_attn.k_proj.weight"] = ((kv_dim, k_in), "BF16")
        specs[f"{p}self_attn.v_proj.weight"] = ((kv_dim, hidden), "BF16")
        specs[f"{p}self_attn.o_proj.weight"] = ((hidden, hidden), "BF16")
        specs[f"{p}mlp.gate_proj.weight"] = ((ffn, hidden), "BF16")
        specs[f"{p}mlp.up_proj.weight"] = ((ffn, hidden), "BF16")
        specs[f"{p}mlp.down_proj.weight"] = ((hidden, ffn), "BF16")
    return cfg, specs


def build_synthetic_qwen4_dir(model_dir: Path) -> Path:
    """Create a real sharded header-only Qwen4 model directory on disk (2 layers, small dims)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    d, hc, hc_lr = 256, 4, 128
    h = hc * d
    ne, inter, vocab = 64, 256, 2048
    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 2,
            "hidden_size": d,
            "vocab_size": vocab,
            "layer_types": ["linear_attention", "full_attention"],
            "ple_layer_ids": [2],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")

    sh1: dict[str, tuple[tuple[int, ...], str]] = {
        "model.language_model.embed_tokens.weight": ((vocab, d), "BF16"),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": ((h,), "BF16"),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (
            (hc_lr, h),
            "BF16",
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (
            (h, hc_lr),
            "BF16",
        ),
        "lm_head.weight": ((vocab, d), "BF16"),
    }
    sh2: dict[str, tuple[tuple[int, ...], str]] = {}
    for l_idx, lt in enumerate(("linear_attention", "full_attention")):
        dst = sh1 if l_idx == 0 else sh2
        p = f"model.language_model.layers.{l_idx}."
        for block in ("attn_hyper_connection", "mlp_hyper_connection"):
            dst[f"{p}{block}.hc_norm.weight"] = ((h,), "BF16")
            dst[f"{p}{block}.block_inject_weight.weight"] = ((hc, h), "BF16")
            dst[f"{p}{block}.input_mix_weight_down.weight"] = ((hc_lr, h), "BF16")
            dst[f"{p}{block}.input_mix_weight_up.weight"] = ((h, hc_lr), "BF16")
        if lt == "linear_attention":
            dst[f"{p}linear_attn.in_proj_qkv.weight"] = ((512, d), "BF16")
            dst[f"{p}linear_attn.in_proj_z.weight"] = ((256, d), "BF16")
            dst[f"{p}linear_attn.out_proj.weight"] = ((d, 256), "BF16")
            dst[f"{p}linear_attn.in_proj_a.weight"] = ((16, d), "BF16")
            dst[f"{p}linear_attn.in_proj_b.weight"] = ((16, d), "BF16")
            dst[f"{p}linear_attn.conv1d.weight"] = ((512, 4, 1), "BF16")
            dst[f"{p}linear_attn.A_log"] = ((16,), "BF16")
            dst[f"{p}linear_attn.dt_bias"] = ((16,), "BF16")
            dst[f"{p}linear_attn.norm.weight"] = ((128,), "BF16")
        else:
            dst[f"{p}self_attn.q_proj.weight"] = ((512, d), "BF16")
            dst[f"{p}self_attn.k_proj.weight"] = ((128, d), "BF16")
            dst[f"{p}self_attn.v_proj.weight"] = ((128, d), "BF16")
            dst[f"{p}self_attn.o_proj.weight"] = ((d, 256), "BF16")
            dst[f"{p}self_attn.q_norm.weight"] = ((128,), "BF16")
            dst[f"{p}self_attn.k_norm.weight"] = ((128,), "BF16")
            dst[f"{p}ple.key_proj.weight"] = ((h, d), "BF16")
            dst[f"{p}ple.value_proj.weight"] = ((d, d), "BF16")
            dst[f"{p}ple.norm_key.weight"] = ((h,), "BF16")
            dst[f"{p}ple.norm_query.weight"] = ((h,), "BF16")
            dst[f"{p}ple.norm_conv.weight"] = ((h,), "BF16")
            dst[f"{p}ple.conv1d.weight"] = ((h, 4, 1), "BF16")
            dst[f"{p}ple.ple_embedding.ngram_embedding.shard_0.weight"] = ((4096, 128), "BF16")
        dst[f"{p}mlp.gate.weight"] = ((ne, d), "BF16")
        dst[f"{p}mlp.shared_expert_gate.weight"] = ((1, d), "BF16")
        dst[f"{p}mlp.shared_expert.gate_proj.weight"] = ((inter, d), "BF16")
        dst[f"{p}mlp.shared_expert.up_proj.weight"] = ((inter, d), "BF16")
        dst[f"{p}mlp.shared_expert.down_proj.weight"] = ((d, inter), "BF16")
        dst[f"{p}mlp.experts.gate_up_proj"] = ((ne, 2 * inter, d), "BF16")
        dst[f"{p}mlp.experts.down_proj"] = ((ne, d, inter), "BF16")

    write_header_only_safetensors(model_dir / "model-00001-of-00002.safetensors", sh1)
    write_header_only_safetensors(model_dir / "model-00002-of-00002.safetensors", sh2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in sh1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in sh2})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return model_dir
