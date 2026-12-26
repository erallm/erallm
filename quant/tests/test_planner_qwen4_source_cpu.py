"""Source layouts in the Qwen4 BF16 distribution, including non-text assets."""

import json
from pathlib import Path

import pytest
from _gate2a_fixtures import expand_qwen4_specs, write_header_only_safetensors

from erallm_quant.planner import ModelInventory, resolve_budget
from erallm_quant.policy import QWEN4_35B_TOTAL_PARAMS


def test_multimodal_source_plans_only_text_payload(tmp_path: Path) -> None:
    raw, specs = expand_qwen4_specs()
    cfg = raw["config"]
    cfg["vision_config"] = {"model_type": "qwen4_moe_vision", "depth": 27}
    for name in specs:
        if name.endswith(".conv1d.weight"):
            specs[name] = ((8192, 1, 4), "BF16")
    text = ModelInventory.from_header_specs(cfg, specs)
    assert text.executable, text.executable_reason
    assert text.total_params == QWEN4_35B_TOTAL_PARAMS
    specs.update(
        {
            "model.visual.blocks.0.attn.proj.bias": ((1152,), "BF16"),
            "model.visual.blocks.26.mlp.linear_fc2.weight": ((1152, 4304), "BF16"),
            "model.visual.patch_embed.proj.weight": ((1152, 3, 2, 16, 16), "BF16"),
            "model.visual.merger.norm.weight": ((1152,), "BF16"),
            "model.visual.pos_embed.weight": ((2304, 1152), "BF16"),
        }
    )
    inv = ModelInventory.from_header_specs(cfg, specs)
    assert inv == text
    assert resolve_budget(inv, "3.3") == resolve_budget(text, "3.3")
    with pytest.raises(ValueError, match="unclassified"):
        ModelInventory.from_header_specs({**cfg, "vision_config": {}}, specs)
    for name in (
        "model.visual.bad.weight",
        "model.visual.blocks.27.norm1.bias",
        "model.language_model.visual.merger.norm.weight",
    ):
        with pytest.raises(ValueError, match="unclassified"):
            ModelInventory.from_header_specs(cfg, {**specs, name: ((1152,), "BF16")})
    key = "model.language_model.layers.1.ple.conv1d.weight"
    for bad in (((8192, 2, 2), "BF16"), ((8192, 1, 4), "F16")):
        assert not ModelInventory.from_header_specs(cfg, {**specs, key: bad}).executable


def test_inventory_counts_selected_tokenizer_assets_once(tmp_path: Path) -> None:
    raw, specs = expand_qwen4_specs()
    model = tmp_path / "model"
    compat = model / "tokenizer-compat"
    compat.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps(raw["config"]))
    write_header_only_safetensors(model / "model.safetensors", specs)
    (model / "tokenizer_config.json").write_bytes(b"root-config")
    (model / "special_tokens_map.json").write_bytes(b"root-special")
    (model / "tiktoken.model").write_bytes(b"raw")
    (model / "README.md").write_bytes(b"not exported")
    (compat / "tokenizer_config.json").write_bytes(b"hf")
    (compat / "tiktoken.model").write_bytes(b"unused")
    # Without tokenizer.json, tiktoken.model triggers the synthesized tokenizer.json reserve,
    # and root special_tokens_map.json is included when absent from tokenizer-compat/.
    assert ModelInventory.from_model_dir(model).asset_bytes == (
        len(b"raw") + len(b"hf") + len(b"root-special") + 6 * len(b"raw") + 4096
    )
    # Once tokenizer.json and special_tokens_map.json exist in tokenizer-compat/,
    # exact compat files take precedence and no synthesis reserve is added.
    (compat / "tokenizer.json").write_bytes(b"tokenizer")
    (compat / "special_tokens_map.json").write_bytes(b"stm")
    assert ModelInventory.from_model_dir(model).asset_bytes == len(b"rawtokenizerhfstm")
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    (compat / "chat_template.jinja").symlink_to(outside)
    with pytest.raises(ValueError, match="outside site allowed_read_roots"):
        ModelInventory.from_model_dir(model)


def test_synthesized_tokenizer_json_reserve_covers_real_export_bytes(tmp_path: Path) -> None:
    """The 6x+4096 reserve in `_sum_asset_file_bytes` must cover real `synthesize_tokenizer_json_pure_python` output."""
    import base64

    from erallm_quant.export.tokenizer_cfg import synthesize_tokenizer_json_pure_python
    from erallm_quant.planner._safetensors_hdr import (
        _SYNTH_TOKENIZER_JSON_MULTIPLIER,
        _SYNTH_TOKENIZER_JSON_OVERHEAD_BYTES,
        _sum_asset_file_bytes,
    )

    # Build a valid synthetic tiktoken.model with all 256 raw bytes + ASCII/UTF-8 BPE merges.
    lines: list[str] = []
    for b in range(256):
        lines.append(f"{base64.b64encode(bytes([b])).decode('ascii')} {b}")
    rank = 256
    for tok in (
        b"he",
        b"ll",
        b"lo",
        b"hello",
        b" world",
        b"the",
        b"ing",
        b"tion",
        "中文".encode(),
        "测试".encode(),
        "中文测试".encode(),
        b"\x00\x01\xfe\xff",
    ):
        lines.append(f"{base64.b64encode(tok).decode('ascii')} {rank}")
        rank += 1

    model_dir = tmp_path / "synth_tiktoken_model"
    model_dir.mkdir()
    tiktoken_path = model_dir / "tiktoken.model"
    tiktoken_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tok_cfg = {
        "model_max_length": 32768,
        "added_tokens_decoder": {
            str(rank): {
                "content": "<|endoftext|>",
                "special": True,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            }
        },
    }
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    reserved_total = _sum_asset_file_bytes(model_dir, (tmp_path,))
    tiktoken_bytes = tiktoken_path.stat().st_size
    tok_cfg_bytes = (model_dir / "tokenizer_config.json").stat().st_size
    reserved_synth = reserved_total - tiktoken_bytes - tok_cfg_bytes
    assert reserved_synth == (
        _SYNTH_TOKENIZER_JSON_MULTIPLIER * tiktoken_bytes + _SYNTH_TOKENIZER_JSON_OVERHEAD_BYTES
    )

    out_tok = tmp_path / "out_tokenizer.json"
    synthesize_tokenizer_json_pure_python(
        tiktoken_path,
        model_dir / "tokenizer_config.json",
        out_tok,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(tmp_path,),
    )
    actual_bytes = out_tok.stat().st_size
    assert actual_bytes > 0
    assert actual_bytes <= reserved_synth, (
        f"synthesized tokenizer.json ({actual_bytes} B) exceeded conservative reserve ({reserved_synth} B)"
    )
