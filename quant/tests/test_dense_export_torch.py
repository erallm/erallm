"""CPU torch synthetic tests for `dense` (Stage A, Stage B, `run_export_inprocess`) and Stage C PLE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_helpers import (
    FastSyntheticTileQuantizer,
    bf16_u16,
    make_fast_quants_dict,
    tiny_model_cfg,
    write_synthetic_bf16_model,
)

from erallm_format import open_checkpoint
from erallm_quant import capture, dense, driver, export, trellis
from erallm_quant._deps import require_torch
from erallm_quant.config import BudgetConfig, SiteProfile, parse_config, resolve_template

pytestmark = pytest.mark.torch


def _make_256_cfg() -> dict[str, Any]:
    cfg = tiny_model_cfg(
        num_layers=2,
        hidden_size=256,
        moe_inter=128,
        shared_inter=128,
        num_experts=32,
        vocab_size=128,
        ple_layer_ids=[],
    )
    cfg["model_type"] = capture.TEXT_MODEL_TYPE
    cfg["hc_count"] = 4
    cfg["hc_lowrank"] = 64
    cfg["linear_num_key_heads"] = 2
    cfg["linear_num_value_heads"] = 2
    cfg["linear_key_head_dim"] = 64
    cfg["linear_value_head_dim"] = 64
    cfg["num_attention_heads"] = 2
    cfg["num_key_value_heads"] = 2
    cfg["head_dim"] = 64
    cfg["indexer_n_heads"] = 1
    cfg["indexer_kv_heads"] = 1
    cfg["indexer_head_dim"] = 64
    cfg["ple_embed_dim"] = 2048
    return cfg


def _build_fast_stq_qz(
    rate_n: int, torch_mod: Any, device: Any, viterbi_backend: str = "auto", **_: Any
) -> Any:
    return FastSyntheticTileQuantizer(int(rate_n), torch_mod.device(device))


def _write_minimal_tokenizer_files(model_dir: Path) -> None:
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 125, "content": "<|im_start|>", "special": True},
            {"id": 126, "content": "<|im_end|>", "special": True},
            {"id": 127, "content": "<|endoftext|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2},
            "merges": ["a b"],
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TestTok"}), encoding="utf-8"
    )


def _write_fake_ple_bin(path: Path, n_rows: int = 16) -> Path:
    rng = np.random.default_rng(99)
    n_heads = 16
    code_bits = 512
    code_bytes = code_bits // 8
    mult, mask = trellis.trellis_w15_pair_strict(64)
    pairs = np.tile(np.array([mult, mask], dtype="<u4"), (n_heads, 1))
    mu_fp8 = np.zeros((n_heads, 128), dtype=np.uint8)
    mu_sc = np.zeros((n_heads,), dtype=np.float32)
    sc_lo = np.full((n_heads,), -4.0, dtype=np.float32)
    sc_st = np.full((n_heads,), 0.02, dtype=np.float32)
    hdr = export.pack_ple_bin_header(
        code_bits=code_bits,
        total_rows=n_rows,
        uniform_f=4,
        trellis_pairs_16=pairs,
        mu_fp8_u8=mu_fp8,
        mu_scale_f32=mu_sc,
        scale_lo_f32=sc_lo,
        scale_step_f32=sc_st,
    )
    codes = rng.integers(0, 256, size=(n_rows, code_bytes), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(n_rows,), dtype=np.uint8)
    path.write_bytes(hdr + codes.tobytes() + scales.tobytes())
    return path


def test_dense_affine_gptq_and_stq_quant_ops_cpu() -> None:
    torch = require_torch()
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(71)
    w = torch.randn((128, 128), generator=g, dtype=torch.float32) * 0.1
    w_u16 = bf16_u16(w)
    A = torch.randn((128, 128), generator=g, dtype=torch.float64)
    H = (A @ A.T) / 128.0 + 0.05 * torch.eye(128, dtype=torch.float64)

    pack = dense.pack_affine_gptq_bf16_u16(
        w_u16, H, bits=8, group_size=64, torch_mod=torch, device=dev
    )
    assert pack["weight"].dtype == np.uint32 and pack["weight"].shape == (128, 32)
    assert pack["scales"].shape == (128, 2) and pack["biases"].shape == (128, 2)

    qz = FastSyntheticTileQuantizer(96, dev)
    stq = dense.quantize_matrix_stq_trellis(
        w_u16, "test.weight", qz, torch, dev, H_orig=H, gscale_tiles=8, polish_scales=True
    )
    assert stq["trellis"].shape == (8, 8, 96) and stq["trellis"].dtype == np.uint16
    assert stq["suh"].shape == (128,) and stq["svh"].shape == (128,)


def test_stage_a_stage_b_and_run_export_native_v1_cpu(tmp_path: Path) -> None:
    require_torch()
    cfg_m = _make_256_cfg()
    bf16_dir = write_synthetic_bf16_model(tmp_path / "bf16", cfg_m, seed=300)
    _write_minimal_tokenizer_files(bf16_dir)
    infra_dir = tmp_path / "infra"
    infra_dir.mkdir()
    cand_root = tmp_path / "cand"
    cache_root = tmp_path / "cache"
    lock_path = tmp_path / "export.lock"
    cand_root.mkdir()
    cache_root.mkdir()
    ple_bin = _write_fake_ple_bin(infra_dir / "fake_ple.bin")

    # Produce valid 2-layer expert codes + marks via driver.run_experts
    site = SiteProfile(
        vars=(),
        allowed_read_roots=(str(tmp_path),),
        allowed_write_roots=(str(tmp_path),),
        allowed_cache_roots=(str(cache_root),),
    )
    raw_cfg: dict[str, Any] = {
        "schema_version": 1,
        "name": "synth_export_arm",
        "parity_scope": "synthetic_export",
        "bf16_dir": str(bf16_dir),
        "infra_dir": str(infra_dir),
        "n_layers": 40,
        "impl": "ref",
        "device": "cpu",
        "no_lock": True,
        "out_dir": None,
        "calib": {
            "public_kld_npz": None,
            "expert_calib_seqs": 2,
            "dense_calib_seqs": 0,
            "window_len": 512,
        },
        "experts": {
            "pair_grid": "grid_5pair_gu4to5_dn4to6",
            "units_per_layer": 416,
            "units_by_layer": None,
            "units_by_layer_json": None,
            "max_groups": 8,
            "lam_ood": 0.25,
            "h_in_mode": "shg",
            "loost_cold_thresh": 128,
            "fisher_dir": None,
            "yaqa_fisher": False,
            "safe_yaqa": False,
            "cs_svh": False,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "polish_scales": False,
            "polish_lam_u": 0.1,
            "polish_lam_v": 0.01,
            "chain_quant_gu": True,
            "sequential_quant_path": False,
            "base_ckpt": None,
            "override_stage_b_dir": None,
            "comp_alpha_max": 0.0,
        },
        "allocation": {
            "mode": "inline",
            "cost": {
                "cost_mode": "orig",
                "gamma": 0.0,
                "lam_rob": 0.0,
                "pen2": 1.0,
                "n_floor": 16.0,
                "winsor_q": None,
            },
            "pool_mask": True,
            "source": None,
        },
        "dense": {
            "stage_a_dir": str(infra_dir / "stage_a"),
            "expert_arm": "exp_4p00_mckp",
            "ple_arm": "u_4p10_f4",
            "embed_bits": 8,
            "mtp_expert_bpw": 4.0,
            "expert_max_k": 6,
            "dense_fisher_npz": None,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "sequential_quant_path": False,
            "ple_bin_path": str(ple_bin),
            "affine_gptq": False,
            "polish_scales": False,
            "no_assemble": False,
        },
        "budget": {
            "max_total_gib": 2.0,
            "max_active_non_ple_gib": 2.0,
            "max_groups_per_layer": 8,
            "min_calib_seqs": 0,
        },
        "launch": {
            "lock_path": str(lock_path),
            "candidate_root": str(cand_root),
            "env": {
                "TRITON_CACHE_DIR": str(cache_root / "_triton"),
                "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "_inductor"),
                "TORCH_EXTENSIONS_DIR": str(cache_root / "_torch_ext"),
                "FAST_VITERBI_CACHE": str(cache_root / "_fast_viterbi"),
                "CUDA_CACHE_PATH": str(cache_root / "_cuda_cache"),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "W3_FAST_LDL_FP32": "1",
                "W3_FAST_SY_FINAL_FP32": "1",
                "W3_FAST_POLISH_REFINE": "1",
                "W3_FAST_NO_FWHT_EXT": "0",
                "W3_FAST_QP_NO_EXT": "0",
                "W3_FAST_PROF": "0",
            },
        },
    }
    rc = parse_config(resolve_template(raw_cfg, site.vars_dict()), site=site)

    toks = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]], dtype=np.int64)
    offs = {"code": (0, 8), "multilingual": (8, 16)}
    cal_ov = (toks, offs, {"total_seqs": 2, "window_len": 8, "zero_leakage_verified": True})

    def _fake_build_quants(d: Any, **kw: Any) -> dict[int, Any]:
        return make_fast_quants_dict(tuple(int(r) for r in kw.get("rates", trellis.RATES_ALL)), d)

    w3_dir = cand_root / "wave3_out"
    with mock.patch.object(trellis, "build_quants_w15_wave1", side_effect=_fake_build_quants):
        driver.run_experts(
            rc,
            out_dir=w3_dir,
            calib_override=cal_ov,
            validate_35b_geometry=False,
            viterbi_backend="eager",
            ood_per_dom=4,
            run_cuda_gate0=False,
        )

    # Native v1 export: writes manifest.json, shards, ple_table.bin, tokenizer (no legacy files)
    out_manifest = cand_root / "ckpt_manifest"
    job_manifest = cand_root / "job_manifest"
    budget = BudgetConfig(
        max_total_gib=2.0, max_active_non_ple_gib=2.0, max_groups_per_layer=8, min_calib_seqs=0
    )
    with mock.patch.object(
        dense.stage_b, "build_stq_tile_quantizer", side_effect=_build_fast_stq_qz
    ):
        rep_def = dense.run_export_inprocess(
            bf16_dir=bf16_dir,
            infra_dir=infra_dir,
            wave3_experts_dir=w3_dir,
            job_dir=job_manifest,
            out_dir=out_manifest,
            expert_arm=rc.name,
            ple_arm="u_4p10_f4",
            calib_seqs=0,
            reuse_ple_bin=ple_bin,
            budget=budget,
            device="cpu",
            viterbi_backend="eager",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(tmp_path,),
        )

    assert rep_def["mode"] == "export"
    assert rep_def["stage_d"]["verdict"] == "PASS"
    assert (out_manifest / "manifest.json").is_file()
    assert (out_manifest / "ple_table.bin").is_file()
    assert (out_manifest / "tokenizer.json").is_file()
    assert (job_manifest / "export_report.json").is_file()
    assert not (out_manifest / "config.json").exists()
    assert not (out_manifest / "model.safetensors.index.json").exists()
    opened = open_checkpoint(out_manifest)
    assert opened.format == "erallm-checkpoint"
    assert opened.format_version == 1
    assert set(opened.codecs.keys()) == {"trellis-w15", "affine", "raw"}
    assert "ple" in opened.aux_containers
    assert opened.aux_containers["ple"].file == "ple_table.bin"
    assert len(opened.tensors) > 0
    assert any(t.groups is not None for t in opened.tensors.values())
    assert any(t.codec == "affine" for t in opened.tensors.values())
    assert any(t.codec == "raw" for t in opened.tensors.values())
    ver = export.verify_exported_checkpoint(out_manifest, allowed_read_roots=(tmp_path,))
    assert ver["verdict"] == "PASS"

    # Refuses overwrite without force=True
    with pytest.raises(FileExistsError, match="force=True"):
        dense.run_export_inprocess(
            bf16_dir=bf16_dir,
            infra_dir=infra_dir,
            wave3_experts_dir=w3_dir,
            job_dir=job_manifest,
            out_dir=out_manifest,
            expert_arm=rc.name,
            ple_arm="u_4p10_f4",
            calib_seqs=0,
            reuse_ple_bin=ple_bin,
            force=False,
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(tmp_path,),
        )


def test_stage_c_ple_streaming_synthetic_cpu(tmp_path: Path) -> None:
    torch = require_torch()
    rng = np.random.default_rng(81)
    md = tmp_path / "ple_src"
    md.mkdir()
    tc = _make_256_cfg()
    tc["ple_layer_ids"] = [2]
    tc["ngram_size"] = 3
    tc["heads_per_ngram"] = 8
    tc["ngram_vocab_size_base"] = 32
    tc["make_ngram_vocab_size_divisible_by"] = 16
    tc["split_ngram_parts"] = 2
    tc["ple_embed_dim"] = 2048
    ple_c = capture.derive_ple_constants(
        vocab_size=128,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=32,
        make_divisible_by=16,
        split_ngram_parts=2,
        seed=1234,
    )
    shard_rows = int(ple_c["shard_rows"])
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    for sid in range(2):
        key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sid}.weight"
        arr = bf16_u16(
            torch.from_numpy(rng.normal(0.0, 0.1, size=(shard_rows, 128)).astype(np.float32))
        )
        tensors[key] = (arr, "BF16")
    capture.write_safetensors_file(
        md / "model-00001-of-00001.safetensors", tensors, allowed_write_roots=(tmp_path,)
    )
    (md / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}
        ),
        encoding="utf-8",
    )
    (md / "config.json").write_text(
        json.dumps({"model_type": tc["model_type"], "text_config": tc}), encoding="utf-8"
    )

    # Fast synthetic 128-dim engine producing valid L=15 tail-biting states
    class _FastPleEngine:
        def encode_states(self, y: np.ndarray, lut: np.ndarray, fresh: np.ndarray) -> np.ndarray:
            n_r = int(y.shape[0])
            st = np.zeros((n_r, 128), dtype=np.int64)
            mask = (1 << 15) - 1
            cur = np.zeros((n_r,), dtype=np.int64)
            fr = np.asarray(fresh, dtype=np.int64)
            for t in range(128):
                f = int(fr[t])
                cur = ((cur << f) | (1 if t % 2 == 0 else 0)) & mask
                st[:, t] = cur
            # Second pass to satisfy exact circular tail-biting boundary
            for t in range(128):
                f = int(fr[t])
                cur = ((cur << f) | (1 if t % 2 == 0 else 0)) & mask
                st[:, t] = cur
            return st

    out_ple = tmp_path / "ple_out"
    res = export.export_streaming_ple_shards(
        md,
        out_ple,
        "u_4p10_f4",
        _FastPleEngine(),  # type: ignore[arg-type]
        fit_rows_per_head=4,
        seed=2026,
        g_scales_override=(1.0,),
        chunk_rows=32,
        spotcheck_rows=4,
        validate_35b_geometry=False,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(tmp_path,),
    )
    assert res["post_export_spotcheck_pass"] is True
    bin_p = out_ple / "ple_table_ours_unif_4p10.bin"
    assert bin_p.is_file()
    parsed = export.parse_and_verify_q4ples1_bin(bin_p, allowed_read_roots=(tmp_path,))
    assert parsed["n_heads"] == 16
    assert parsed["code_bits"] == 512
