"""CPU torch regression tests for PLE EOS reload, verified PLE aux loading, topology guards, and export report paths."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from _synth_experts_world import build_experts_2layer_world
from _synth_export_world import (
    FastViterbi128Stub,
    build_export_2layer_world,
    build_fast_stq_qz,
)

import erallm_format
from erallm_quant import calib, capture, dense, export, seq
from erallm_quant._deps import require_torch
from erallm_quant.dense import export_runner as dense_export_runner
from erallm_quant.dense import stage_b as dense_stage_b
from erallm_quant.export import ple_export

pytestmark = pytest.mark.torch


def _collect_all_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_collect_all_strings(v, sub))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_collect_all_strings(v, f"{prefix}[{i}]"))
    return out


def test_ple_eos_distinct_from_gen_eos_roundtrip_and_missing_fail_closed(tmp_path: Path) -> None:
    """Item 1: text_eos=248044 vs gen_eos=[248046, 248044] preserves PLE indices on reload and fails closed if missing."""
    torch = require_torch()
    dev = torch.device("cpu")
    text_eos = 248044
    gen_eos = [248046, 248044]

    # 1. Confirm the 35B PLE index drift magnitude on [[1, 2, 3]]: 23 of 48 entries move if 248046 replaces 248044.
    ple_35b = capture.derive_ple_constants()
    probe = np.array([[1, 2, 3]], dtype=np.int64)
    idx_text_35b = capture.compute_ple_row_indices(
        probe,
        ple_35b["layer_multipliers"],
        ple_35b["ngram_heads_vocab_sizes"],
        ple_35b["ngram_heads_offsets"],
        eos_token_id=text_eos,
    )
    idx_gen0_35b = capture.compute_ple_row_indices(
        probe,
        ple_35b["layer_multipliers"],
        ple_35b["ngram_heads_vocab_sizes"],
        ple_35b["ngram_heads_offsets"],
        eos_token_id=gen_eos[0],
    )
    assert int(np.sum(idx_text_35b != idx_gen0_35b)) == 24

    # 2. Full synthetic 2-layer export with text_config.eos_token_id=248044 and generation_config=[248046, 248044].
    fx = build_export_2layer_world(tmp_path, seed=20261501)
    bf16_dir = fx["bf16_dir"]
    src_cfg = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
    # Omit top-level eos_token_id so resolve_eos_token_ids must prefer generation_config.json over text_config.
    src_cfg.pop("eos_token_id", None)
    src_cfg["text_config"]["eos_token_id"] = text_eos
    (bf16_dir / "config.json").write_text(json.dumps(src_cfg, indent=2), encoding="utf-8")
    (bf16_dir / "generation_config.json").write_text(
        json.dumps(
            {"bos_token_id": text_eos, "eos_token_id": gen_eos, "pad_token_id": text_eos},
            indent=2,
        ),
        encoding="utf-8",
    )

    cand = tmp_path / "cand"
    cand.mkdir()
    out_dir = cand / "ckpt_distinct_eos"
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    with (
        mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
        mock.patch.object(dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz),
    ):
        dense.run_export_inprocess(
            bf16_dir=bf16_dir,
            infra_dir=fx["infra_dir"],
            wave3_experts_dir=fx["wave3_dir"],
            job_dir=cand / "job_eos",
            out_dir=out_dir,
            expert_arm=fx["expert_arm"],
            ple_arm=fx["ple_arm"],
            calib_seqs=168,
            dense_fisher_npz=fx["fisher_npz"],
            cs_mode="block128",
            cs_eps=0.015,
            sequential_quant_path=True,
            affine_gptq=True,
            polish_scales=False,
            public_kld_npz=fx["pub_npz"],
            reuse_ple_bin=fx["ple_bin"],
            device="cpu",
            validate_35b_geometry=False,
            allowed_read_roots=(tmp_path,),
            allowed_write_roots=(cand,),
        )

    man = erallm_format.open_checkpoint(out_dir)
    assert man.eos_token_ids == tuple(gen_eos)
    assert man.architecture.topology.get("ple_eos_token_id") == text_eos

    # Compare PLE row indices computed from source text_config vs reloaded manifest in init_seq_state.
    tc_src = src_cfg["text_config"]
    ple_c = capture.derive_ple_constants(
        vocab_size=int(tc_src["vocab_size"]),
        ngram_size=int(tc_src["ngram_size"]),
        heads_per_ngram=int(tc_src["heads_per_ngram"]),
        ngram_vocab_size_base=int(tc_src["ngram_vocab_size_base"]),
        make_divisible_by=int(tc_src["make_ngram_vocab_size_divisible_by"]),
        split_ngram_parts=int(tc_src["split_ngram_parts"]),
        seed=int(tc_src["seed"]),
    )
    expected_r_idx = capture.compute_ple_row_indices(
        probe,
        ple_c["layer_multipliers"],
        ple_c["ngram_heads_vocab_sizes"],
        ple_c["ngram_heads_offsets"],
        eos_token_id=text_eos,
        ngram_size=int(tc_src["ngram_size"]),
        heads_per_ngram=int(tc_src["heads_per_ngram"]),
    )
    wrong_r_idx = capture.compute_ple_row_indices(
        probe,
        ple_c["layer_multipliers"],
        ple_c["ngram_heads_vocab_sizes"],
        ple_c["ngram_heads_offsets"],
        eos_token_id=gen_eos[0],
        ngram_size=int(tc_src["ngram_size"]),
        heads_per_ngram=int(tc_src["heads_per_ngram"]),
    )
    assert not np.array_equal(expected_r_idx, wrong_r_idx)

    seen_r_idx: list[np.ndarray] = []
    orig_compute_ple = capture.compute_ple_row_indices

    def _spy_ple(*args: Any, **kwargs: Any) -> np.ndarray:
        res = orig_compute_ple(*args, **kwargs)
        seen_r_idx.append(res.copy())
        return res

    with mock.patch.object(capture, "compute_ple_row_indices", side_effect=_spy_ple):
        st = seq.init_seq_state(
            out_dir,
            probe,
            torch_mod=torch,
            device=dev,
            allowed_read_roots=(tmp_path,),
        )
    try:
        assert len(seen_r_idx) == 1
        assert np.array_equal(seen_r_idx[0], expected_r_idx)
        assert st.ple_q is not None
        # Also verify decoded ple_q matches direct lookup with text_eos and differs from gen_eos[0].
        ple_tbl = seq.Q4Ples1Table(
            out_dir / "ple_table.bin",
            torch_mod=torch,
            head_sizes=ple_c["ngram_heads_vocab_sizes"].tolist(),
            head_offsets=ple_c["ngram_heads_offsets"].tolist(),
            allowed_read_roots=(tmp_path,),
        )
        try:
            ref_ple = np.empty_like(st.ple_q)
            bad_ple = np.empty_like(st.ple_q)
            n_heads = len(ple_c["ngram_heads_offsets"])
            row_dim = int(tc_src["ple_embed_dim"]) // n_heads
            for hj in range(n_heads):
                off = int(ple_c["ngram_heads_offsets"][hj])
                ref_ple[:, :, hj * row_dim : (hj + 1) * row_dim] = ple_tbl.lookup_head(
                    hj, (expected_r_idx[:, :, hj] - off).reshape(-1)
                ).reshape(1, 3, row_dim)
                bad_ple[:, :, hj * row_dim : (hj + 1) * row_dim] = ple_tbl.lookup_head(
                    hj, (wrong_r_idx[:, :, hj] - off).reshape(-1)
                ).reshape(1, 3, row_dim)
            assert np.array_equal(st.ple_q, ref_ple)
            assert not np.array_equal(st.ple_q, bad_ple)
        finally:
            ple_tbl.close()
    finally:
        st.close()

    # 3. Missing or invalid ple_eos_token_id when PLE is present must fail closed (never guess eos_token_ids[0]).
    man_raw = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for tag, mut_val in (
        ("missing", None),
        ("bool_true", True),
        ("neg", -1),
        ("overflow", 2**32),
        ("str", "248044"),
    ):
        bad_dir = cand / f"ckpt_bad_ple_eos_{tag}"
        shutil.copytree(out_dir, bad_dir)
        m_bad = copy.deepcopy(man_raw)
        if mut_val is None:
            m_bad["architecture"]["topology"].pop("ple_eos_token_id", None)
        else:
            m_bad["architecture"]["topology"]["ple_eos_token_id"] = mut_val
        (bad_dir / "manifest.json").write_text(json.dumps(m_bad, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="ple_eos_token_id"):
            seq.init_seq_state(
                bad_dir,
                probe,
                torch_mod=torch,
                device=dev,
                allowed_read_roots=(tmp_path,),
            )


def test_init_seq_state_requires_verified_ple_aux_container_and_sha256(tmp_path: Path) -> None:
    """Item 2: init_seq_state fails closed if aux_containers['ple'] is missing, lacks sha256, or mismatches disk."""
    torch = require_torch()
    dev = torch.device("cpu")
    world = build_experts_2layer_world(tmp_path / "w_item2", seed=20261502)
    base_ckpt = world["base_ckpt"]
    seqs = world["seqs"][:1, :4]

    # Baseline valid load passes.
    st_ok = seq.init_seq_state(
        base_ckpt, seqs, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
    )
    st_ok.close()

    orig_man = json.loads((base_ckpt / "manifest.json").read_text(encoding="utf-8"))

    # Case 1: remove aux_containers["ple"] while leaving ple_table.bin on disk -> must fail closed.
    d_no_aux = tmp_path / "ckpt_no_ple_aux"
    shutil.copytree(base_ckpt, d_no_aux)
    m1 = copy.deepcopy(orig_man)
    m1["aux_containers"].pop("ple", None)
    (d_no_aux / "manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
    assert (d_no_aux / "ple_table.bin").is_file()
    with pytest.raises(ValueError, match="ple"):
        seq.init_seq_state(
            d_no_aux, seqs, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
        )

    # Case 2: remove sha256 from aux_containers["ple"] -> must fail closed.
    d_no_sha = tmp_path / "ckpt_no_ple_sha"
    shutil.copytree(base_ckpt, d_no_sha)
    m2 = copy.deepcopy(orig_man)
    m2["aux_containers"]["ple"].pop("sha256", None)
    (d_no_sha / "manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        seq.init_seq_state(
            d_no_sha, seqs, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
        )

    # Case 3: flip 1 byte in ple_table.bin with intact manifest sha256 -> must fail closed.
    d_corrupt = tmp_path / "ckpt_corrupt_ple"
    shutil.copytree(base_ckpt, d_corrupt)
    raw_ple = bytearray((d_corrupt / "ple_table.bin").read_bytes())
    raw_ple[-1] ^= 0xFF
    (d_corrupt / "ple_table.bin").write_bytes(bytes(raw_ple))
    with pytest.raises(ValueError, match="sha256"):
        seq.init_seq_state(
            d_corrupt, seqs, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
        )


def test_init_seq_state_rejects_every_missing_required_topology_key(tmp_path: Path) -> None:
    """Item 3 (seq/state.py): removing any required topology key fails closed in init_seq_state."""
    torch = require_torch()
    dev = torch.device("cpu")
    world = build_experts_2layer_world(tmp_path / "w_item3", seed=20261503)
    base_ckpt = world["base_ckpt"]
    seqs = world["seqs"][:1, :4]

    orig_man = json.loads((base_ckpt / "manifest.json").read_text(encoding="utf-8"))
    mut_dir = tmp_path / "ckpt_seq_mut"
    shutil.copytree(base_ckpt, mut_dir)

    req_keys = sorted(
        set(getattr(capture, "REQUIRED_TOPOLOGY_KEYS", ("rms_norm_eps", "hc_count", "vocab_size")))
        | set(getattr(capture, "REQUIRED_PLE_TOPOLOGY_KEYS", ("ngram_vocab_size_base",)))
        | {"ple_eos_token_id"}
    )
    for key in req_keys:
        m = copy.deepcopy(orig_man)
        if key not in m["architecture"]["topology"]:
            raise AssertionError(f"baseline missing {key!r}")
        del m["architecture"]["topology"][key]
        (mut_dir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            seq.init_seq_state(
                mut_dir, seqs, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
            )
    assert hasattr(capture, "REQUIRED_TOPOLOGY_KEYS")


def test_reload_all_manifest_fields_distinct_values_roundtrip(tmp_path: Path) -> None:
    """Item 1 audit: every reloaded manifest field with distinct non-default values matches source config."""
    torch = require_torch()
    dev = torch.device("cpu")
    world = build_experts_2layer_world(tmp_path / "w_audit", seed=20261504)
    base_ckpt = world["base_ckpt"]
    tc_distinct = copy.deepcopy(world["tc"])
    # Distinct non-default values across every field that can diverge from defaults or top-level config.
    tc_distinct["rms_norm_eps"] = 3.5e-5
    tc_distinct["norm_topk_prob"] = False
    tc_distinct["output_gate_type"] = "silu"
    tc_distinct["indexer_budget"] = 512
    tc_distinct["rope_parameters"] = {
        "rope_type": "linear",
        "rope_theta": 500_000.0,
        "partial_rotary_factor": 0.5,
    }
    tc_distinct["seed"] = 777
    tc_distinct["eos_token_id"] = 248044

    # Recompute PLE table sized for seed=777 (same primes, distinct multipliers -> distinct PLE indices).
    ple_c_777 = capture.derive_ple_constants(
        vocab_size=int(tc_distinct["vocab_size"]),
        ngram_size=int(tc_distinct["ngram_size"]),
        heads_per_ngram=int(tc_distinct["heads_per_ngram"]),
        ngram_vocab_size_base=int(tc_distinct["ngram_vocab_size_base"]),
        make_divisible_by=int(tc_distinct["make_ngram_vocab_size_divisible_by"]),
        split_ngram_parts=int(tc_distinct["split_ngram_parts"]),
        seed=777,
    )
    ple_c_default = capture.derive_ple_constants(
        vocab_size=int(tc_distinct["vocab_size"]),
        ngram_size=int(tc_distinct["ngram_size"]),
        heads_per_ngram=int(tc_distinct["heads_per_ngram"]),
        ngram_vocab_size_base=int(tc_distinct["ngram_vocab_size_base"]),
        make_divisible_by=int(tc_distinct["make_ngram_vocab_size_divisible_by"]),
        split_ngram_parts=int(tc_distinct["split_ngram_parts"]),
        seed=capture.PLE_SEED,
    )
    assert not np.array_equal(ple_c_777["layer_multipliers"], ple_c_default["layer_multipliers"])

    # Conflicting top-level src_cfg fields must NOT override text_config topology fields.
    src_cfg = {
        "model_type": capture.MODEL_TYPE,
        "eos_token_id": [248046, 248044],
        "rms_norm_eps": 9.9e-4,
        "vocab_size": 99999,
        "seed": 9999,
        "text_config": tc_distinct,
    }
    topo = export.build_architecture_topology(tc_distinct, src_cfg=src_cfg)
    eos_ids = export.resolve_eos_token_ids(src_cfg)
    assert eos_ids == (248046, 248044)
    # Repack embed_tokens as 4-bit (gs=64) and in_proj_a as 8-bit (gs=128) to exercise non-default q_quant reload.
    shard_p = base_ckpt / "model-00001-of-00001.safetensors"
    shard_raw = export.read_all_tensors_raw(shard_p, allowed_read_roots=(tmp_path,))
    rng_q = np.random.default_rng(20261505)
    emb_bf16 = capture.f32_to_bf16_u16(
        rng_q.normal(
            0.0, 0.1, size=(int(tc_distinct["vocab_size"]), int(tc_distinct["hidden_size"]))
        ).astype(np.float32)
    )
    emb_4b = export.pack_affine_bf16_u16(emb_bf16, bits=4, group_size=64)
    shard_raw["language_model.model.embed_tokens.weight"] = export.tensor_entry(
        emb_4b["weight"], "U32"
    )
    shard_raw["language_model.model.embed_tokens.scales"] = export.tensor_entry(
        emb_4b["scales"], "BF16"
    )
    shard_raw["language_model.model.embed_tokens.biases"] = export.tensor_entry(
        emb_4b["biases"], "BF16"
    )
    ina_bf16 = capture.f32_to_bf16_u16(
        rng_q.normal(
            0.0,
            0.05,
            size=(int(tc_distinct["linear_num_value_heads"]), int(tc_distinct["hidden_size"])),
        ).astype(np.float32)
    )
    ina_g128 = export.pack_affine_bf16_u16(ina_bf16, bits=8, group_size=128)
    shard_raw["language_model.model.layers.0.linear_attn.in_proj_a.weight"] = export.tensor_entry(
        ina_g128["weight"], "U32"
    )
    shard_raw["language_model.model.layers.0.linear_attn.in_proj_a.scales"] = export.tensor_entry(
        ina_g128["scales"], "BF16"
    )
    shard_raw["language_model.model.layers.0.linear_attn.in_proj_a.biases"] = export.tensor_entry(
        ina_g128["biases"], "BF16"
    )
    export.write_safetensors_atomic(shard_p, shard_raw, allowed_write_roots=(tmp_path,))

    export.write_and_validate_checkpoint_manifest(
        base_ckpt,
        architecture_id=capture.MODEL_TYPE,
        num_layers=int(tc_distinct["num_hidden_layers"]),
        hidden_size=int(tc_distinct["hidden_size"]),
        eos_token_ids=eos_ids,
        topology=topo,
        affine_specs={
            "language_model.model.embed_tokens": (4, 64),
            "language_model.model.layers.0.linear_attn.in_proj_a": (8, 128),
        },
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(tmp_path,),
        allowed_write_roots=(tmp_path,),
    )

    probe = np.array([[1, 2, 3, 4]], dtype=np.int64)
    st = seq.init_seq_state(
        base_ckpt, probe, torch_mod=torch, device=dev, allowed_read_roots=(tmp_path,)
    )
    try:
        assert st.q_quant["language_model.model.embed_tokens"] == {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
        }
        assert st.q_quant["language_model.model.layers.0.linear_attn.in_proj_a"] == {
            "bits": 8,
            "group_size": 128,
            "mode": "affine",
        }
        assert st.q_cfg["num_hidden_layers"] == int(tc_distinct["num_hidden_layers"])
        assert st.q_cfg["hidden_size"] == int(tc_distinct["hidden_size"])
        assert st.q_cfg["hc_count"] == int(tc_distinct["hc_count"])
        assert st.q_cfg["hc_lowrank"] == int(tc_distinct["hc_lowrank"])
        assert st.q_cfg["layer_types"] == list(tc_distinct["layer_types"])
        assert st.q_cfg["num_experts"] == int(tc_distinct["num_experts"])
        assert st.q_cfg["num_experts_per_tok"] == int(tc_distinct["num_experts_per_tok"])
        assert st.q_cfg["norm_topk_prob"] is False
        assert st.q_cfg["moe_intermediate_size"] == int(tc_distinct["moe_intermediate_size"])
        assert st.q_cfg["shared_expert_intermediate_size"] == int(
            tc_distinct["shared_expert_intermediate_size"]
        )
        assert st.q_cfg["rms_norm_eps"] == pytest.approx(3.5e-5)
        assert st.q_cfg["output_gate_type"] == "silu"
        assert st.q_cfg["indexer_budget"] == 512
        assert st.q_cfg["rope_parameters"] == tc_distinct["rope_parameters"]
        assert st.q_cfg["linear_num_key_heads"] == int(tc_distinct["linear_num_key_heads"])
        assert st.q_cfg["linear_num_value_heads"] == int(tc_distinct["linear_num_value_heads"])
        assert st.q_cfg["linear_key_head_dim"] == int(tc_distinct["linear_key_head_dim"])
        assert st.q_cfg["linear_value_head_dim"] == int(tc_distinct["linear_value_head_dim"])
        assert st.q_cfg["linear_conv_kernel_dim"] == int(tc_distinct["linear_conv_kernel_dim"])
        assert st.q_cfg["num_attention_heads"] == int(tc_distinct["num_attention_heads"])
        assert st.q_cfg["num_key_value_heads"] == int(tc_distinct["num_key_value_heads"])
        assert st.q_cfg["head_dim"] == int(tc_distinct["head_dim"])
        assert st.q_cfg["vocab_size"] == int(tc_distinct["vocab_size"])
        assert st.q_cfg["ple_layer_ids"] == list(tc_distinct["ple_layer_ids"])
        assert st.q_cfg["ple_embed_dim"] == int(tc_distinct["ple_embed_dim"])
        assert st.q_cfg["ple_conv_kernel_size"] == int(tc_distinct["ple_conv_kernel_size"])
        assert st.q_cfg["ngram_size"] == int(tc_distinct["ngram_size"])
        assert st.q_cfg["heads_per_ngram"] == int(tc_distinct["heads_per_ngram"])
        assert st.q_cfg["ngram_vocab_size_base"] == int(tc_distinct["ngram_vocab_size_base"])
        assert st.q_cfg["make_ngram_vocab_size_divisible_by"] == int(
            tc_distinct["make_ngram_vocab_size_divisible_by"]
        )
        assert st.q_cfg["split_ngram_parts"] == int(tc_distinct["split_ngram_parts"])
        assert st.q_cfg["seed"] == 777
        assert st.q_cfg["ple_eos_token_id"] == 248044
        assert "eos_token_id" not in st.q_cfg

        # Verify forward capture uses the reloaded distinct fields without error across both GDN and QSA+PLE layers.
        for l_idx in (0, 1):
            w_rtr = torch.zeros(
                (int(tc_distinct["num_experts"]), int(tc_distinct["hidden_size"])),
                dtype=torch.bfloat16,
                device=dev,
            )
            moe_in, _ = seq.capture_and_advance_layer(
                st,
                l_idx,
                codes_path=None,
                w_rtr_bf16_dev=w_rtr,
                model_cfg=tc_distinct,
                torch_mod=torch,
                device=dev,
                mb=1,
                use_triton=False,
                capture_moe=True,
                advance_hidden=False,
                allowed_read_roots=(tmp_path,),
            )
            assert moe_in is not None
    finally:
        st.close()


def test_export_report_paths_all_exist_after_publish(tmp_path: Path) -> None:
    """Item 7: every path in export return dict and export_report.json points at final out_dir and exists after publish."""
    fx = build_export_2layer_world(tmp_path, seed=20261507)
    cand = tmp_path / "cand_report"
    cand.mkdir()
    cal_ret = (fx["cal_ids"], fx["cal_audit"])
    orig_sc = dense_export_runner.run_stage_c_ple

    def _fast_sc(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["fit_rows_per_head"] = 8
        kwargs["chunk_rows"] = 64
        return orig_sc(*args, **kwargs)

    for tag, stage_c_first, reuse_ple in (
        ("default_reuse", False, fx["ple_bin"]),
        ("default_fresh_c", False, None),
        ("c_before_b", True, None),
    ):
        job_dir = cand / f"job_{tag}"
        out_dir = cand / f"out_{tag}"
        with (
            mock.patch.object(calib, "select_calib_sequences_audited", return_value=cal_ret),
            mock.patch.object(
                dense_stage_b, "build_stq_tile_quantizer", side_effect=build_fast_stq_qz
            ),
            mock.patch.object(
                ple_export, "Viterbi128Engine", side_effect=lambda **_kw: FastViterbi128Stub()
            ),
            mock.patch.object(dense_export_runner, "run_stage_c_ple", side_effect=_fast_sc),
        ):
            res = dense.run_export_inprocess(
                bf16_dir=fx["bf16_dir"],
                infra_dir=fx["infra_dir"],
                wave3_experts_dir=fx["wave3_dir"],
                job_dir=job_dir,
                out_dir=out_dir,
                expert_arm=fx["expert_arm"],
                ple_arm=fx["ple_arm"],
                calib_seqs=168,
                dense_fisher_npz=fx["fisher_npz"],
                cs_mode="block128",
                cs_eps=0.015,
                sequential_quant_path=True,
                affine_gptq=True,
                polish_scales=False,
                public_kld_npz=fx["pub_npz"],
                reuse_ple_bin=reuse_ple,
                stage_c_before_stage_b=stage_c_first,
                device="cpu",
                validate_35b_geometry=False,
                allowed_read_roots=(tmp_path,),
                allowed_write_roots=(cand,),
            )

        disk_report = json.loads((job_dir / "export_report.json").read_text(encoding="utf-8"))
        for label, payload in (("return_dict", res), ("export_report.json", disk_report)):
            assert payload["stage_b"]["manifest"]["path"] == str(out_dir / "manifest.json"), (
                f"{tag}/{label}: stage_b.manifest.path={payload['stage_b']['manifest']['path']!r}"
            )
            assert payload["stage_d"]["out_dir"] == str(out_dir)
            assert payload["stage_d"]["ple_table"]["path"] == str(out_dir / "ple_table.bin")
            if reuse_ple is None:
                assert payload["stage_c"]["verified"]["path"] == str(out_dir / "ple_table.bin")
            for kpath, val in _collect_all_strings(payload):
                assert ".staging." not in val, (
                    f"{tag}/{label}: staging path leaked at {kpath}: {val!r}"
                )
                if Path(val).is_absolute():
                    assert Path(val).exists(), (
                        f"{tag}/{label}: missing report path at {kpath}: {val!r}"
                    )
