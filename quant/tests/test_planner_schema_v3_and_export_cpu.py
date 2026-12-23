"""0-GPU Gate 1 tests: heterogeneous DenseExportPolicy, schema_version=3, repack, and plan-bank CLI."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _fixtures import write_minimal_q4ples1
from test_planner_optimality_and_calibration_cpu import _make_small_moe_ple_bank
from test_unified_exporter_cpu import _build_synthetic_checkpoint, _synthetic_text_cfg

from erallm_quant import cli, driver, export, mckp
from erallm_quant.config import (
    GRID_9PAIR_GU2TO4_DN2TO4,
    PLANNER_SCHEMA_VERSION,
    PRESETS_DIR,
    UNIFIED_SCHEMA_VERSION,
    PlannerConfig,
    load_config,
    parse_config,
)
from erallm_quant.dense.policy import DEFAULT_LEGACY_POLICY, DenseExportPolicy
from erallm_quant.dense.stage_b_assemble import _compute_stage_b_resume_sigs
from erallm_quant.planner import BudgetInfeasibleError, BudgetSpec, plan
from erallm_quant.policy import UNIFIED_POLICY_TABLE, build_unified_recipe_dict, resolve_recipe


def _make_site(tmp_path: Path, name: str = "v3_site") -> tuple[Path, dict[str, str]]:
    base = tmp_path / name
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
    site_obj = {
        "schema_version": 1,
        "name": name,
        "vars": sv,
        "allowed_read_roots": [sv["research_root"], sv["calib_root"], sv["candidate_root"]],
        "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
        "allowed_cache_roots": [sv["cache_root"]],
        "allowed_lock_paths": [sv["lock_path"]],
    }
    sp = tmp_path / f"{name}.json"
    sp.write_text(json.dumps(site_obj), encoding="utf-8")
    return sp, sv


def test_heterogeneous_dense_export_policy_manifest_and_resume_sigs(tmp_path: Path) -> None:
    """Non-prefix per-layer trunk_codecs/aux_codecs work through DenseExportPolicy, manifest, and verify."""
    # Layer 0 = affine trunk + affine aux, Layer 1 = raw trunk + raw aux (non-prefix heterogeneous!).
    pol_het = DenseExportPolicy(
        norm_convention="zero_centred",
        trunk_codec="trellis-w15",
        trunk_group_size=64,
        lm_head_codec="affine",
        lm_head_group_size=64,
        bf16_prefix_layers=0,
        aux_codec="affine",
        aux_group_size=64,
        ple_bits=4,
        trunk_codecs=("affine", "raw"),
        aux_codecs=("affine", "raw"),
    )
    assert pol_het.layer_trunk_codec(0) == "affine"
    assert pol_het.layer_trunk_codec(1) == "raw"
    assert pol_het.layer_aux_codec(0) == "affine"
    assert pol_het.layer_aux_codec(1) == "raw"
    assert pol_het.is_legacy_v1() is False
    assert pol_het.to_dict()["trunk_codecs"] == ["affine", "raw"]

    # expected_affine_specs(policy=pol_het) reflects per-layer heterogeneity accurately.
    tc = _synthetic_text_cfg()
    aff = export.expected_affine_specs(tc, embed_bits=8, mtp_layer0_dense="stq_k6", policy=pol_het)
    assert "language_model.model.layers.0.linear_attn.in_proj_qkv" in aff
    assert "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down" in aff
    assert "language_model.model.layers.1.self_attn.q_proj" not in aff
    assert "language_model.model.layers.1.ple.key_proj" not in aff

    # Build a synthetic checkpoint using pol_het, rewrite manifest via expected_affine_specs(policy=...), verify PASS.
    ckpt_dir = tmp_path / "ckpt_het"
    _build_synthetic_checkpoint(ckpt_dir, policy=pol_het, ple_code_bits=512)
    man_path, _ = export.write_and_validate_checkpoint_manifest(
        ckpt_dir,
        architecture_id="qwen4_moe",
        num_layers=2,
        hidden_size=tc["hidden_size"],
        eos_token_ids=(2,),
        topology=export.build_architecture_topology(tc, norm_convention=pol_het.norm_convention),
        affine_specs=aff,
        ple_file="ple_table.bin",
        require_ple=True,
        allowed_read_roots=(ckpt_dir,),
        allowed_write_roots=(tmp_path,),
    )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert (
        man["tensors"]["language_model.model.layers.0.linear_attn.in_proj_qkv"]["codec"] == "affine"
    )
    assert man["tensors"]["language_model.model.layers.1.self_attn.q_proj.weight"]["codec"] == "raw"
    verdict = export.verify_exported_checkpoint(
        ckpt_dir,
        require_ple=True,
        require_tokenizer=False,
        require_license=False,
        allowed_read_roots=(tmp_path,),
    )
    assert verdict["verdict"] == "PASS"

    # Changing one layer in trunk_codecs invalidates only that layer (and downstream seq sigs).
    pol_het2 = DenseExportPolicy(
        norm_convention="zero_centred",
        trunk_codec="trellis-w15",
        lm_head_codec="affine",
        aux_codec="affine",
        ple_bits=4,
        trunk_codecs=("trellis-w15", "raw"),
        aux_codecs=("affine", "raw"),
    )
    base_kw: dict[str, Any] = dict(
        n_layers=2,
        bf16_sig="bf16",
        embed_bits=8,
        col_chunk=8192,
        mtp_expert_bpw=4.0,
        mtp_layer0_dense="stq_k6",
        source_norms_already_folded=False,
        use_calib=False,
        eff_calib_seqs=0,
        calib_selector="v3",
        calib_digest=None,
        layer_fisher_digests=[None, None],
        root_fisher_digest=None,
        use_cs_root=False,
        cs_eps=0.015,
        cs_mode="block128",
        cs_max_block_rms=2.0,
        sequential_quant_path=False,
        affine_gptq=False,
        polish_scales=False,
        perm_shas=["p0", "p1"],
        stage_a_sigs=[None, None],
        stage_a_all_sig=None,
        ple_bin_sig=None,
        ple_strict_sig=None,
    )
    s1 = _compute_stage_b_resume_sigs(**base_kw, policy=pol_het)
    s2 = _compute_stage_b_resume_sigs(**base_kw, policy=pol_het2)
    assert s1[2][0] != s2[2][0]
    assert s1[2][1] == s2[2][1]
    assert DEFAULT_LEGACY_POLICY.is_legacy_v1() is True

    # Out-of-range layer index or wrong vector length fails closed.
    with pytest.raises(IndexError):
        pol_het.layer_trunk_codec(2)
    with pytest.raises(ValueError, match="trunk_codecs len"):
        export.expected_affine_specs(
            tc,
            policy=DenseExportPolicy(norm_convention="zero_centred", trunk_codecs=("raw",)),
        )


def test_schema_v3_config_resolution_isolation_and_v2_replay_freeze(tmp_path: Path) -> None:
    """schema_version=3 resolves planner section into DenseExportPolicy + units_by_layer; v1/v2 frozen."""
    site_p, _sv = _make_site(tmp_path)

    # Verify all 4 v2 operating point fingerprints remain deterministic and unchanged.
    v2_fps = [spec.fingerprint() for spec in UNIFIED_POLICY_TABLE]
    assert len(set(v2_fps)) == 4
    raw_v2 = build_unified_recipe_dict(resolve_recipe(4.2))
    cfg_v2 = parse_config(raw_v2, site=site_p)
    assert cfg_v2.schema_version == UNIFIED_SCHEMA_VERSION
    assert "planner" not in cfg_v2.to_dict()
    assert "trunk_codecs" not in cfg_v2.to_dict()["dense"]

    # v1 and v2 strictly forbid schema_version=3 planner & per-layer codec keys.
    raw_v1 = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    raw_v1_bad = copy.deepcopy(raw_v1)
    raw_v1_bad["planner"] = {"plan_sha256": "a" * 64, "bank_sha256": "b" * 64}
    with pytest.raises(ValueError, match="schema_version=1 forbids 'planner'"):
        parse_config(raw_v1_bad, site=site_p)

    raw_v2_bad = copy.deepcopy(raw_v2)
    raw_v2_bad["dense"]["trunk_codecs"] = ["raw"] * 40
    with pytest.raises(ValueError, match="schema_version=2 forbids"):
        parse_config(raw_v2_bad, site=site_p)

    # Build a valid 2-layer schema_version=3 config directly from a real AllocationPlan.
    bank = _make_small_moe_ple_bank()
    alloc_plan = plan(bank, BudgetSpec(disk_budget_bytes=1850), rho=0.5, cell_bytes=1)
    raw_v3 = build_unified_recipe_dict(resolve_recipe(3.3))
    raw_v3["schema_version"] = PLANNER_SCHEMA_VERSION
    raw_v3["n_layers"] = 2
    raw_v3["experts"]["units_per_layer"] = None
    raw_v3["experts"]["units_by_layer"] = None
    raw_v3["allocation"]["cross_layer"] = None
    raw_v3["allocation"]["envelope"] = "none"
    raw_v3["dense"]["trunk_codec"] = "trellis-w15"
    raw_v3["dense"]["lm_head_codec"] = None
    raw_v3["dense"]["ple_bits"] = None
    raw_v3["dense"].pop("lm_head_codec")
    raw_v3["dense"].pop("ple_bits")
    raw_v3["planner"] = alloc_plan.to_planner_config_dict()

    cfg_v3 = parse_config(raw_v3, site=site_p)
    assert cfg_v3.schema_version == PLANNER_SCHEMA_VERSION
    assert cfg_v3.n_layers == 2
    assert isinstance(cfg_v3.planner, PlannerConfig)
    assert cfg_v3.experts.units_by_layer == alloc_plan.units_by_layer
    assert cfg_v3.dense.trunk_codecs == alloc_plan.trunk_codecs
    assert cfg_v3.dense.aux_codecs == alloc_plan.aux_codecs
    assert cfg_v3.dense.lm_head_codec == alloc_plan.lm_head_codec
    assert cfg_v3.dense.ple_bits == alloc_plan.ple_bits

    pol = DenseExportPolicy.from_recipe_config(cfg_v3)
    assert pol.trunk_codecs == alloc_plan.trunk_codecs
    assert pol.aux_codecs == alloc_plan.aux_codecs
    assert pol.lm_head_codec == alloc_plan.lm_head_codec
    assert pol.ple_bits == alloc_plan.ple_bits
    assert mckp.resolve_units_by_layer(cfg_v3) == list(alloc_plan.units_by_layer or ())

    # Round-trip serialization preserves exact fingerprint.
    cfg_v3_file = tmp_path / "v3_recipe.json"
    cfg_v3_file.write_text(json.dumps(cfg_v3.to_dict(), indent=2), encoding="utf-8")
    cfg_v3_rt = load_config(cfg_v3_file, site=site_p)
    assert cfg_v3_rt.fingerprint() == cfg_v3.fingerprint()
    assert cfg_v3.policy_summary()["plan_sha256"] == alloc_plan.plan_sha256

    # Conflicting units_by_layer or missing planner fails closed.
    bad_conflict = copy.deepcopy(raw_v3)
    bad_conflict["experts"]["units_by_layer"] = [999, 999]
    with pytest.raises(ValueError, match=r"conflicts with planner\.units_by_layer"):
        parse_config(bad_conflict, site=site_p)

    bad_no_planner = copy.deepcopy(raw_v3)
    bad_no_planner.pop("planner")
    with pytest.raises(ValueError, match="schema_version=3 requires 'planner'"):
        parse_config(bad_no_planner, site=site_p)


def test_driver_repack_consumes_schema_v3_units_by_layer(tmp_path: Path) -> None:
    """driver.run_repack(dry_run=True) cleanly consumes planner units_by_layer from schema_version=3."""
    site_p, sv = _make_site(tmp_path, name="repack_v3_site")
    src_root = Path(sv["research_root"]) / "pool_src"
    costs_dir = src_root / "mckp_costs"
    pool_dir = src_root / "pool"
    costs_dir.mkdir(parents=True)
    pool_dir.mkdir(parents=True)

    pairs = mckp.pair_grid_def(GRID_9PAIR_GU2TO4_DN2TO4)[0]
    pairs_arr = np.asarray(pairs, dtype=np.int64)
    n_exp = 32
    rng = np.random.default_rng(42)

    for l_idx in range(2):
        e_in = rng.uniform(0.05, 1.0, size=(n_exp, len(pairs)))
        # Ensure monotone lower error at higher rate pairs.
        for j, (kg, kd) in enumerate(pairs):
            e_in[:, j] *= 2.0 ** (-0.5 * (kg + kd))
        e_ood = e_in * 1.1
        counts = np.full((n_exp,), 1024.0, dtype=np.float64)
        cp = costs_dir / f"mckp_costs_L{l_idx:02d}.npz"
        np.savez(
            cp,
            e_in=e_in,
            e_ood=e_ood,
            sig_in=np.float64(1.0),
            sig_ood=np.float64(1.0),
            expert_tok_counts=counts,
            pairs=pairs_arr,
        )
        c_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
        comps = {
            **{f"gu{k}": list(range(n_exp)) for k in (2, 3, 4)},
            **{f"d{k}": list(range(n_exp)) for k in (2, 3, 4)},
        }
        (pool_dir / f"pool_L{l_idx:02d}.json").write_text(
            json.dumps(
                {
                    "costs_sha256": c_sha,
                    "pool_file": f"pool_L{l_idx:02d}.npz",
                    "components": comps,
                    "resume_fingerprint": f"fp_L{l_idx:02d}",
                }
            ),
            encoding="utf-8",
        )

    bank = _make_small_moe_ple_bank()
    alloc_plan = plan(bank, BudgetSpec(disk_budget_bytes=1650), rho=0.5, cell_bytes=1)
    assert alloc_plan.units_by_layer is not None

    raw_v3 = build_unified_recipe_dict(resolve_recipe(3.3))
    raw_v3["schema_version"] = PLANNER_SCHEMA_VERSION
    raw_v3["n_layers"] = 2
    raw_v3["experts"]["units_per_layer"] = None
    raw_v3["experts"]["units_by_layer"] = None
    raw_v3["allocation"] = {
        "mode": "repack",
        "source": str(src_root),
        "pool_mask": True,
        "cost": {"cost_mode": "orig"},
    }
    raw_v3["dense"].pop("lm_head_codec")
    raw_v3["dense"].pop("ple_bits")
    raw_v3["planner"] = alloc_plan.to_planner_config_dict()

    cfg_v3 = parse_config(raw_v3, site=site_p)
    out_dir = Path(sv["candidate_root"]) / "repack_v3_out"
    summary = driver.run_repack(cfg_v3, out_dir=out_dir, dry_run=True)
    assert summary["mode"] == "repack-robust-dry-run"
    assert summary["n_layers"] == 2
    assert summary["total_units"] == sum(alloc_plan.units_by_layer)
    assert summary["pool_misses"] == 0


def test_cli_plan_bank_json_text_out_and_infeasible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`erallm-quant plan-bank` emits verified JSON/text plans, writes --out, and fails closed."""
    monkeypatch.delenv("ERALLM_QUANT_SITE", raising=False)
    bank = _make_small_moe_ple_bank()
    bank_p = tmp_path / "small_bank.json"
    bank.save(bank_p)
    out_p = tmp_path / "planned.json"

    # --bpw 3.7 -> disk budget = floor(3.7 * 4000 / 8) = 1850 bytes.
    rc = cli.main(
        [
            "plan-bank",
            "--bank",
            str(bank_p),
            "--bpw",
            "3.7",
            "--rho",
            "0.5",
            "--kappa-json",
            '{"ple": 1.4, "lm_head": 2.2, "dense": 1.3, "experts": 1.0}',
            "--cell-bytes",
            "1",
            "--out",
            str(out_p),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"planner", "metadata"}
    assert payload["planner"]["provenance_kind"] == "curve_bank"
    assert payload["planner"]["provenance_sha256"] == bank.bank_sha256
    assert payload["planner"]["rho"] == 0.5
    assert len(payload["planner"]["plan_sha256"]) == 64
    assert payload["metadata"]["disk_bytes"] <= 1850
    assert json.loads(out_p.read_text(encoding="utf-8")) == payload

    # Text summary mode also works cleanly.
    rc_txt = cli.main(
        [
            "plan-bank",
            "--bank",
            str(bank_p),
            "--bpw",
            "3.7",
            "--cell-bytes",
            "1",
        ]
    )
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "plan_sha256:" in txt and "synth/moe-ple-2l" in txt

    # Infeasible --bpw fails closed with BudgetInfeasibleError.
    with pytest.raises(BudgetInfeasibleError):
        cli.main(
            [
                "plan-bank",
                "--bank",
                str(bank_p),
                "--bpw",
                "1.0",
                "--cell-bytes",
                "1",
                "--json",
            ]
        )

    # Confirm helper import is exercised for unused-import hygiene.
    ple_p = tmp_path / "dummy.bin"
    write_minimal_q4ples1(ple_p, code_bits=512)
    assert ple_p.is_file()
