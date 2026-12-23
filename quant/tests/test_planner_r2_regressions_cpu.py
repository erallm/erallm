"""Targeted Round 2 review regression tests for Planner v3 (tiny-scale certification & embed group_size)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from erallm_quant import export
from erallm_quant.config import parse_config
from erallm_quant.dense import root_mtp
from erallm_quant.dense.policy import DenseExportPolicy
from erallm_quant.planner import BudgetSpec, CurveBank, Site, SiteOption, plan


def _tiny_scale_counterexample_bank(shift: float = 0.0) -> CurveBank:
    """Astra R2/R3 counterexample: deltas (2, 2, 3), downgrade costs (2, 2, 3.5)*1e-12 + shift."""
    sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, shift + 2.0e-12, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, shift, {"codec": "raw"}),
            ),
            layer_idx=0,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, shift + 2.0e-12, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, shift, {"codec": "raw"}),
            ),
            layer_idx=1,
        ),
        Site(
            "trunk_L02",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, shift + 3.5e-12, {"codec": "affine"}),
                SiteOption("hi", "dense", 3, 3, 3, shift, {"codec": "raw"}),
            ),
            layer_idx=2,
        ),
    )
    return CurveBank(f"synth/tiny-scale-ce-{shift}", "synth_dense", 3, 1000, sites)


def test_r2_p1_tiny_scale_optimality_certification_soundness() -> None:
    """Round 2 [P1]: 1e-12-scale objectives must never falsely certify suboptimal 4e-12 over 3.5e-12."""
    bank = _tiny_scale_counterexample_bank()
    kappa = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}

    # 1D disk-only path with default B&B finds the exact 3.5e-12 optimum (hi, hi, lo) and certifies it.
    res_1d = plan(bank, BudgetSpec(disk_budget_bytes=4), kappa=kappa, cell_bytes=10)
    assert res_1d.disk_bytes == 4
    assert res_1d.objective == pytest.approx(3.5e-12, rel=1e-9, abs=0.0)
    assert res_1d.provenance["optimality_certified"] is True
    assert res_1d.provenance["dual_lower_bound"] <= res_1d.objective * (1.0 + 1e-12)

    # Even with tight B&B budget (max_bb_dp_calls=1), suboptimal 4e-12 MUST NOT be certified optimal.
    res_tight = plan(
        bank, BudgetSpec(disk_budget_bytes=4), kappa=kappa, cell_bytes=10, max_bb_dp_calls=1
    )
    assert res_tight.disk_bytes <= 4
    if res_tight.objective > 3.5e-12 * (1.0 + 1e-9):
        assert res_tight.provenance["optimality_certified"] is False
    assert res_tight.provenance["dual_lower_bound"] <= res_tight.objective

    # Multi-cap path (disk + resident) also reaches exact 3.5e-12 and never falsely certifies 4e-12.
    res_2d = plan(
        bank,
        BudgetSpec(disk_budget_bytes=4, resident_cap_bytes=4),
        kappa=kappa,
        cell_bytes=10,
    )
    assert res_2d.disk_bytes <= 4 and res_2d.resident_bytes <= 4
    assert res_2d.objective == pytest.approx(3.5e-12, rel=1e-9, abs=0.0)
    assert res_2d.provenance["optimality_certified"] is True


def test_r3_p1_translation_invariance_with_constant_shift() -> None:
    """Round 3 [P1]: adding constant +1.0 to every option distortion preserves exact optimum and LB soundness."""
    kappa = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    expected_sel = {"trunk_L00": "hi", "trunk_L01": "hi", "trunk_L02": "lo"}
    for shift in (0.0, 1.0, 10.0):
        bank = _tiny_scale_counterexample_bank(shift=shift)
        expected_obj = 3.0 * shift + 3.5e-12
        for bud in (
            BudgetSpec(disk_budget_bytes=4),
            BudgetSpec(disk_budget_bytes=4, resident_cap_bytes=4),
        ):
            res = plan(bank, bud, kappa=kappa, cell_bytes=10)
            assert dict(res.selected_options) == expected_sel
            assert res.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-14)
            assert res.provenance["optimality_certified"] is True
            assert res.provenance["dual_lower_bound"] <= expected_obj + 1e-15
        res_tight = plan(
            bank, BudgetSpec(disk_budget_bytes=4), kappa=kappa, cell_bytes=10, max_bb_dp_calls=1
        )
        assert res_tight.provenance["dual_lower_bound"] <= expected_obj + 1e-15
        if dict(res_tight.selected_options) != expected_sel:
            assert res_tight.provenance["optimality_certified"] is False


def test_r4_p1_infeasible_min_option_and_exact_certification_soundness() -> None:
    """Round 4 [P1]: infeasible min-distortion option and tight-gap non-zero optimum never falsely certify."""
    kappa = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    base_sites = _tiny_scale_counterexample_bank(shift=0.0).sites

    # 4a. Astra's exact R4 counterexample: 4th site has (0, 5.0) and infeasible (5, 0.0) under disk budget 4.
    site4_infeas = Site(
        "trunk_L03",
        "trunk_l",
        "dense",
        (
            SiteOption("lo", "dense", 0, 0, 0, 5.0, {"codec": "affine"}),
            SiteOption("hi", "dense", 5, 5, 5, 0.0, {"codec": "raw"}),
        ),
        layer_idx=3,
    )
    bank_infeas = CurveBank(
        "synth/r4-infeas-min", "synth_dense", 4, 1000, (*base_sites, site4_infeas)
    )
    res_exact = plan(bank_infeas, BudgetSpec(disk_budget_bytes=4), kappa=kappa, cell_bytes=1)
    res_coarse = plan(bank_infeas, BudgetSpec(disk_budget_bytes=4), kappa=kappa, cell_bytes=10)
    expected_obj = 5.0 + 3.5e-12
    assert res_exact.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-15)
    assert res_coarse.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-15)
    assert res_coarse.provenance["optimality_certified"] is True
    assert res_coarse.provenance["dual_lower_bound"] <= expected_obj + 1e-15

    # 4b. Even harder: 4th site has individually feasible (4, 0.0) and (0, 5.0), PLUS 5th site forces b=1
    # via disk budget 5 and resident cap 4, OR site 4 has (0, 5.0) and (4, 4.999999999999) so min-shift
    # leaves residual 5.0-magnitude optimum with 0.5e-12 gap; zero-tolerance pruning still stays exact!
    site4_tight = Site(
        "trunk_L03",
        "trunk_l",
        "dense",
        (
            SiteOption("lo", "dense", 0, 0, 0, 5.0, {"codec": "affine"}),
            SiteOption("hi", "dense", 4, 5, 5, 0.0, {"codec": "raw"}),
        ),
        layer_idx=3,
    )
    bank_joint = CurveBank("synth/r4-joint-min", "synth_dense", 4, 1000, (*base_sites, site4_tight))
    # Resident cap 4 prunes (4,5,5) directly; also test resident cap 5 with site4=(4,4,0) and site0..2 needing b=4
    res_j = plan(
        bank_joint,
        BudgetSpec(disk_budget_bytes=4, resident_cap_bytes=4),
        kappa=kappa,
        cell_bytes=10,
    )
    assert res_j.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-15)
    assert res_j.provenance["optimality_certified"] is True
    assert res_j.provenance["dual_lower_bound"] <= expected_obj + 1e-15

    # 4c. Non-pre-prunable case: 4th site option (5, 0.0) is individually feasible under budget 6,
    # while site5 has (0, 10.0) vs (2, 0.0) so (5 + 2 = 7 > 6) cannot coexist; exact optimum takes
    # site5=hi (2) + site0..1=hi (4) + site4=lo (5.0) + site2=lo (3.5e-12) = 5.0 + 3.5e-12 even though
    # site4's (5, 0.0) survives feasibility pre-pruning!
    site4_surv = Site(
        "trunk_L03",
        "trunk_l",
        "dense",
        (
            SiteOption("lo", "dense", 0, 0, 0, 5.0, {"codec": "affine"}),
            SiteOption("hi", "dense", 5, 5, 5, 0.0, {"codec": "raw"}),
        ),
        layer_idx=3,
    )
    site5_anchor = Site(
        "trunk_L04",
        "trunk_l",
        "dense",
        (
            SiteOption("lo", "dense", 0, 0, 0, 10.0, {"codec": "affine"}),
            SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
        ),
        layer_idx=4,
    )
    bank_surv = CurveBank(
        "synth/r4-surv-min", "synth_dense", 5, 1000, (*base_sites, site4_surv, site5_anchor)
    )
    res_s = plan(bank_surv, BudgetSpec(disk_budget_bytes=6), kappa=kappa, cell_bytes=10)
    assert res_s.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-15)
    assert res_s.provenance["optimality_certified"] is True
    assert res_s.provenance["dual_lower_bound"] <= expected_obj + 1e-15
    res_s_tight = plan(
        bank_surv, BudgetSpec(disk_budget_bytes=6), kappa=kappa, cell_bytes=10, max_bb_dp_calls=1
    )
    assert res_s_tight.provenance["dual_lower_bound"] <= expected_obj + 1e-15
    if res_s_tight.objective > expected_obj + 1e-15:
        assert res_s_tight.provenance["optimality_certified"] is False


def test_r2_p1_embed_group_size_propagated_and_fail_closed(tmp_path: Path) -> None:
    """Round 2 [P1]: affine embed group_size=128 propagates into plan/policy and fails closed at export."""
    emb_site = Site(
        "embed",
        "embed",
        "dense",
        (
            SiteOption(
                "emb_a8_g128",
                "dense",
                1000,
                1000,
                100,
                0.01,
                {"codec": "affine", "bits": 8, "group_size": 128},
            ),
        ),
        matrix_shapes=((256, 256),),
    )
    trunk_site = Site(
        "trunk_L00",
        "trunk_l",
        "dense",
        (SiteOption("t_raw", "dense", 2000, 2000, 200, 0.0, {"codec": "raw"}),),
        layer_idx=0,
    )
    bank = CurveBank("synth/embed-gs128", "synth_dense", 1, 10000, (emb_site, trunk_site))
    res = plan(bank, BudgetSpec(disk_budget_bytes=4000), cell_bytes=512)
    assert res.embed_codec == "affine"
    assert res.embed_bits == 8
    assert res.embed_group_size == 128
    sec = res.to_recipe_planner_section()
    assert sec["embed_group_size"] == 128

    # DenseExportPolicy fails closed on unsupported embed_group_size != 64.
    pol_g128 = DenseExportPolicy(
        norm_convention="zero_centred", embed_codec="affine", embed_bits=8, embed_group_size=128
    )
    assert pol_g128.to_dict()["embed_group_size"] == 128
    tc = {
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "ple_layer_ids": [],
    }
    with pytest.raises(ValueError, match=r"embed_group_size=128"):
        export.expected_affine_specs(tc, embed_bits=8, policy=pol_g128)
    with (
        mock.patch.object(root_mtp, "require_torch_nn_functional", return_value=object()),
        pytest.raises(ValueError, match=r"embed_group_size=128"),
    ):
        root_mtp._export_root_stage_b(
            reader=None,  # type: ignore[arg-type]
            cfg=tc,
            embed_bits=8,
            qz_k6=None,
            torch_mod=None,
            device="cpu",
            H_lm=None,
            stage_b_dir=tmp_path,
            policy=pol_g128,
        )

    # schema_version=3 parse_config rejects planner.embed_group_size=128 fail-closed.
    site_p = tmp_path / "site.json"
    read_d = tmp_path / "read"
    write_d = tmp_path / "write"
    cache_d = tmp_path / "cache"
    for d in (read_d, write_d, cache_d):
        d.mkdir(parents=True, exist_ok=True)
    site_p.write_text(
        json.dumps(
            {
                "allowed_read_roots": [str(read_d)],
                "allowed_write_roots": [str(write_d)],
                "allowed_cache_roots": [str(cache_d)],
                "allowed_lock_paths": [str(cache_d / "q.lock")],
            }
        )
    )
    raw_v3 = {
        "schema_version": 3,
        "name": "v3_gs128_fail",
        "parity_scope": "test",
        "bf16_dir": str(read_d / "bf16"),
        "infra_dir": str(read_d / "infra"),
        "n_layers": 1,
        "calib": {"public_kld_npz": str(read_d / "kld.npz")},
        "experts": {
            "pair_grid": "grid_9pair_gu2to4_dn2to4",
            "units_by_layer": [2384],
            "fisher_dir": str(read_d / "fisher"),
        },
        "allocation": {"mode": "inline", "cross_layer": None},
        "dense": {
            "stage_a_dir": str(read_d / "stage_a"),
            "expert_arm": "test",
            "ple_arm": "u_3p10_f3",
            "embed_bits": 8,
            "dense_fisher_npz": str(read_d / "df.npz"),
            "ple_bin_path": str(read_d / "ple.bin"),
            "norm_convention": "zero_centred",
            "trunk_codec": "raw",
            "lm_head_codec": "affine",
            "aux_codec": "raw",
            "ple_bits": 3,
        },
        "budget": {"max_total_gib": 40.0, "max_active_non_ple_gib": 30.0},
        "launch": {
            "lock_path": str(cache_d / "q.lock"),
            "candidate_root": str(write_d / "cand"),
            "env": {
                "TRITON_CACHE_DIR": str(cache_d / "t"),
                "TORCHINDUCTOR_CACHE_DIR": str(cache_d / "i"),
                "TORCH_EXTENSIONS_DIR": str(cache_d / "e"),
                "FAST_VITERBI_CACHE": str(cache_d / "v"),
                "CUDA_CACHE_PATH": str(cache_d / "c"),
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
        "planner": {
            **sec,
            "units_by_layer": [2384],
            "trunk_codecs": ["raw"],
            "aux_codecs": ["raw"],
            "lm_head_codec": "affine",
            "ple_bits": 3,
        },
    }
    with pytest.raises(ValueError, match=r"embed_group_size=128"):
        parse_config(raw_v3, site=site_p)
