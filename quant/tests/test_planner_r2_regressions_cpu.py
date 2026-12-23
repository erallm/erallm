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


def test_r5_p1_float64_absorption_exact_dp_and_extreme_dynamic_range() -> None:
    """Round 5 [P1]: DP never loses sub-ULP increments (5.0 + 4e-16) or falsely certifies rounded sums."""
    kappa = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    # 5a. Astra's exact R5 counterexample: [(128, 5.0), (128, 10.0)] + [(1, 4e-16)]*128, budget 192, cell 1.
    pairs = [(128, 5.0), (128, 10.0)] + [(1, 4e-16)] * 128
    sites = tuple(
        Site(
            f"trunk_L{i:03d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, d, {"codec": "affine"}),
                SiteOption("hi", "dense", b, b, b, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
        )
        for i, (b, d) in enumerate(pairs)
    )
    bank = CurveBank("synth/r5-f64-absorb", "synth_dense", len(pairs), 10000, sites)
    res = plan(bank, BudgetSpec(disk_budget_bytes=192), kappa=kappa, cell_bytes=1)
    # Exact optimum upgrades site 1 (128 bytes, saves 10.0) + 64 of the 1-byte sites (saves 64*4e-16),
    # leaving site 0 (5.0) + 64 remaining 1-byte sites (64*4e-16) = 5.0 + 2.56e-14.
    expected_obj = 5.0 + 64 * 4e-16
    assert res.disk_bytes == 192
    assert res.selected_options["trunk_L000"] == "lo"
    assert res.selected_options["trunk_L001"] == "hi"
    assert (
        sum(1 for i in range(2, len(pairs)) if res.selected_options[f"trunk_L{i:03d}"] == "hi")
        == 64
    )
    assert res.objective == pytest.approx(expected_obj, rel=0.0, abs=1e-16)
    assert res.objective < 5.00000000000003
    assert res.provenance["optimality_certified"] is True
    assert res.provenance["dual_lower_bound"] <= res.objective

    # 5b. Extreme dynamic range (>106 bits: 1e20 + 1e-20) exercises exact dyadic integer DP fallback!
    ext_pairs = [(4, 1e20), (4, 2e20)] + [(1, 1e-20)] * 4
    ext_sites = tuple(
        Site(
            f"trunk_L{i:02d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, d, {"codec": "affine"}),
                SiteOption("hi", "dense", b, b, b, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
        )
        for i, (b, d) in enumerate(ext_pairs)
    )
    bank_ext = CurveBank("synth/r5-ext-range", "synth_dense", len(ext_pairs), 1000, ext_sites)
    res_ext = plan(bank_ext, BudgetSpec(disk_budget_bytes=6), kappa=kappa, cell_bytes=1)
    assert res_ext.selected_options["trunk_L00"] == "lo"
    assert res_ext.selected_options["trunk_L01"] == "hi"
    assert sum(1 for i in range(2, 6) if res_ext.selected_options[f"trunk_L{i:02d}"] == "hi") == 2
    assert res_ext.provenance["optimality_certified"] is True
    assert res_ext.provenance["dual_lower_bound"] <= res_ext.objective

    # 5c. Sub-0.5-ULP tie in float64 (5.0 + 2e-16 vs 5.0 + 3e-16 both round to 5.0) + non-exact shift (1e-17, 5.0):
    #     exact Fraction comparisons inside B&B/DP pick the true optimum and never falsely certify the worse choice.
    subulp_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 5.0, {"codec": "affine"}),
                SiteOption("hi", "dense", 5, 5, 5, 1e-17, {"codec": "raw"}),
            ),
            layer_idx=0,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 2e-16, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
        ),
        Site(
            "trunk_L02",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 3e-16, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=2,
        ),
    )
    bank_subulp = CurveBank("synth/r5-subulp-shift", "synth_dense", 3, 1000, subulp_sites)
    for cb in (1, 10):
        res_u = plan(bank_subulp, BudgetSpec(disk_budget_bytes=2), kappa=kappa, cell_bytes=cb)
        # Budget 2 forces L00="lo" (5.0) and upgrades L02 (saves 3e-16) over L01 (saves 2e-16)!
        assert res_u.selected_options["trunk_L00"] == "lo"
        assert res_u.selected_options["trunk_L01"] == "lo"
        assert res_u.selected_options["trunk_L02"] == "hi"
        assert res_u.provenance["optimality_certified"] is True
        assert res_u.provenance["dual_lower_bound"] <= res_u.objective


def test_r6_p1_exact_weighted_products_and_float64_overflow_safety() -> None:
    """Round 6 [P1/P2]: exact rational weighted products and zero crash on 1e308 float64 overflow."""
    kappa_01 = {"ple": 0.0, "lm_head": 0.0, "dense": 0.1, "experts": 0.0}
    # 6a. [P1] Weighted product rounding: 0.1 * 1.5 vs 0.1 * 1.5000000000000002 collapse in float64.
    wp_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1.5, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1.5000000000000002, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
        ),
    )
    bank_wp = CurveBank("synth/r6-weighted-prod", "synth_dense", 2, 1000, wp_sites)
    res_wp = plan(bank_wp, BudgetSpec(disk_budget_bytes=2), kappa=kappa_01, cell_bytes=1)
    assert res_wp.selected_options["trunk_L00"] == "lo"
    assert res_wp.selected_options["trunk_L01"] == "hi"
    assert res_wp.provenance["optimality_certified"] is True
    assert res_wp.provenance["dual_lower_bound"] <= res_wp.objective

    # 6b. [P1] Bisection overflow: [(0,0,6e307),(1,2,0)] x 2, caps (2,3), cell 1 -> exact opt 6e307.
    kappa_1 = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    ov_bisect_sites = tuple(
        Site(
            f"trunk_L{i:02d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 6e307, {"codec": "affine"}),
                SiteOption("hi", "dense", 1, 2, 0, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
        )
        for i in range(2)
    )
    bank_b = CurveBank("synth/r6-bisect-ov", "synth_dense", 2, 1000, ov_bisect_sites)
    res_b = plan(
        bank_b, BudgetSpec(disk_budget_bytes=2, resident_cap_bytes=3), kappa=kappa_1, cell_bytes=1
    )
    assert res_b.objective == pytest.approx(6e307, rel=1e-12)
    assert res_b.provenance["dual_lower_bound"] <= 6e307

    # 6c. [P1] Tier-2 overflow: 17 sites [1e308]*2 + [1.0]*15, caps (2500,34), cell 1 -> opt 0.0.
    t2_costs = [1e308, 1e308] + [1.0] * 15
    t2_sites = tuple(
        Site(
            f"trunk_L{i:02d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, c, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 0, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
        )
        for i, c in enumerate(t2_costs)
    )
    bank_t2 = CurveBank("synth/r6-tier2-ov", "synth_dense", len(t2_costs), 1000, t2_sites)
    res_t2 = plan(
        bank_t2,
        BudgetSpec(disk_budget_bytes=2500, resident_cap_bytes=34),
        kappa=kappa_1,
        cell_bytes=1,
    )
    assert res_t2.objective == 0.0
    assert res_t2.provenance["optimality_certified"] is True
    assert res_t2.provenance["dual_lower_bound"] == 0.0

    # 6d. [P2] Tier-1 overflow: 2 sites of 1e308, caps (20000,4), cell 1 -> opt 0.0.
    t1_sites = tuple(
        Site(
            f"trunk_L{i:02d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e308, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 0, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
        )
        for i in range(2)
    )
    bank_t1 = CurveBank("synth/r6-tier1-ov", "synth_dense", 2, 1000, t1_sites)
    res_t1 = plan(
        bank_t1,
        BudgetSpec(disk_budget_bytes=20000, resident_cap_bytes=4),
        kappa=kappa_1,
        cell_bytes=1,
    )
    assert res_t1.objective == 0.0
    assert res_t1.provenance["optimality_certified"] is True
    assert res_t1.provenance["dual_lower_bound"] == 0.0

    # 6e. Even when optimal objective itself overflows float64 (2e308), plan() and JSON serialization stay finite-safe.
    res_all_ov = plan(
        bank_t1,
        BudgetSpec(disk_budget_bytes=1, resident_cap_bytes=1),
        kappa=kappa_1,
        cell_bytes=1,
    )
    assert res_all_ov.disk_bytes == 0
    assert res_all_ov.provenance["dual_lower_bound"] <= res_all_ov.objective
    cli_json_str = json.dumps(res_all_ov.to_cli_json_dict(), allow_nan=False)
    dict_json_str = json.dumps(res_all_ov.to_dict(), allow_nan=False)
    assert "e+308" in cli_json_str and "e+308" in dict_json_str


def test_r7_p1_fisher_exponentiation_underflow_and_overflow() -> None:
    """Round 7 [P1]: Fisher w_i^rho normalization is exact/scale-invariant with zero under/overflow."""
    kappa_1 = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    # 7a. Astra's R7 underflow reproducer: Fisher (1e-200, 1.0), distortions (1e308, 1e-100), rho=2, caps 2.
    # Exact weights: w0 ~ 2e-400, w1 ~ 2.0 => weighted costs: site0 ~ 2e-92 >> site1 ~ 2e-100.
    # Upgrading site 0 leaves cost ~2e-100 (true opt) vs upgrading site 1 leaving ~2e-92.
    uf_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e308, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
            fisher_weight=1e-200,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e-100, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
            fisher_weight=1.0,
        ),
    )
    bank_uf = CurveBank("synth/r7-fisher-uf", "synth_dense", 2, 1000, uf_sites)
    for bud in (
        BudgetSpec(disk_budget_bytes=2),
        BudgetSpec(disk_budget_bytes=2, resident_cap_bytes=2),
        BudgetSpec(disk_budget_bytes=2, resident_cap_bytes=2, read_cap_bytes_per_tok=2),
    ):
        res_uf = plan(bank_uf, bud, kappa=kappa_1, rho=2.0, cell_bytes=1)
        assert res_uf.selected_options["trunk_L00"] == "hi"
        assert res_uf.selected_options["trunk_L01"] == "lo"
        assert res_uf.objective == pytest.approx(2e-100, rel=1e-12)
        assert res_uf.provenance["optimality_certified"] is True
        assert res_uf.provenance["dual_lower_bound"] <= res_uf.objective

    # 7b. Equal huge Fisher weights (1e200, 1e200) at rho=2 must NOT raise OverflowError.
    ov_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1.0, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
            fisher_weight=1e200,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 2.0, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
            fisher_weight=1e200,
        ),
    )
    bank_ov = CurveBank("synth/r7-fisher-ov", "synth_dense", 2, 1000, ov_sites)
    res_ov = plan(bank_ov, BudgetSpec(disk_budget_bytes=2), kappa=kappa_1, rho=2.0, cell_bytes=1)
    assert res_ov.selected_options["trunk_L00"] == "lo"
    assert res_ov.selected_options["trunk_L01"] == "hi"
    assert res_ov.objective == pytest.approx(1.0, rel=1e-12)
    assert res_ov.provenance["optimality_certified"] is True

    # 7c. Non-integer rho=1.5 with Fisher (1e-300, 1.0) triggers Decimal fallback (never underflows to 0).
    uf_nonint_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e308, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
            fisher_weight=1e-300,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e-200, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
            fisher_weight=1.0,
        ),
    )
    bank_ni = CurveBank("synth/r7-fisher-nonint", "synth_dense", 2, 1000, uf_nonint_sites)
    res_ni = plan(bank_ni, BudgetSpec(disk_budget_bytes=2), kappa=kappa_1, rho=1.5, cell_bytes=1)
    assert res_ni.selected_options["trunk_L00"] == "hi"
    assert res_ni.selected_options["trunk_L01"] == "lo"
    assert res_ni.provenance["optimality_certified"] is False
    assert res_ni.provenance["dual_lower_bound"] <= res_ni.objective

    # 7d. Round 8 [P1]: subnormal float64 power (2e-216)^1.5 routes through Decimal instead of subnormal FP64.
    sub_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1e308, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
            fisher_weight=2e-216,
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 4e-16, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
            fisher_weight=1.0,
        ),
    )
    bank_sub = CurveBank("synth/r8-subnormal-power", "synth_dense", 2, 1000, sub_sites)
    res_sub = plan(bank_sub, BudgetSpec(disk_budget_bytes=2), kappa=kappa_1, rho=1.5, cell_bytes=1)
    assert res_sub.selected_options["trunk_L00"] == "lo"
    assert res_sub.selected_options["trunk_L01"] == "hi"
    assert res_sub.objective == pytest.approx(5.65685424949238e-16, rel=1e-12)
    assert res_sub.provenance["optimality_certified"] is False
    assert res_sub.provenance["dual_lower_bound"] <= res_sub.objective

    # 7e. Round 8 [P1]: extreme exponent rho=3e6 fails closed instead of erasing positive Fisher weights to 0.
    ext_rho_sites = tuple(
        Site(
            f"trunk_L{i:02d}",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, d, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=i,
            fisher_weight=fw,
        )
        for i, (fw, d) in enumerate(((1.0, 1.0), (2.0, 1.0), (4.0, 0.0)))
    )
    bank_ext_rho = CurveBank("synth/r8-extreme-rho", "synth_dense", 3, 1000, ext_rho_sites)
    with pytest.raises(ValueError, match="underflows supported dynamic range"):
        plan(bank_ext_rho, BudgetSpec(disk_budget_bytes=2), kappa=kappa_1, rho=3e6, cell_bytes=1)

    # 7f. Round 9 [P1]: large rho=1e16 amplifying near-1.0 float64 ratio rounding uses 160-digit Decimal.
    import math
    from decimal import Decimal, localcontext
    from fractions import Fraction

    from erallm_quant.planner.sites import compute_site_weights_exact

    r9_sites = (
        Site(
            "trunk_L00",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 1.0, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=0,
            fisher_weight=math.nextafter(1.5, 0.0),
        ),
        Site(
            "trunk_L01",
            "trunk_l",
            "dense",
            (
                SiteOption("lo", "dense", 0, 0, 0, 0.27, {"codec": "affine"}),
                SiteOption("hi", "dense", 2, 2, 2, 0.0, {"codec": "raw"}),
            ),
            layer_idx=1,
            fisher_weight=1.5,
        ),
    )
    bank_r9 = CurveBank("synth/r9-large-rho-ratio", "synth_dense", 2, 1000, r9_sites)
    res_r9 = plan(bank_r9, BudgetSpec(disk_budget_bytes=2), kappa=kappa_1, rho=1e16, cell_bytes=1)
    assert res_r9.selected_options["trunk_L00"] == "lo"
    assert res_r9.selected_options["trunk_L01"] == "hi"
    assert res_r9.objective == pytest.approx(0.3707650162, abs=1e-9)
    assert res_r9.provenance["optimality_certified"] is False
    assert res_r9.provenance["dual_lower_bound"] <= res_r9.objective

    # 7g. Round 9 [P1]: rho=7e18 with near-1.0 ratio has measured rel error << claimed max_rel_err (1e-100).
    w_est, _, _, claimed_err = compute_site_weights_exact(r9_sites, 7e18)
    assert claimed_err == Fraction(1, 10**100)
    with localcontext() as ctx:
        ctx.prec = 260
        ctx.Emin = -999_999
        ctx.Emax = 999_999
        r_ref = Fraction(math.nextafter(1.5, 0.0)) / Fraction(1.5)
        r_d = Decimal(r_ref.numerator) / Decimal(r_ref.denominator)
        rv0 = (r_d.ln() * Decimal.from_float(7e18)).exp()
        mean_ref = (rv0 + Decimal(1)) / Decimal(2)
        w0_ref = Fraction(rv0 / mean_ref)
    meas_rel_err = abs(w_est["trunk_L00"] - w0_ref) / w0_ref
    assert meas_rel_err < claimed_err / 10**20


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
