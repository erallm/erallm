"""0-GPU CPU regression tests for planner calibration, budget feasibility, and export guardrails."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from test_planner_optimality_and_calibration_cpu import (
    _brute_force_optimum,
    _make_small_moe_ple_bank,
)
from test_planner_schema_v3_and_export_cpu import _make_site
from test_unified_exporter_cpu import _synthetic_text_cfg

from erallm_quant import cli, export
from erallm_quant.config import (
    PLANNER_SCHEMA_VERSION,
    PRESETS_DIR,
    PlannerConfig,
    RecipeConfig,
    parse_config,
)
from erallm_quant.dense import root_mtp
from erallm_quant.dense.policy import DenseExportPolicy
from erallm_quant.planner import (
    BudgetInfeasibleError,
    BudgetSpec,
    CurveBank,
    SearchBudgetExhaustedError,
    Site,
    SiteOption,
    fit_group_kappas,
    plan,
)
from erallm_quant.planner import _bb as planner_bb
from erallm_quant.planner import _dp as planner_dp
from erallm_quant.planner.probe import ProbeObservation, solve_nnls_exact
from erallm_quant.policy import UNIFIED_POLICY_TABLE, build_unified_recipe_dict, resolve_recipe


def _probs_of(bank: CurveBank) -> list[planner_dp._SiteProblem]:
    return [
        planner_dp._SiteProblem(
            site=s,
            options=s.options,
            b=tuple(o.disk_bytes for o in s.options),
            a=tuple(o.resident_bytes for o in s.options),
            r=tuple(o.read_bytes_per_tok for o in s.options),
            obj=tuple(o.distortion for o in s.options),
        )
        for s in bank.sites
    ]


def _make_nonaligned_bb_bank() -> CurveBank:
    return CurveBank(
        "synth/bb-nonaligned",
        "synth_dense",
        4,
        1000,
        tuple(
            Site(
                f"trunk_L{i:02d}",
                "trunk_l",
                "dense",
                (
                    SiteOption(
                        "c0", "dense", 10, 50 + 3 * i, 10, 1.0 + 0.03 * i, {"codec": "trellis-w15"}
                    ),
                    SiteOption(
                        "c1", "dense", 15, 34 + 2 * i, 15, 0.56 + 0.02 * i, {"codec": "affine"}
                    ),
                    SiteOption("c2", "dense", 21, 5 + i, 21, 0.0, {"codec": "raw"}),
                ),
                layer_idx=i,
            )
            for i in range(4)
        ),
    )


def _base_v3_raw(planner_section: dict[str, Any], *, n_layers: int = 2) -> dict[str, Any]:
    raw = build_unified_recipe_dict(resolve_recipe(3.3))
    raw["schema_version"] = PLANNER_SCHEMA_VERSION
    raw["n_layers"] = n_layers
    raw["experts"]["units_per_layer"] = None
    raw["experts"]["units_by_layer"] = None
    raw["experts"]["units_by_layer_json"] = None
    raw["allocation"]["cross_layer"] = None
    raw["allocation"]["envelope"] = "none"
    raw["dense"]["trunk_codec"] = "trellis-w15"
    raw["dense"].pop("lm_head_codec", None)
    raw["dense"].pop("ple_bits", None)
    raw["planner"] = planner_section
    return raw


def test_f1_v3_rejects_conflicting_allocation_sources(tmp_path: Path) -> None:
    """Finding 1 [P1]: schema_version=3 rejects conflicting units_per_layer, units_by_layer_json, or cross_layer."""
    site_p, sv = _make_site(tmp_path, name="f1_site")
    bank = _make_small_moe_ple_bank()
    alloc_plan = plan(bank, BudgetSpec(disk_budget_bytes=1650), rho=0.5, cell_bytes=1)
    assert alloc_plan.units_by_layer == (384, 320)

    valid_raw = _base_v3_raw(alloc_plan.to_recipe_planner_section(), n_layers=2)
    cfg_ok = parse_config(valid_raw, site=site_p)
    assert cfg_ok.experts.units_by_layer == (384, 320)

    bad_upl = copy.deepcopy(valid_raw)
    bad_upl["experts"]["units_per_layer"] = 256
    with pytest.raises(
        ValueError, match=r"experts\.units_per_layer conflicts with planner\.units_by_layer"
    ):
        parse_config(bad_upl, site=site_p)

    bad_json = copy.deepcopy(valid_raw)
    bad_json["experts"]["units_by_layer_json"] = str(Path(sv["research_root"]) / "units.json")
    with pytest.raises(
        ValueError, match=r"experts\.units_by_layer_json conflicts with planner\.units_by_layer"
    ):
        parse_config(bad_json, site=site_p)

    bad_vec = copy.deepcopy(valid_raw)
    bad_vec["experts"]["units_by_layer"] = [320, 384]
    with pytest.raises(
        ValueError, match=r"experts\.units_by_layer conflicts with planner\.units_by_layer"
    ):
        parse_config(bad_vec, site=site_p)

    bad_cl = copy.deepcopy(valid_raw)
    bad_cl["allocation"]["cross_layer"] = {
        "kind": "qe02b_fisher",
        "fisher_summary_json": str(Path(sv["research_root"]) / "fisher_summary.json"),
        "u_ref": 320,
    }
    with pytest.raises(
        ValueError, match=r"allocation\.cross_layer conflicts with planner\.units_by_layer"
    ):
        parse_config(bad_cl, site=site_p)

    with pytest.raises(
        ValueError, match=r"experts\.units_per_layer conflicts with planner\.units_by_layer"
    ):
        RecipeConfig(
            schema_version=cfg_ok.schema_version,
            name=cfg_ok.name,
            parity_scope=cfg_ok.parity_scope,
            bf16_dir=cfg_ok.bf16_dir,
            infra_dir=cfg_ok.infra_dir,
            calib=cfg_ok.calib,
            experts=type(cfg_ok.experts)(
                pair_grid=cfg_ok.experts.pair_grid,
                units_per_layer=384,
                fisher_dir=cfg_ok.experts.fisher_dir,
            ),
            dense=cfg_ok.dense,
            launch=cfg_ok.launch,
            n_layers=cfg_ok.n_layers,
            allocation=cfg_ok.allocation,
            planner=cfg_ok.planner,
        )


def test_f2_partial_layer_coverage_and_missing_metadata_fail_closed() -> None:
    """Finding 2 [P1]: partial layer coverage or missing codec/units/ple_bits metadata raises ValueError."""

    def _s(
        sid: str, kind: str, grp: str, oid: str, meta: dict[str, Any], l_idx: int | None = None
    ) -> Site:
        return Site(
            sid, kind, grp, (SiteOption(oid, grp, 100, 100, 20, 0.1, meta),), layer_idx=l_idx
        )

    cases = (
        (
            2,
            (_s("trunk_L00", "trunk_l", "dense", "raw", {"codec": "raw"}, 0),),
            r"partial 'trunk_l'.*\[1\]",
        ),
        (
            2,
            (_s("aux_L01", "aux_l", "dense", "raw", {"codec": "raw"}, 1),),
            r"partial 'aux_l'.*\[0\]",
        ),
        (
            2,
            (_s("experts_L00", "experts_l", "experts", "u256", {"units": 256}, 0),),
            r"partial 'experts_l'.*\[1\]",
        ),
        (
            1,
            (_s("trunk_L00", "trunk_l", "dense", "opaque", {}, 0),),
            "missing required 'codec' metadata",
        ),
        (1, (_s("ple", "ple", "ple", "ple_x", {}),), "missing required 'ple_bits' metadata"),
        (1, (_s("embed", "embed", "dense", "emb_x", {}),), "missing required 'codec' metadata"),
    )
    for idx, (nl, sites, pat) in enumerate(cases):
        bank = CurveBank(f"synth/f2-{idx}", "synth", nl, 1000, sites)
        with pytest.raises(ValueError, match=pat):
            plan(bank, BudgetSpec(disk_budget_bytes=200), cell_bytes=1)


def test_f3_independent_embed_decision_threaded_and_conflicts_fail_closed(tmp_path: Path) -> None:
    """Finding 3 [P1]: independent embed decision threads into AllocationPlan, schema v3, policy, and export."""
    site_p, _sv = _make_site(tmp_path, name="f3_site")
    bank = _make_small_moe_ple_bank()

    # Mid budget chooses affine 8-bit embed -> succeeds end-to-end into DenseExportPolicy.
    p_aff = plan(bank, BudgetSpec(disk_budget_bytes=1850), rho=0.5, cell_bytes=1)
    assert p_aff.embed_codec == "affine" and p_aff.embed_bits == 8
    sec_aff = p_aff.to_recipe_planner_section()
    assert sec_aff["embed_codec"] == "affine" and sec_aff["embed_bits"] == 8
    cfg_aff = parse_config(_base_v3_raw(sec_aff, n_layers=2), site=site_p)
    pol_aff = DenseExportPolicy.from_recipe_config(cfg_aff)
    assert pol_aff.embed_codec == "affine" and pol_aff.embed_bits == 8
    pol_aff.validate_runtime_embed(8)

    # Loose budget chooses raw BF16 embed -> preserved on AllocationPlan, fails closed in schema v3 config.
    p_raw = plan(bank, BudgetSpec(disk_budget_bytes=2600), rho=0.5, cell_bytes=1)
    assert p_raw.selected_options["embed"] == "raw"
    assert p_raw.embed_codec == "raw" and p_raw.embed_bits is None
    with pytest.raises(ValueError, match=r"planner\.embed_codec='raw' is unsupported"):
        parse_config(_base_v3_raw(p_raw.to_recipe_planner_section(), n_layers=2), site=site_p)

    # 4-bit affine embed decision -> preserved on AllocationPlan, fails closed against dense.embed_bits=8.
    bank_emb4 = CurveBank(
        "synth/emb4",
        "synth_dense",
        1,
        1000,
        (
            Site(
                "embed",
                "embed",
                "dense",
                (
                    SiteOption(
                        "aff4",
                        "dense",
                        80,
                        80,
                        8,
                        0.05,
                        {"codec": "affine", "bits": 4, "group_size": 64},
                    ),
                    SiteOption(
                        "aff8",
                        "dense",
                        160,
                        160,
                        16,
                        0.01,
                        {"codec": "affine", "bits": 8, "group_size": 64},
                    ),
                ),
            ),
            Site(
                "trunk_L00",
                "trunk_l",
                "dense",
                (SiteOption("raw", "dense", 100, 100, 100, 0.0, {"codec": "raw"}),),
                layer_idx=0,
            ),
        ),
    )
    p_e4 = plan(bank_emb4, BudgetSpec(disk_budget_bytes=180), cell_bytes=1)
    assert p_e4.embed_codec == "affine" and p_e4.embed_bits == 4
    raw_e4 = _base_v3_raw(p_e4.to_recipe_planner_section(), n_layers=1)
    raw_e4["experts"]["units_per_layer"] = 256
    with pytest.raises(
        ValueError, match=r"dense\.embed_bits=8 conflicts with planner\.embed_bits=4"
    ):
        parse_config(raw_e4, site=site_p)

    # Policy / manifest / Stage B root export all fail closed on conflicting embed policy.
    tc = _synthetic_text_cfg()
    pol_raw = DenseExportPolicy(norm_convention="zero_centred", embed_codec="raw")
    pol_b4 = DenseExportPolicy(norm_convention="zero_centred", embed_codec="affine", embed_bits=4)
    with pytest.raises(ValueError, match=r"unsupported policy\.embed_codec='raw'"):
        export.expected_affine_specs(tc, embed_bits=8, policy=pol_raw)
    with pytest.raises(ValueError, match=r"embed_bits=8 conflicts with policy\.embed_bits=4"):
        export.expected_affine_specs(tc, embed_bits=8, policy=pol_b4)
    with (
        mock.patch.object(root_mtp, "require_torch_nn_functional", return_value=object()),
        pytest.raises(ValueError, match=r"unsupported policy\.embed_codec='raw'"),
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
            policy=pol_raw,
        )


def test_f4_relaxed_floor_dp_lower_bound_counterexample_and_bb_invariant() -> None:
    """Finding 4 [P1]: floor-relaxed DP guarantees lower_bound <= true_opt on counterexample & all B&B nodes."""
    # 4a. Astra's exact objective=0 counterexample (b_cap=1, cell_bytes=2, opt0=(b=0,d=1), opt1=(b=1,d=0)).
    bank_ce = CurveBank(
        "synth/ceil-lb-ce",
        "synth_dense",
        1,
        100,
        (
            Site(
                "trunk_L00",
                "trunk_l",
                "dense",
                (
                    SiteOption("o0", "dense", 0, 0, 0, 1.0, {"codec": "affine"}),
                    SiteOption("o1", "dense", 1, 1, 1, 0.0, {"codec": "raw"}),
                ),
                layer_idx=0,
            ),
        ),
    )
    res_ce = plan(bank_ce, BudgetSpec(disk_budget_bytes=1), cell_bytes=2)
    assert res_ce.disk_bytes == 1
    assert res_ce.objective == pytest.approx(0.0, abs=1e-12)
    assert res_ce.provenance["dual_lower_bound"] <= res_ce.objective + 1e-12
    assert res_ce.provenance["dual_lower_bound"] == pytest.approx(0.0, abs=1e-12)
    assert res_ce.provenance["optimality_certified"] is True

    # 4b. Non-aligned feasibility check under (B, A) must NOT falsely report infeasibility.
    bank_na = CurveBank(
        "synth/non-aligned-a",
        "synth_dense",
        1,
        100,
        (
            Site(
                "trunk_L00",
                "trunk_l",
                "dense",
                (
                    SiteOption("small_b_high_a", "dense", 0, 100, 0, 1.0, {"codec": "affine"}),
                    SiteOption("fit_b_zero_a", "dense", 1, 0, 0, 0.0, {"codec": "raw"}),
                ),
                layer_idx=0,
            ),
        ),
    )
    res_na = plan(bank_na, BudgetSpec(disk_budget_bytes=1, resident_cap_bytes=0), cell_bytes=2)
    assert res_na.disk_bytes == 1 and res_na.resident_bytes == 0
    assert res_na.objective == pytest.approx(0.0, abs=1e-12)
    assert res_na.provenance["dual_lower_bound"] <= res_na.objective + 1e-12

    # 4c. Node-level B&B lower-bound invariant across all B&B nodes on non-exact cell_bytes=7.
    bank_bb = _make_nonaligned_bb_bank()
    bud_bb = BudgetSpec(disk_budget_bytes=62, resident_cap_bytes=120)
    kappa_bb = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    bf = _brute_force_optimum(bank_bb, bud_bb, kappa=kappa_bb, rho=0.0)
    assert bf is not None
    bf_obj = bf[0]

    def _node_bf_opt(
        probs: Any, bounds: Any, b_cap: int, a_cap: int | None, r_cap: int | None
    ) -> float:
        allowed = planner_dp._allowed_indices(probs, bounds)
        best_v = float("inf")
        for ch in itertools.product(*allowed):
            cand = planner_dp._eval_choices(probs, ch)
            if planner_dp._is_feasible(cand, b_cap, a_cap, r_cap) and cand.obj < best_v:
                best_v = cand.obj
        return best_v

    checked_nodes = 0
    orig_lag = planner_bb._lagrangian_dp

    def _checked_lag(
        probs: Any,
        b_cap: int,
        a_cap: int | None,
        r_cap: int | None,
        lam_a: float,
        lam_r: float,
        cell_bytes: int,
        *,
        bounds: Any = None,
        rounding: str = "floor",
    ) -> Any:
        nonlocal checked_nodes
        out = orig_lag(
            probs, b_cap, a_cap, r_cap, lam_a, lam_r, cell_bytes, bounds=bounds, rounding=rounding
        )
        if rounding == "floor" and out is not None:
            checked_nodes += 1
            true_node_opt = _node_bf_opt(probs, bounds, b_cap, a_cap, r_cap)
            assert out[1] <= true_node_opt + 1e-10
        return out

    with mock.patch.object(planner_bb, "_lagrangian_dp", side_effect=_checked_lag):
        res_bb = plan(bank_bb, bud_bb, kappa=kappa_bb, rho=0.0, cell_bytes=7)
    assert res_bb.provenance["bb_nodes"] >= 1 and checked_nodes >= 5
    assert res_bb.objective == pytest.approx(bf_obj, abs=1e-10)
    assert res_bb.provenance["dual_lower_bound"] <= bf_obj + 1e-10
    assert res_bb.provenance["dual_lower_bound"] <= res_bb.objective + 1e-10

    # 4d. Sweep non-exact cell_bytes on small MoE+PLE bank across B, A, R caps.
    moe_bank = _make_small_moe_ple_bank()
    moe_kappa = {"ple": 1.4, "lm_head": 2.2, "dense": 1.3, "experts": 1.0}
    for cb in (2, 7, 17, 64):
        for bud in (
            BudgetSpec(disk_budget_bytes=1433),
            BudgetSpec(disk_budget_bytes=1850, resident_cap_bytes=1100),
            BudgetSpec(disk_budget_bytes=1900, resident_cap_bytes=1150, read_cap_bytes_per_tok=530),
        ):
            bf_m = _brute_force_optimum(moe_bank, bud, kappa=moe_kappa, rho=0.5)
            assert bf_m is not None
            res_m = plan(moe_bank, bud, kappa=moe_kappa, rho=0.5, cell_bytes=cb)
            assert res_m.provenance["dual_lower_bound"] <= bf_m[0] + 1e-10
            assert res_m.provenance["dual_lower_bound"] <= res_m.objective + 1e-10


def test_f5_bb_exhaustion_preserves_siblings_and_distinguishes_infeasibility() -> None:
    """Finding 5 [P1]: B&B exhaustion preserves open siblings, never falsely certifies optimal or infeasible."""
    bank = CurveBank(
        "synth/bb-exhaust",
        "synth_dense",
        4,
        1000,
        tuple(
            Site(
                f"trunk_L{i:02d}",
                "trunk_l",
                "dense",
                (
                    SiteOption("a", "dense", 0, 10, 0, 1.0 + 0.01 * i, {"codec": "trellis-w15"}),
                    SiteOption("b", "dense", 10, 5, 0, 0.52 + 0.01 * i, {"codec": "affine"}),
                    SiteOption("c", "dense", 20, 0, 0, 0.0, {"codec": "raw"}),
                ),
                layer_idx=i,
            )
            for i in range(4)
        ),
    )
    bud = BudgetSpec(disk_budget_bytes=40, resident_cap_bytes=22)
    kappa = {"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0}
    bf = _brute_force_optimum(bank, bud, kappa=kappa, rho=0.0)
    assert bf is not None

    probs = _probs_of(bank)
    # Suboptimal feasible incumbent (1,1,1,1): b=40, a=20<=22, obj=2.14 > bf[0]=2.05.
    feas_subopt = planner_dp._eval_choices(probs, (1, 1, 1, 1))
    assert planner_dp._is_feasible(feas_subopt, 40, 22, None) and feas_subopt.obj > bf[0] + 0.01

    # 5a. With max_dp_calls=1, unexplored sibling MUST stay on heap and proven_optimal MUST be False.
    lb_root = planner_dp._eval_choices(probs, (2, 1, 1, 0))
    bb_exh = planner_bb._bounded_branch_and_bound(
        probs,
        40,
        22,
        None,
        1,
        incumbent=feas_subopt,
        root_lb_cand=lb_root,
        root_lb=bf[0],
        root_lam_a=0.0,
        root_lam_r=0.0,
        exact_cells=True,
        max_dp_calls=1,
    )
    assert bb_exh.exhausted is True and bb_exh.open_nodes >= 1
    assert bb_exh.proven_optimal is False and bb_exh.proven_infeasible is False
    assert bb_exh.lower_bound <= bf[0] + 1e-10
    assert bb_exh.best is not None and bb_exh.lower_bound <= bb_exh.best.obj + 1e-10

    # 5b. No incumbent + exhaustion with max_dp_calls=1 must NEVER claim proven_infeasible.
    bb_no_inc = planner_bb._bounded_branch_and_bound(
        probs,
        40,
        22,
        None,
        1,
        incumbent=None,
        root_lb_cand=lb_root,
        root_lb=bf[0],
        root_lam_a=0.0,
        root_lam_r=0.0,
        exact_cells=True,
        max_dp_calls=1,
    )
    assert bb_no_inc.exhausted is True and bb_no_inc.open_nodes >= 1
    assert bb_no_inc.proven_infeasible is False and bb_no_inc.proven_optimal is False

    # 5c. Through plan(): exhaustion with no incumbent raises SearchBudgetExhaustedError (NOT BudgetInfeasibleError)
    #     even though the feasible solution lives in the unexplored second sibling!
    exh_bank = CurveBank(
        "synth/exh-hidden-feas",
        "synth_dense",
        3,
        100,
        tuple(
            Site(
                f"trunk_L{i:02d}",
                "trunk_l",
                "dense",
                (
                    SiteOption("hi_r", "dense", 0, 0, 5, 0.0, {"codec": "trellis-w15"}),
                    SiteOption("hi_a", "dense", 0, 5, 0, 0.1, {"codec": "affine"}),
                    SiteOption("feas", "dense", 0, 2, 2, 1.0, {"codec": "raw"}),
                ),
                layer_idx=i,
            )
            for i in range(3)
        ),
    )
    exh_bud = BudgetSpec(disk_budget_bytes=0, resident_cap_bytes=6, read_cap_bytes_per_tok=6)
    exh_probs = _probs_of(exh_bank)
    forced_empty_dual = planner_bb._DualResult(
        best_feas=None,
        lb_cand=planner_dp._eval_choices(exh_probs, (1, 1, 1)),
        lower_bound=0.3,
        lam_a=0.0,
        lam_r=0.0,
        proven_infeasible=False,
        dp_calls=1,
    )
    with (
        mock.patch(
            "erallm_quant.planner.solve._solve_dual_and_repair", return_value=forced_empty_dual
        ),
        pytest.raises(SearchBudgetExhaustedError),
    ):
        plan(exh_bank, exh_bud, rho=0.0, cell_bytes=1, max_bb_dp_calls=1)

    res_exh_ok = plan(exh_bank, exh_bud, rho=0.0, cell_bytes=1)
    assert res_exh_ok.objective == pytest.approx(3.0, abs=1e-10)
    assert res_exh_ok.provenance["optimality_certified"] is True

    # Also verify unmocked plan() on a real 35-node B&B problem with max_bb_dp_calls=2 returns
    # a feasible plan with optimality_certified=False, search_exhausted=True, open_bb_nodes>=1!
    bb_hard = _make_nonaligned_bb_bank()
    bud_hard = BudgetSpec(disk_budget_bytes=62, resident_cap_bytes=120)
    res_part = plan(bb_hard, bud_hard, rho=0.0, cell_bytes=7, max_bb_dp_calls=2)
    assert res_part.provenance["optimality_certified"] is False
    assert res_part.provenance["search_exhausted"] is True
    assert res_part.provenance["open_bb_nodes"] >= 1
    assert res_part.provenance["dual_lower_bound"] <= res_part.objective + 1e-10

    res_full = plan(bb_hard, bud_hard, rho=0.0, cell_bytes=7)
    assert res_full.provenance["optimality_certified"] is True
    assert res_full.provenance["open_bb_nodes"] == 0
    assert res_full.provenance["search_exhausted"] is False
    assert res_part.provenance["dual_lower_bound"] <= res_full.objective + 1e-10

    # 5d. Truly infeasible joint (B, A, R) problem where entire tree is pruned still raises BudgetInfeasibleError.
    infeas_bank = CurveBank(
        "synth/truly-infeas",
        "synth_dense",
        2,
        100,
        (
            Site(
                "trunk_L00",
                "trunk_l",
                "dense",
                (
                    SiteOption("x0", "dense", 0, 10, 0, 0.2, {"codec": "affine"}),
                    SiteOption("x1", "dense", 0, 0, 10, 0.1, {"codec": "raw"}),
                ),
                layer_idx=0,
            ),
            Site(
                "trunk_L01",
                "trunk_l",
                "dense",
                (
                    SiteOption("y0", "dense", 0, 10, 0, 0.2, {"codec": "affine"}),
                    SiteOption("y1", "dense", 0, 0, 10, 0.1, {"codec": "raw"}),
                ),
                layer_idx=1,
            ),
        ),
    )
    with pytest.raises(BudgetInfeasibleError):
        plan(
            infeas_bank,
            BudgetSpec(disk_budget_bytes=0, resident_cap_bytes=5, read_cap_bytes_per_tok=5),
            cell_bytes=1,
        )


def test_f6_nnls_scale_relative_tolerance_recovers_small_signals() -> None:
    """Finding 6 [P2]: scale-relative NNLS recovers kappa=1.0 when X=y=1e-8 (and across wide scales)."""
    x_tiny = np.array([[1e-8]], dtype=np.float64)
    y_tiny = np.array([1e-8], dtype=np.float64)
    sol = solve_nnls_exact(x_tiny, y_tiny)
    assert sol.shape == (1,) and float(sol[0]) == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    assert float(solve_nnls_exact(x_tiny, -y_tiny)[0]) == 0.0

    a_base = np.array([[1.0, 0.2, 0.0], [0.1, 1.5, 0.3], [0.0, 0.4, 2.0], [0.5, 0.5, 0.5]])
    true_k = np.array([1.25, 0.0, 2.75], dtype=np.float64)
    y_base = a_base @ true_k
    for scale in (1e-12, 1e-8, 1.0, 1e6):
        np.testing.assert_allclose(
            solve_nnls_exact(scale * a_base, scale * y_base), true_k, rtol=1e-7, atol=1e-7
        )

    bank = _make_small_moe_ple_bank()
    obs = (
        ProbeObservation("p_ple", 1e-8, {"ple": 1e-8}),
        ProbeObservation("p_lm", 2e-8, {"lm_head": 1e-8}),
    )
    fit = fit_group_kappas(bank, obs, rho=0.0)
    assert fit.kappa["ple"] == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    assert fit.kappa["lm_head"] == pytest.approx(2.0, rel=1e-9, abs=1e-9)


def test_f7_explicit_codec_vectors_conflict_with_bf16_prefix_layers(tmp_path: Path) -> None:
    """Finding 7 [P2]: nonzero bf16_prefix_layers disagreeing with trunk_codecs/aux_codecs fails closed."""
    with pytest.raises(
        ValueError, match=r"trunk_codecs\[0\]='affine' conflicts with bf16_prefix_layers=1"
    ):
        DenseExportPolicy(
            norm_convention="zero_centred", bf16_prefix_layers=1, trunk_codecs=("affine", "raw")
        )
    with pytest.raises(
        ValueError, match=r"aux_codecs\[1\]='affine' conflicts with bf16_prefix_layers=2"
    ):
        DenseExportPolicy(
            norm_convention="zero_centred", bf16_prefix_layers=2, aux_codecs=("raw", "affine")
        )
    with pytest.raises(ValueError, match=r"bf16_prefix_layers=3 exceeds len\(trunk_codecs\)=2"):
        DenseExportPolicy(
            norm_convention="zero_centred", bf16_prefix_layers=3, trunk_codecs=("raw", "raw")
        )

    pol_ok = DenseExportPolicy(
        norm_convention="zero_centred",
        bf16_prefix_layers=1,
        trunk_codecs=("raw", "affine"),
        aux_codecs=("raw", "affine"),
    )
    assert pol_ok.layer_trunk_codec(0) == "raw" and pol_ok.layer_trunk_codec(1) == "affine"

    site_p, _sv = _make_site(tmp_path, name="f7_site")
    bank = _make_small_moe_ple_bank()
    alloc_plan = plan(bank, BudgetSpec(disk_budget_bytes=1650), rho=0.5, cell_bytes=1)
    assert alloc_plan.trunk_codecs == ("affine", "affine")
    bad_v3 = _base_v3_raw(alloc_plan.to_recipe_planner_section(), n_layers=2)
    bad_v3["dense"]["bf16_prefix_layers"] = 1
    with pytest.raises(ValueError, match=r"conflicts with dense\.bf16_prefix_layers=1"):
        parse_config(bad_v3, site=site_p)

    tc = _synthetic_text_cfg()
    with pytest.raises(ValueError, match="conflicts with bf16_prefix_layers=1"):
        export.expected_affine_specs(tc, bf16_prefix_layers=1, trunk_codecs=("affine", "raw"))


def test_f8_plan_bank_cli_json_roundtrips_directly_into_schema_v3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 8 [P2]: plan-bank --json planner section loads directly into schema_version=3 without rewriting."""
    monkeypatch.delenv("ERALLM_QUANT_SITE", raising=False)
    site_p, _sv = _make_site(tmp_path, name="f8_site")
    bank = _make_small_moe_ple_bank()
    bank_p = tmp_path / "bank.json"
    bank.save(bank_p)

    rc = cli.main(
        [
            "plan-bank",
            "--bank",
            str(bank_p),
            "--bpw",
            "3.7",
            "--rho",
            "0.5",
            "--cell-bytes",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert set(cli_payload) == {"planner", "metadata"}
    direct = plan(bank, BudgetSpec.from_bpw(bank.total_params, 3.7), rho=0.5, cell_bytes=1)
    assert cli_payload["planner"] == direct.to_recipe_planner_section()

    raw_v3 = _base_v3_raw(cli_payload["planner"], n_layers=2)
    cfg_v3 = parse_config(raw_v3, site=site_p)
    assert cfg_v3.planner is not None
    assert cfg_v3.planner.to_dict() == cli_payload["planner"]
    assert cfg_v3.experts.units_by_layer == direct.units_by_layer
    assert cfg_v3.dense.trunk_codecs == direct.trunk_codecs
    assert cfg_v3.dense.aux_codecs == direct.aux_codecs
    assert cfg_v3.dense.lm_head_codec == direct.lm_head_codec
    assert cfg_v3.dense.ple_bits == direct.ple_bits
    assert cfg_v3.dense.embed_bits == direct.embed_bits


def test_f9_tagged_provenance_streaming_and_v1_v2_freeze(tmp_path: Path) -> None:
    """Finding 9 [P2]: tagged provenance supports streaming plans (zero bank_sha256) while v1/v2 stay frozen."""
    site_p, _sv = _make_site(tmp_path, name="f9_site")
    plan_sha, stream_sha, bank_sha = "1" * 64, "2" * 64, "3" * 64

    stream_section = {
        "plan_sha256": plan_sha,
        "provenance_kind": "streaming",
        "provenance_sha256": stream_sha,
        "units_by_layer": [256, 320],
        "trunk_codecs": ["affine", "trellis-w15"],
        "aux_codecs": ["affine", "affine"],
        "lm_head_codec": "affine",
        "embed_codec": "affine",
        "embed_bits": 8,
        "ple_bits": 4,
        "kappa": {"ple": 1.0, "lm_head": 1.0, "dense": 1.0, "experts": 1.0},
        "rho": 0.0,
        "budget_caps": {
            "disk_budget_bytes": 1850,
            "resident_cap_bytes": None,
            "read_cap_bytes_per_tok": None,
        },
    }
    cfg_stream = parse_config(_base_v3_raw(stream_section, n_layers=2), site=site_p)
    assert cfg_stream.planner is not None
    assert cfg_stream.planner.provenance_kind == "streaming"
    assert cfg_stream.planner.provenance_sha256 == stream_sha
    assert cfg_stream.planner.bank_sha256 is None
    assert cfg_stream.planner.tagged_provenance_digest == f"streaming:{stream_sha}"
    assert cfg_stream.policy_summary()["provenance_kind"] == "streaming"
    assert cfg_stream.policy_summary()["bank_sha256"] is None
    assert parse_config(cfg_stream.to_dict(), site=site_p).fingerprint() == cfg_stream.fingerprint()

    legacy_pl = PlannerConfig(plan_sha256=plan_sha, bank_sha256=bank_sha)
    assert legacy_pl.provenance_kind == "curve_bank"
    assert legacy_pl.provenance_sha256 == bank_sha and legacy_pl.bank_sha256 == bank_sha
    assert legacy_pl.tagged_provenance_digest == f"curve_bank:{bank_sha}"

    with pytest.raises(ValueError, match="bank_sha256 must be null"):
        PlannerConfig(
            plan_sha256=plan_sha,
            provenance_kind="streaming",
            provenance_sha256=stream_sha,
            bank_sha256=bank_sha,
        )
    with pytest.raises(ValueError, match="bank_sha256 cannot be used"):
        PlannerConfig(plan_sha256=plan_sha, provenance_kind="streaming", bank_sha256=bank_sha)
    with pytest.raises(ValueError, match=r"conflicts with planner\.provenance_sha256"):
        PlannerConfig(
            plan_sha256=plan_sha,
            provenance_kind="curve_bank",
            provenance_sha256=stream_sha,
            bank_sha256=bank_sha,
        )
    with pytest.raises(ValueError, match="provenance_kind='bad'"):
        PlannerConfig(plan_sha256=plan_sha, provenance_kind="bad", provenance_sha256=stream_sha)
    with pytest.raises(ValueError, match="provenance_sha256"):
        PlannerConfig(plan_sha256=plan_sha)

    expected_v2_fps = {
        "3.3bpw": "9a1f447eeaa4cd021914fcf51630474ba24b621a91bc28f7fbf2d7ac57ce77e5",
        "4.2bpw": "f6f4bf76be16aa3ce2120889765adfc17de83fb76511bca2442c86413f2e14d8",
        "5.1bpw": "1dae0ddb4f5d49faa5cda0a436427442aae8a2ee5d604cbf2d2106890ae0bd03",
        "6.1bpw": "5449939c17e1729c5a0798f48e76a23dd750656148f28b62b2b04e76d7d064bf",
    }
    for spec in UNIFIED_POLICY_TABLE:
        assert spec.fingerprint() == expected_v2_fps[spec.variant]
    raw_v1 = json.loads((PRESETS_DIR / "4.2bpw.json").read_text(encoding="utf-8"))
    cfg_v1 = parse_config(raw_v1, site=site_p)
    assert "planner" not in cfg_v1.to_dict()
    assert "embed_codec" not in cfg_v1.to_dict()["dense"]
