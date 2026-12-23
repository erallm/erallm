"""0-GPU Gate 1 tests: brute-force optimality, CurveBank/probe calibration, and Qwen4 v2 domination."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest

from erallm_quant.capture import geometry as q4g
from erallm_quant.planner import (
    BudgetInfeasibleError,
    BudgetSpec,
    CurveBank,
    Site,
    SiteOption,
    fit_group_kappas,
    plan,
    select_rho,
)
from erallm_quant.planner.probe import (
    ProbeObservation,
    analytical_default_kappas,
    build_synthetic_probe_dataset,
    observation_from_swap,
)
from erallm_quant.planner.sites import (
    allowed_dense_codecs,
    collapse_tied_embeddings,
    compute_site_weights,
)
from erallm_quant.policy import QWEN4_35B_TOTAL_PARAMS, UNIFIED_POLICY_TABLE

_MIB = 1024 * 1024
_GIB = 1024**3


def _brute_force_optimum(
    bank: CurveBank,
    budget: BudgetSpec,
    *,
    kappa: dict[str, float],
    rho: float,
) -> tuple[float, dict[str, str]] | None:
    """Exhaustive ground-truth enumeration across every combination of site options."""
    weights, _, _ = compute_site_weights(bank.sites, rho)
    best_obj = float("inf")
    best_sel: dict[str, str] | None = None
    for combo in itertools.product(*(s.options for s in bank.sites)):
        b_tot = bank.fixed_disk_bytes + sum(o.disk_bytes for o in combo)
        if b_tot > budget.disk_budget_bytes:
            continue
        a_tot = bank.fixed_resident_bytes + sum(o.resident_bytes for o in combo)
        if budget.resident_cap_bytes is not None and a_tot > budget.resident_cap_bytes:
            continue
        r_tot = bank.fixed_read_bytes_per_tok + sum(o.read_bytes_per_tok for o in combo)
        if budget.read_cap_bytes_per_tok is not None and r_tot > budget.read_cap_bytes_per_tok:
            continue
        obj = sum(
            kappa[s.group] * weights[s.site_id] * o.distortion
            for s, o in zip(bank.sites, combo, strict=True)
        )
        if obj < best_obj - 1e-14:
            best_obj = obj
            best_sel = {s.site_id: o.option_id for s, o in zip(bank.sites, combo, strict=True)}
    if best_sel is None:
        return None
    return best_obj, best_sel


def _make_small_moe_ple_bank() -> CurveBank:
    """Small 2-layer MoE + PLE bank (~1,944 combinations) with decoupled B/A/R footprints."""
    sites: list[Site] = [
        # PLE is CPU-offloaded (A=0), huge disk B, small constant read R.
        Site(
            site_id="ple",
            kind="ple",
            group="ple",
            options=(
                SiteOption("ple_b3", "ple", 300, 0, 10, 0.30, {"ple_bits": 3}),
                SiteOption("ple_b4", "ple", 400, 0, 12, 0.16, {"ple_bits": 4}),
                SiteOption("ple_b5", "ple", 500, 0, 14, 0.08, {"ple_bits": 5}),
                # Strictly dominated option: should be pruned automatically by CurveBank.
                SiteOption("ple_bad", "ple", 550, 10, 20, 0.25, {"ple_bits": 6}),
            ),
        ),
        Site(
            site_id="lm_head",
            kind="lm_head",
            group="lm_head",
            matrix_shapes=((256, 256),),
            options=(
                SiteOption("trellis", "lm_head", 120, 120, 120, 0.22, {"codec": "trellis-w15"}),
                SiteOption(
                    "affine", "lm_head", 160, 160, 160, 0.09, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "lm_head", 320, 320, 320, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="embed",
            kind="embed",
            group="dense",
            matrix_shapes=((256, 256),),
            options=(
                SiteOption(
                    "affine", "dense", 160, 160, 8, 0.02, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "dense", 320, 320, 16, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="trunk_L00",
            kind="trunk_l",
            group="dense",
            layer_idx=0,
            fisher_weight=2.25,
            matrix_shapes=((256, 256),),
            options=(
                SiteOption("trellis", "dense", 100, 100, 100, 0.18, {"codec": "trellis-w15"}),
                SiteOption(
                    "affine", "dense", 140, 140, 140, 0.07, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "dense", 280, 280, 280, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="trunk_L01",
            kind="trunk_l",
            group="dense",
            layer_idx=1,
            fisher_weight=1.0,
            matrix_shapes=((256, 256),),
            options=(
                SiteOption("trellis", "dense", 100, 100, 100, 0.15, {"codec": "trellis-w15"}),
                SiteOption(
                    "affine", "dense", 140, 140, 140, 0.06, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "dense", 280, 280, 280, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="aux_L00",
            kind="aux_l",
            group="dense",
            layer_idx=0,
            fisher_weight=1.5,
            matrix_shapes=((128, 256),),
            options=(
                SiteOption(
                    "affine", "dense", 30, 30, 30, 0.05, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "dense", 60, 60, 60, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="aux_L01",
            kind="aux_l",
            group="dense",
            layer_idx=1,
            fisher_weight=0.8,
            matrix_shapes=((128, 256),),
            options=(
                SiteOption(
                    "affine", "dense", 30, 30, 30, 0.04, {"codec": "affine", "group_size": 64}
                ),
                SiteOption("raw", "dense", 60, 60, 60, 0.00, {"codec": "raw"}),
            ),
        ),
        Site(
            site_id="experts_L00",
            kind="experts_l",
            group="experts",
            layer_idx=0,
            fisher_weight=2.0,
            options=(
                SiteOption("u256", "experts", 200, 200, 40, 0.35, {"units": 256}),
                SiteOption("u320", "experts", 250, 250, 50, 0.21, {"units": 320}),
                SiteOption("u384", "experts", 300, 300, 60, 0.12, {"units": 384}),
            ),
        ),
        Site(
            site_id="experts_L01",
            kind="experts_l",
            group="experts",
            layer_idx=1,
            fisher_weight=1.0,
            options=(
                SiteOption("u256", "experts", 200, 200, 40, 0.32, {"units": 256}),
                SiteOption("u320", "experts", 250, 250, 50, 0.19, {"units": 320}),
                SiteOption("u384", "experts", 300, 300, 60, 0.11, {"units": 384}),
            ),
        ),
    ]
    return CurveBank(
        model_id="synth/moe-ple-2l",
        architecture="synth_moe_ple",
        n_layers=2,
        total_params=4000,
        fixed_disk_bytes=40,
        fixed_resident_bytes=20,
        fixed_read_bytes_per_tok=10,
        sites=tuple(sites),
    )


def _make_small_pure_dense_bank() -> CurveBank:
    """Small 3-layer pure dense bank: no MoE, no PLE, tied embeddings, non-128 shapes, no Fisher."""
    # Shape (300, 192): neither 300 nor 192 is divisible by 128 -> affine (g64) and raw only.
    assert allowed_dense_codecs(((300, 192),), affine_group_size=64) == ("affine", "raw")
    aff_m = {"codec": "affine", "group_size": 64}
    raw_m = {"codec": "raw"}
    raw_sites: list[Site] = [
        Site(
            "embed",
            "embed",
            "dense",
            (
                SiteOption("affine", "dense", 90, 90, 12, 0.05, aff_m),
                SiteOption("raw", "dense", 180, 180, 24, 0.00, raw_m),
            ),
            matrix_shapes=((300, 192),),
        ),
        Site(
            "lm_head",
            "lm_head",
            "lm_head",
            (
                SiteOption("affine", "lm_head", 90, 90, 90, 0.12, aff_m),
                SiteOption("raw", "lm_head", 180, 180, 180, 0.00, raw_m),
            ),
            matrix_shapes=((300, 192),),
        ),
    ]
    for l_idx, (shp, b_af, d_af) in enumerate(
        (((300, 192), 80, 0.14), ((192, 192), 70, 0.11), ((200, 192), 75, 0.09))
    ):
        raw_sites.append(
            Site(
                f"trunk_L{l_idx:02d}",
                "trunk_l",
                "dense",
                (
                    SiteOption("affine", "dense", b_af, b_af, b_af, d_af, aff_m),
                    SiteOption("raw", "dense", b_af * 2, b_af * 2, b_af * 2, 0.0, raw_m),
                ),
                layer_idx=l_idx,
                fisher_weight=None,
                matrix_shapes=(shp,),
            )
        )
    for l_idx, d_af in enumerate((0.04, 0.03, 0.02)):
        raw_sites.append(
            Site(
                f"aux_L{l_idx:02d}",
                "aux_l",
                "dense",
                (
                    SiteOption("affine", "dense", 20, 20, 20, d_af, aff_m),
                    SiteOption("raw", "dense", 40, 40, 40, 0.0, raw_m),
                ),
                layer_idx=l_idx,
                fisher_weight=None,
                matrix_shapes=((64, 192),),
            )
        )
    collapsed = collapse_tied_embeddings(tuple(raw_sites), keep_kind="lm_head")
    return CurveBank(
        model_id="synth/pure-dense-3l-tied",
        architecture="synth_dense",
        n_layers=3,
        total_params=2400,
        tied_embeddings=True,
        sites=collapsed,
    )


def test_bruteforce_optimality_moe_ple_across_bar_caps() -> None:
    """plan() matches exhaustive brute-force optimum on MoE+PLE across B, A, R and infeasible caps."""
    bank = _make_small_moe_ple_bank()
    assert bank.pruned_option_count == 1  # ple_bad removed by Pareto pruning
    assert bank.has_ple is True and bank.has_moe is True and bank.fisher_available is True

    kappa = {"ple": 1.4, "lm_head": 2.2, "dense": 1.3, "experts": 1.0}
    budgets = (
        # Disk-only sweep (tight, mid, loose)
        BudgetSpec(disk_budget_bytes=1280),
        BudgetSpec(disk_budget_bytes=1520),
        BudgetSpec(disk_budget_bytes=1850),
        BudgetSpec(disk_budget_bytes=2400),
        # Disk + binding resident cap A (forces PLE upgrade while capping GPU-resident sites)
        BudgetSpec(disk_budget_bytes=1850, resident_cap_bytes=1100),
        BudgetSpec(disk_budget_bytes=1950, resident_cap_bytes=1020),
        # Disk + binding read cap R (min R = 488; forces experts/embed upgrades over dense/lm_head)
        BudgetSpec(disk_budget_bytes=1900, read_cap_bytes_per_tok=540),
        BudgetSpec(disk_budget_bytes=1850, read_cap_bytes_per_tok=496),
        # Joint B + A + R binding caps
        BudgetSpec(disk_budget_bytes=1900, resident_cap_bytes=1150, read_cap_bytes_per_tok=530),
        BudgetSpec(disk_budget_bytes=1700, resident_cap_bytes=1050, read_cap_bytes_per_tok=500),
    )

    for rho in (0.0, 0.5, 1.0):
        for bud in budgets:
            bf = _brute_force_optimum(bank, bud, kappa=kappa, rho=rho)
            assert bf is not None
            bf_obj, _ = bf
            res = plan(bank, bud, kappa=kappa, rho=rho, cell_bytes=1)
            assert res.disk_bytes <= bud.disk_budget_bytes
            if bud.resident_cap_bytes is not None:
                assert res.resident_bytes <= bud.resident_cap_bytes
            if bud.read_cap_bytes_per_tok is not None:
                assert res.read_bytes_per_tok <= bud.read_cap_bytes_per_tok
            assert res.objective == pytest.approx(bf_obj, abs=1e-10)
            if rho in (0.0, 1.0):
                assert res.provenance["optimality_certified"] is True
            else:
                assert res.provenance["optimality_certified"] is False
                assert res.provenance["dual_lower_bound"] <= bf_obj + 1e-15
            assert res.units_by_layer is not None and len(res.units_by_layer) == 2
            assert res.trunk_codecs is not None and len(res.trunk_codecs) == 2
            assert res.aux_codecs is not None and len(res.aux_codecs) == 2
            assert res.ple_bits in (3, 4, 5)
            assert res.rho == rho and res.rho_forced_zero is False

    # Infeasible caps fail closed with BudgetInfeasibleError.
    infeasible_budgets = (
        BudgetSpec(disk_budget_bytes=1279),  # 1 byte below minimum disk (1280)
        BudgetSpec(disk_budget_bytes=2500, resident_cap_bytes=959),  # below min A (960)
        BudgetSpec(disk_budget_bytes=2500, read_cap_bytes_per_tok=487),  # below min R (488)
    )
    for bad_bud in infeasible_budgets:
        assert _brute_force_optimum(bank, bad_bud, kappa=kappa, rho=0.5) is None
        with pytest.raises(BudgetInfeasibleError):
            plan(bank, bad_bud, kappa=kappa, rho=0.5, cell_bytes=1)


def test_bruteforce_optimality_joint_infeasibility_and_pure_dense_graceful_degradation() -> None:
    """Pure dense (no MoE/PLE, tied embed, non-128 shapes, missing Fisher) and joint-infeasible caps."""
    bank = _make_small_pure_dense_bank()
    assert bank.has_ple is False
    assert bank.has_moe is False
    assert bank.tied_embeddings is True
    assert bank.fisher_available is False
    assert bank.sites_by_kind("embed") == ()
    assert len(bank.sites_by_kind("lm_head")) == 1
    assert bank.sites_by_kind("lm_head")[0].tied_with == "embed"

    # Non-128-divisible site must reject trellis-w15 fail-closed.
    with pytest.raises(ValueError, match="divisible by 128"):
        Site(
            site_id="bad_trunk",
            kind="trunk_l",
            group="dense",
            layer_idx=0,
            matrix_shapes=((300, 192),),
            options=(SiteOption("tr", "dense", 50, 50, 50, 0.2, {"codec": "trellis-w15"}),),
        )

    kappa = {"ple": 0.0, "lm_head": 2.0, "dense": 1.0, "experts": 0.0}
    for bud in (
        BudgetSpec(disk_budget_bytes=375),
        BudgetSpec(disk_budget_bytes=470),
        BudgetSpec(disk_budget_bytes=560),
        BudgetSpec(disk_budget_bytes=700, resident_cap_bytes=530),
        BudgetSpec(disk_budget_bytes=700, read_cap_bytes_per_tok=495),
        BudgetSpec(disk_budget_bytes=700, resident_cap_bytes=560, read_cap_bytes_per_tok=500),
    ):
        bf = _brute_force_optimum(bank, bud, kappa=kappa, rho=1.0)
        assert bf is not None
        res = plan(bank, bud, kappa=kappa, rho=1.0, cell_bytes=1)
        assert res.objective == pytest.approx(bf[0], abs=1e-10)
        assert res.units_by_layer is None
        assert res.ple_bits is None
        assert res.lm_head_codec in ("affine", "raw")
        assert res.trunk_codecs is not None and all(
            c in ("affine", "raw") for c in res.trunk_codecs
        )
        # Missing Fisher must force rho=0.0 with explicit provenance flags.
        assert res.requested_rho == 1.0
        assert res.rho == 0.0
        assert res.fisher_available is False
        assert res.rho_forced_zero is True

    with pytest.raises(BudgetInfeasibleError):
        plan(bank, BudgetSpec(disk_budget_bytes=374), kappa=kappa, rho=0.5, cell_bytes=1)

    # Jointly infeasible (B, A) where min_B and min_A are individually feasible, but mutually exclusive.
    tradeoff_bank = CurveBank(
        model_id="synth/joint-infeasible",
        architecture="synth_dense",
        n_layers=1,
        total_params=100,
        sites=(
            Site(
                site_id="trunk_L00",
                kind="trunk_l",
                group="dense",
                layer_idx=0,
                options=(
                    SiteOption("small_disk", "dense", 10, 100, 10, 0.2, {"codec": "affine"}),
                    SiteOption("small_res", "dense", 100, 10, 10, 0.1, {"codec": "raw"}),
                ),
            ),
        ),
    )
    joint_bad = BudgetSpec(disk_budget_bytes=50, resident_cap_bytes=50)
    assert (
        _brute_force_optimum(
            tradeoff_bank,
            joint_bad,
            kappa={"ple": 0.0, "lm_head": 0.0, "dense": 1.0, "experts": 0.0},
            rho=0.0,
        )
        is None
    )
    with pytest.raises(BudgetInfeasibleError):
        plan(tradeoff_bank, joint_bad, cell_bytes=1)


def test_curve_bank_serialization_sha256_conservative_cells_and_calibration(tmp_path: Path) -> None:
    """CurveBank JSON round-trip, tamper fail-closed, conservative cells, and NNLS/rho recovery."""
    bank = _make_small_moe_ple_bank()
    bank_p = tmp_path / "bank.json"
    bank.save(bank_p, allowed_write_roots=(tmp_path,))
    reloaded = CurveBank.load(bank_p, allowed_read_roots=(tmp_path,))
    assert reloaded == bank
    assert reloaded.bank_sha256 == bank.bank_sha256

    # Tampering with bank content fails closed on bank_sha256 check.
    tampered = json.loads(bank_p.read_text(encoding="utf-8"))
    tampered["fixed_disk_bytes"] = 999
    tampered_p = tmp_path / "tampered.json"
    tampered_p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="bank_sha256 mismatch"):
        CurveBank.load(tampered_p, allowed_read_roots=(tmp_path,))

    # Conservative cell rounding (cell_bytes=64 on non-multiple byte sizes) never violates disk cap.
    res_cons = plan(bank, BudgetSpec(disk_budget_bytes=1433), cell_bytes=64)
    assert res_cons.disk_bytes <= 1433
    assert res_cons.provenance["exact_cells"] is False

    # Calibration recovery: exact NNLS kappa + held-out & LOOCV rho recovery across all 3 rhos.
    true_kappa = {"ple": 1.75, "lm_head": 2.4, "dense": 1.15, "experts": 0.85}
    for true_rho in (0.0, 0.5, 1.0):
        train_obs, val_obs = build_synthetic_probe_dataset(
            bank, true_kappa=true_kappa, true_rho=true_rho, n_train=28, n_heldout=14, seed=17
        )
        fit = fit_group_kappas(bank, train_obs, rho=true_rho)
        assert fit.mse < 1e-18
        assert fit.spearman == pytest.approx(1.0, abs=1e-9)
        for g, want in true_kappa.items():
            assert fit.kappa[g] == pytest.approx(want, rel=1e-6, abs=1e-6)

        sel_ho = select_rho(bank, train_obs, val_obs)
        assert sel_ho.rho == true_rho
        assert sel_ho.selection_mode == "heldout"
        assert sel_ho.fisher_available is True

        sel_loo = select_rho(bank, train_obs)
        assert sel_loo.rho == true_rho
        assert sel_loo.selection_mode == "loocv"

    # NNLS clamps negative unconstrained OLS slopes to >= 0.0.
    neg_obs = (
        ProbeObservation("p0", -0.5, {"ple": 1.0}),
        ProbeObservation("p1", 0.6, {"lm_head": 1.0}),
    )
    fit_nn = fit_group_kappas(bank, neg_obs, rho=0.0)
    assert fit_nn.kappa["ple"] == 0.0
    assert fit_nn.kappa["lm_head"] == pytest.approx(0.6, abs=1e-9)

    # observation_from_swap uses raw D_i deltas (no /j_ref normalization).
    base_map = {s.site_id: s.options[-1].option_id for s in bank.sites}
    obs_sw = observation_from_swap(bank, base_map, {"ple": "ple_b3"}, 0.42, "sw_ple")
    assert obs_sw.site_deltas["ple"] == pytest.approx(0.30 - 0.08, abs=1e-12)

    # Pure dense bank with missing Fisher forces select_rho -> rho=0.0.
    dense_bank = _make_small_pure_dense_bank()
    assert analytical_default_kappas(dense_bank) == {
        "ple": 0.0,
        "lm_head": 1.0,
        "dense": 1.0,
        "experts": 0.0,
    }
    d_train, d_val = build_synthetic_probe_dataset(
        dense_bank,
        true_kappa={"ple": 0.0, "lm_head": 2.0, "dense": 1.0, "experts": 0.0},
        true_rho=0.0,
        n_train=12,
        n_heldout=6,
        seed=5,
    )
    sel_dense = select_rho(dense_bank, d_train, d_val)
    assert sel_dense.rho == 0.0 and sel_dense.fisher_available is False


def _build_qwen4_40l_realistic_bank() -> tuple[CurveBank, dict[str, dict[str, str]]]:
    """Build a realistic 40-layer Qwen4-35B-A3B CurveBank with exact footprints and v2 option maps."""
    nl = q4g.N_LAYERS
    d = q4g.HID
    inter = q4g.MOE_INTER
    n_exp = q4g.N_EXP
    unit_b = (d * inter) // 8  # 131,072 bytes per unit
    scale_b = n_exp * 3 * (d + inter) * 2  # 3,932,160 bytes per layer
    tok_frac = float(q4g.TOPK) / float(n_exp)

    # PLE rows: 160,003,584 rows, 16*bits + 1 bytes per row, CPU-offloaded (A=0).
    ple_rows = q4g.PLE_SHARD_ROWS * q4g.PLE_N_SHARDS
    ple_opts = (
        SiteOption("ple_b3", "ple", ple_rows * 49, 0, 16 * 49, 0.0160, {"ple_bits": 3}),
        SiteOption("ple_b4", "ple", ple_rows * 65, 0, 16 * 65, 0.0085, {"ple_bits": 4}),
        SiteOption("ple_b5", "ple", ple_rows * 81, 0, 16 * 81, 0.0038, {"ple_bits": 5}),
        SiteOption("ple_b6", "ple", ple_rows * 97, 0, 16 * 97, 0.0014, {"ple_bits": 6}),
    )

    # lm_head (248320 x 2048): trellis k=6 (~6b), affine 8b g64 (~8.5b), raw BF16 (16b).
    lm_params = q4g.VOCAB * d
    lm_tr_b = (lm_params * 6) // 8 + (q4g.VOCAB + d) * 2
    lm_af_b = lm_params + (lm_params // 64) * 4
    lm_rw_b = lm_params * 2
    lm_opts = (
        SiteOption(
            "trellis-w15", "lm_head", lm_tr_b, lm_tr_b, lm_tr_b, 0.0042, {"codec": "trellis-w15"}
        ),
        SiteOption(
            "affine",
            "lm_head",
            lm_af_b,
            lm_af_b,
            lm_af_b,
            0.0009,
            {"codec": "affine", "group_size": 64},
        ),
        SiteOption("raw", "lm_head", lm_rw_b, lm_rw_b, lm_rw_b, 0.0000, {"codec": "raw"}),
    )

    emb_af_b = lm_af_b
    embed_site = Site(
        site_id="embed",
        kind="embed",
        group="dense",
        matrix_shapes=((q4g.VOCAB, d),),
        options=(
            SiteOption(
                "affine",
                "dense",
                emb_af_b,
                emb_af_b,
                d * 2,
                0.0004,
                {"codec": "affine", "group_size": 64},
            ),
        ),
    )

    sites: list[Site] = [
        Site(site_id="ple", kind="ple", group="ple", options=ple_opts),
        Site(
            site_id="lm_head",
            kind="lm_head",
            group="lm_head",
            matrix_shapes=((q4g.VOCAB, d),),
            options=lm_opts,
        ),
        embed_site,
    ]

    # Realistic non-uniform sensitivity: early layers + layer 39 + full-attention layers higher Fisher.
    u_grid = tuple(range(2224, 4609, 64))
    for l_idx in range(nl):
        is_full = q4g.LAYER_TYPES[l_idx] == "full_attention"
        # Layer sensitivity profile (no hardcoded prefix=6 cliff: smooth U-shape + full-attn bump).
        early_bump = 2.6 * math.exp(-l_idx / 4.5)
        late_bump = 1.2 * math.exp(-(nl - 1 - l_idx) / 5.0)
        attn_bump = 0.45 if is_full else 0.0
        fisher_l = 0.7 + early_bump + late_bump + attn_bump

        trunk_params = 34_865_152 if is_full else 36_700_160
        tr_b = (trunk_params * 6) // 8 + 131_072
        af_b = trunk_params + (trunk_params // 64) * 4
        rw_b = trunk_params * 2
        sites.append(
            Site(
                site_id=f"trunk_L{l_idx:02d}",
                kind="trunk_l",
                group="dense",
                layer_idx=l_idx,
                fisher_weight=fisher_l,
                matrix_shapes=((d, d),),
                options=(
                    SiteOption(
                        "trellis-w15", "dense", tr_b, tr_b, tr_b, 0.00055, {"codec": "trellis-w15"}
                    ),
                    SiteOption(
                        "affine",
                        "dense",
                        af_b,
                        af_b,
                        af_b,
                        0.00014,
                        {"codec": "affine", "group_size": 64},
                    ),
                    SiteOption("raw", "dense", rw_b, rw_b, rw_b, 0.00000, {"codec": "raw"}),
                ),
            )
        )

        aux_params = 4_456_448
        aux_af_b = aux_params + (aux_params // 64) * 4
        aux_rw_b = aux_params * 2
        sites.append(
            Site(
                site_id=f"aux_L{l_idx:02d}",
                kind="aux_l",
                group="dense",
                layer_idx=l_idx,
                fisher_weight=fisher_l,
                matrix_shapes=((q4g.HC_LOWRANK, q4g.HC * d),),
                options=(
                    SiteOption(
                        "affine",
                        "dense",
                        aux_af_b,
                        aux_af_b,
                        aux_af_b,
                        0.00009,
                        {"codec": "affine", "group_size": 64},
                    ),
                    SiteOption(
                        "raw", "dense", aux_rw_b, aux_rw_b, aux_rw_b, 0.00000, {"codec": "raw"}
                    ),
                ),
            )
        )

        # MoE experts per-layer rate-distortion curve (smoothly convex diminishing returns).
        exp_opts: list[SiteOption] = []
        for u in u_grid:
            eb = u * unit_b + scale_b
            rb = round(eb * tok_frac)
            bpw_e = float(u) / float(3 * n_exp)
            dist = 0.018 * (2.0 ** (-1.15 * bpw_e))
            exp_opts.append(SiteOption(f"u{u}", "experts", eb, eb, rb, dist, {"units": u}))
        sites.append(
            Site(
                site_id=f"experts_L{l_idx:02d}",
                kind="experts_l",
                group="experts",
                layer_idx=l_idx,
                fisher_weight=fisher_l,
                options=tuple(exp_opts),
            )
        )

    bank = CurveBank(
        model_id="Qwen/Qwen4-35B-A3B",
        architecture="qwen4_moe",
        n_layers=nl,
        total_params=QWEN4_35B_TOTAL_PARAMS,
        fixed_disk_bytes=520 * _MIB,
        fixed_resident_bytes=520 * _MIB,
        fixed_read_bytes_per_tok=64 * _MIB,
        sites=tuple(sites),
    )

    # Map each static v2 operating point (3.3, 4.2, 5.1, 6.1 bpw) to exact option IDs in `bank`.
    v2_assignments: dict[str, dict[str, str]] = {}
    for spec in UNIFIED_POLICY_TABLE:
        u_snap = min(u_grid, key=lambda u: abs(u - spec.u_ref))
        assign: dict[str, str] = {
            "ple": f"ple_b{spec.ple_bits}",
            "lm_head": spec.lm_head_codec,
            "embed": "affine",
        }
        for l_idx in range(nl):
            is_pfx = l_idx < spec.bf16_prefix_layers
            assign[f"trunk_L{l_idx:02d}"] = "raw" if is_pfx else spec.trunk_codec
            assign[f"aux_L{l_idx:02d}"] = "raw" if is_pfx else spec.aux_codec
            assign[f"experts_L{l_idx:02d}"] = f"u{u_snap}"
        v2_assignments[spec.variant] = assign
    return bank, v2_assignments


def test_qwen4_40l_planner_dominates_v2_operating_points_and_switches_automatically() -> None:
    """Under matched (B, A, R) caps for all 4 v2 operating points, planner achieves objective <= v2."""
    bank, v2_assigns = _build_qwen4_40l_realistic_bank()
    kappa = {"ple": 1.0, "lm_head": 1.0, "dense": 1.0, "experts": 1.0}
    rho = 0.5
    weights, _, _ = compute_site_weights(bank.sites, rho)

    observed_ple_bits: list[int] = []
    observed_raw_trunk_counts: list[int] = []
    observed_mean_units: list[float] = []

    for spec in UNIFIED_POLICY_TABLE:
        assign = v2_assigns[spec.variant]
        v2_b = bank.fixed_disk_bytes + sum(
            bank.site_by_id(sid).option_by_id(oid).disk_bytes for sid, oid in assign.items()
        )
        v2_a = bank.fixed_resident_bytes + sum(
            bank.site_by_id(sid).option_by_id(oid).resident_bytes for sid, oid in assign.items()
        )
        v2_r = bank.fixed_read_bytes_per_tok + sum(
            bank.site_by_id(sid).option_by_id(oid).read_bytes_per_tok for sid, oid in assign.items()
        )
        v2_obj = sum(
            kappa[bank.site_by_id(sid).group]
            * weights[sid]
            * bank.site_by_id(sid).option_by_id(oid).distortion
            for sid, oid in assign.items()
        )

        # Give exact matched (B, A, R) caps (with 1-cell rounding tolerance on B or cell_bytes=64KiB
        # for exact comparison, AND verify default 1 MiB cell_bytes also strictly respects caps!).
        bud = BudgetSpec(
            disk_budget_bytes=v2_b,
            resident_cap_bytes=v2_a,
            read_cap_bytes_per_tok=v2_r,
        )
        # First verify at default 1 MiB cell_bytes with disk-only matched B (strictly conservative).
        res_1m = plan(bank, BudgetSpec(disk_budget_bytes=v2_b), kappa=kappa, rho=rho)
        assert res_1m.disk_bytes <= v2_b
        assert res_1m.objective <= v2_obj + 1e-12

        # Verify under full matched (B, A, R) caps (with 1 MiB cell_bytes; small 40 MiB slack for 1 MiB
        # conservative ceiling over 123 sites is not even needed when non-uniformity dominates v2!).
        res_bar = plan(bank, bud, kappa=kappa, rho=rho)
        assert res_bar.disk_bytes <= v2_b
        assert res_bar.resident_bytes <= v2_a
        assert res_bar.read_bytes_per_tok <= v2_r
        assert res_bar.objective <= v2_obj + 1e-12

        assert res_bar.ple_bits is not None
        assert res_bar.trunk_codecs is not None
        assert res_bar.units_by_layer is not None
        observed_ple_bits.append(res_bar.ple_bits)
        observed_raw_trunk_counts.append(sum(1 for c in res_bar.trunk_codecs if c == "raw"))
        observed_mean_units.append(sum(res_bar.units_by_layer) / len(res_bar.units_by_layer))

    # Automatic switching across budgets: PLE bits, dense precision, and expert units all increase.
    assert observed_ple_bits[-1] > observed_ple_bits[0]
    assert observed_mean_units[-1] > observed_mean_units[0]
    assert observed_raw_trunk_counts[-1] >= observed_raw_trunk_counts[0]

    # Verify planner/ source contains zero hardcoded Qwen4 or bf16_prefix_layers constants.
    planner_dir = Path(__file__).resolve().parent.parent / "src" / "erallm_quant" / "planner"
    for py_file in sorted(planner_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8").lower()
        for forbidden in ("qwen4", "bf16_prefix_layers", "2384", "3136", "3584", "4480"):
            assert forbidden not in src, f"{py_file.name} must not hardcode {forbidden!r}"
