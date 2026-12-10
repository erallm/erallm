"""CPU regression tests for MCKP solver edge cases, strict-int guards, masking, symlinks, and CLI allocate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from erallm_quant import cli, cli_alloc, config, driver, mckp
from erallm_quant.config import PRESETS_DIR, SiteProfile, parse_config
from erallm_quant.mckp import solver as mckp_solver


def _make_site(
    scratch: Path, *, extra_read_roots: tuple[str, ...] = ()
) -> tuple[SiteProfile, Path]:
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": "mckp_reg_site",
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": [str(research), str(calib_dir), *extra_read_roots],
        "allowed_write_roots": [str(cand)],
        "allowed_cache_roots": [str(cache)],
        "allowed_lock_paths": [str(lock_p)],
        "forbidden_write_roots": [str(research), str(calib_dir)],
    }
    site_p = scratch / "site.json"
    site_p.write_text(json.dumps(site_obj, indent=2), encoding="utf-8")
    prof = SiteProfile(
        name=site_obj["name"],
        vars=tuple(sorted(site_obj["vars"].items())),
        allowed_read_roots=tuple(site_obj["allowed_read_roots"]),
        allowed_write_roots=tuple(site_obj["allowed_write_roots"]),
        allowed_cache_roots=tuple(site_obj["allowed_cache_roots"]),
        allowed_lock_paths=tuple(site_obj["allowed_lock_paths"]),
        forbidden_write_roots=tuple(site_obj["forbidden_write_roots"]),
    )
    return prof, site_p


def _write_synthetic_costs_and_fisher(
    costs_dir: Path,
    fisher_p: Path,
    *,
    grid_name: str,
    n_layers: int,
    n_exp: int = 256,
    seed: int = 123,
) -> None:
    rng = np.random.default_rng(seed)
    pairs = mckp.pair_grid_def(grid_name)[0]
    costs_dir.mkdir(parents=True, exist_ok=True)
    g_rms: dict[str, float] = {}
    for l_idx in range(n_layers):
        # Monotonic base costs favoring higher units with mild expert heterogeneity.
        u = np.array([2 * kg + kd for kg, kd in pairs], dtype=np.float64)
        base = np.exp(-0.15 * (u - u.min()))[None, :] * rng.uniform(0.5, 2.0, size=(n_exp, 1))
        e_in = base * rng.uniform(0.9, 1.1, size=(n_exp, len(pairs)))
        e_ood = base * rng.uniform(0.8, 1.3, size=(n_exp, len(pairs)))
        counts = rng.integers(64, 10000, size=(n_exp,), dtype=np.int64)
        np.savez(
            costs_dir / f"mckp_costs_L{l_idx:02d}.npz",
            e_in=e_in,
            e_ood=e_ood,
            sig_in=np.float64(float(e_in.mean())),
            sig_ood=np.float64(float(e_ood.mean())),
            pairs=np.array(pairs, dtype=np.int32),
            expert_tok_counts=counts,
            n_calib_tok=np.int64(8192),
        )
        g_rms[f"L{l_idx:02d}"] = float(0.8 + 0.05 * (l_idx % 7))
    fisher_p.parent.mkdir(parents=True, exist_ok=True)
    fisher_p.write_text(json.dumps({"layer_g_rms": g_rms}, indent=2), encoding="utf-8")


def test_mckp_mask_aware_large_comb_and_forbidden_greedy_escape() -> None:
    """Large-comb search preserves distinct per-expert masks at equal units; greedy escapes forbidden items."""
    # Case A: comb(P=18, k=6) = 18564 > 4096. Pairs 0 & 1 share u=12 with disjoint expert masks.
    pairs_a: tuple[tuple[int, int], ...] = (
        (4, 4),
        (5, 2),
        (5, 4),
        (6, 2),
        (5, 5),
        (6, 3),
        (6, 4),
        (7, 2),
        (6, 5),
        (7, 3),
        (6, 6),
        (7, 4),
        (7, 5),
        (8, 3),
        (7, 6),
        (8, 4),
        (8, 5),
        (8, 6),
    )
    n_exp_a = 12
    costs_a = np.full((n_exp_a, len(pairs_a)), mckp.INFEASIBLE_COST, dtype=np.float64)
    costs_a[:6, 0] = 0.10
    costs_a[6:, 1] = 0.50
    costs_a[:, 2:] = 0.01
    target_a = n_exp_a * 12

    sol_a = mckp._exact_feasibility_search_mckp(costs_a, pairs_a, target_a, max_groups=6)
    assert sol_a is not None
    ch_a, cost_a, ng_a = sol_a
    assert cost_a < mckp.INFEASIBLE_COST * 0.5
    assert sum(2 * kg + kd for kg, kd in ch_a) == target_a
    assert ng_a <= 6
    assert ch_a[:6] == [(4, 4)] * 6
    assert ch_a[6:] == [(5, 2)] * 6

    # Case B: greedy loop drops p0 at step 1 into a trap that hits forbidden 1e12,
    # while clean 3-group solution {p0, p1, p2} exists at cost 40.03 << 1e12.
    pairs_g: tuple[tuple[int, int], ...] = (
        (4, 4),
        (3, 4),
        (5, 4),
        (5, 2),
        (4, 5),
        (4, 3),
        (2, 4),
        (6, 4),
        (2, 5),
        (6, 3),
        (2, 3),
        (6, 5),
    )
    costs_g = np.full((4, len(pairs_g)), mckp.INFEASIBLE_COST, dtype=np.float64)
    costs_g[0, 0] = 0.01
    costs_g[0, 6] = 0.50
    costs_g[1, 1] = 0.01
    costs_g[1, 4] = 40.0
    costs_g[2, 2] = 0.01
    costs_g[2, 5] = 40.0
    costs_g[3, 3] = 0.01
    costs_g[3, 7] = 0.50
    costs_g[3, 0] = 40.0

    ch_g, cost_g, ng_g = mckp.enforce_max_groups_mckp(
        costs_g, pairs_g, target_units=48, max_groups=3
    )
    assert cost_g < mckp.INFEASIBLE_COST * 0.5
    assert cost_g == pytest.approx(40.03, abs=1e-9)
    assert sum(2 * kg + kd for kg, kd in ch_g) == 48
    assert ng_g <= 3


def test_mckp_rejects_bool_nonfinite_and_noninteger_budgets() -> None:
    """All 6 MCKP budget entry points reject bool, NaN/Inf, and float budgets with ValueError."""
    pairs = ((2, 2), (3, 3))
    costs = np.array([[1.0, 0.5], [1.2, 0.4]], dtype=np.float64)

    bad_budgets: list[Any] = [
        True,
        False,
        np.bool_(True),
        float("nan"),
        float("inf"),
        float("-inf"),
        12.9,
        12.0,
        np.float64(12.0),
        "12",
    ]
    for bad in bad_budgets:
        with pytest.raises(ValueError):
            mckp.solve_mckp_pairs_dp(costs, pairs, bad)
        with pytest.raises(ValueError):
            mckp.enforce_max_groups_mckp(costs, pairs, bad, max_groups=2)
        with pytest.raises(ValueError):
            mckp.solve_layer_mckp(costs, pairs, bad, max_groups=2)
        with pytest.raises(ValueError):
            mckp.solve_mckp_all_budgets_dp(costs, pairs, bad, 18)
        with pytest.raises(ValueError):
            mckp.solve_homologous_cross_layer([costs], pairs, [1.0], bad, 12, 12, 18, step=3)
        with pytest.raises(ValueError):
            mckp.solve_cross_layer_unit_allocation([costs], pairs, [1.0], bad, 12, 12, 18, step=3)

    for bad_mg in (True, False, 2.0, 2.5, float("nan")):
        with pytest.raises(ValueError):
            mckp.enforce_max_groups_mckp(costs, pairs, 12, max_groups=bad_mg)  # type: ignore[arg-type]

    ch1, c1, ng1 = mckp.enforce_max_groups_mckp(costs, pairs, 15, max_groups=2)
    ch2, c2, ng2 = mckp.enforce_max_groups_mckp(costs, pairs, np.int64(15), max_groups=np.int64(2))  # type: ignore[arg-type]
    assert (ch1, c1, ng1) == (ch2, c2, ng2)


def test_strict_int_rejects_bool_float_nonfinite_across_mckp_config_driver(tmp_path: Path) -> None:
    """parse_pool_u_range, units_by_layer_json, driver._normalize_layers_arg, EnvelopeSpec, and presets reject bad ints."""
    g_a = "grid_9pair_gu3to5_dn4to6"
    g_b = "grid_9pair_gu2to4_dn2to4"
    bad_pool_specs: list[Any] = [
        [[g_a, 12.9, 32, 16]],
        [[g_a, 16, 32.0, 16]],
        [[g_a, 16, 32, 16.5]],
        [[g_a, True, 32, 16]],
        [[g_a, 16, True, 16]],
        [[g_a, 16, 32, True]],
        [[g_a, False, 32, 16]],
        [[g_a, float("nan"), 32, 16]],
        [[g_a, 16, float("inf"), 16]],
        [[g_a, [12.9, 32]]],
        [[g_a, [True, 32]]],
        [[g_a, [False]]],
        [[g_a, [float("nan")]]],
        [[g_a, [float("inf")]]],
        [[g_a, [12.0]]],
        [[g_a, ["32"]]],
    ]
    for bad in bad_pool_specs:
        with pytest.raises(ValueError):
            mckp.parse_pool_u_range(bad)

    assert mckp.parse_pool_u_range([[g_a, 16, 32, 16]]) == [(g_a, [16, 32])]
    assert mckp.parse_pool_u_range([[g_a, [16, 32]]]) == [(g_a, [16, 32])]

    for tag, payload in (
        ("float_u", {"units_by_layer": [12.9, 16]}),
        ("bool_u", {"units_by_layer": [True, 16]}),
        ("float_pair", {"units_by_layer": [16, 16], "pairs": [[4.9, 4]]}),
        ("bool_pair", {"units_by_layer": [16, 16], "pairs": [[True, 4]]}),
    ):
        jp = tmp_path / f"ubl_{tag}.json"
        jp.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            mckp.resolve_units_vector(n_layers=2, units_by_layer_json=jp, pairs=((4, 4),))

    for bad_layers in ([0.9], [True], [False, 1], [float("nan")]):
        with pytest.raises(ValueError):
            driver._normalize_layers_arg(bad_layers, 4)  # type: ignore[arg-type]
    assert driver._normalize_layers_arg([0, 2], 4) == [0, 2]

    pairs = ((2, 2), (3, 3))
    arrs = {
        "e_in": np.array([[1.0, 0.5], [1.2, 0.4]], dtype=np.float64),
        "e_ood": np.array([[1.0, 0.5], [1.2, 0.4]], dtype=np.float64),
        "sig_in": 1.0,
        "sig_ood": 1.0,
        "expert_tok_counts": np.array([1000.0, 1000.0], dtype=np.float64),
        "pairs": np.array([[2, 2], [3, 3]], dtype=np.int32),
    }
    for bad_ur in (12.9, True, (12.9, 15), (True, 15)):
        env = mckp.EnvelopeSpec(pool_u_range=((g_b, 12, 18, 3),), units_run=bad_ur)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mckp.allocate_layer(arrs, g_b, 15, envelope=env, layer_idx=0)
    for bad_comp in ([0.9], [True], {True}):
        with pytest.raises(ValueError):
            mckp.apply_pool_mask(arrs["e_in"], pairs, {"gu2": bad_comp, "d2": [0, 1]})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        driver.pool_missing_for_choices(
            {"components": {"gu2": [0.9, True], "d2": [0, 1]}}, 0, [(2, 2), (2, 2)]
        )

    reg_raw = json.loads(config.DEFAULT_PUBLIC_PRESETS_PATH.read_text(encoding="utf-8"))
    reg_raw["match_tolerance_bpw"] = False
    reg_p = tmp_path / "bad_tol_presets.json"
    reg_p.write_text(json.dumps(reg_raw), encoding="utf-8")
    with pytest.raises(ValueError):
        config.load_public_presets(reg_p, allowed_read_roots=(tmp_path,))

    site, _ = _make_site(tmp_path)
    raw_cfg = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw_cfg["experts"]["lam_ood"] = float("inf")
    with pytest.raises(ValueError):
        parse_config(raw_cfg, site=site)


def test_mckp_subset_search_enforces_exact_budget() -> None:
    """Subset search accepts only exact target_units (target=27, max_groups=2 counterexample)."""
    pairs = ((2, 2), (3, 3), (4, 4))  # unit weights: 6, 9, 12
    costs = np.array(
        [[0.1, 10.0, 10.0], [1.0, 0.1, 10.0], [10.0, 10.0, 0.1]],
        dtype=np.float64,
    )
    ch0, _ = mckp.solve_mckp_pairs_dp(costs, pairs, target_units=27)
    assert sum(2 * kg + kd for kg, kd in ch0) == 27
    assert len(set(ch0)) == 3

    ch_fix, opt_fix, ng_fix = mckp.enforce_max_groups_mckp(
        costs, pairs, target_units=27, max_groups=2
    )
    assert sum(2 * kg + kd for kg, kd in ch_fix) == 27
    assert ch_fix == [(3, 3), (3, 3), (3, 3)]
    assert opt_fix == pytest.approx(20.1, abs=1e-12)
    assert ng_fix <= 2

    sol = mckp.solve_homologous_cross_layer(
        [costs, costs],
        pairs,
        [1.0, 1.0],
        total_units=54,
        u_ref=27,
        u_min=24,
        u_max=30,
        step=3,
        max_groups=2,
    )
    for u_l, ch_l in zip(sol["units_by_layer"], sol["choices_by_layer"], strict=True):
        assert sum(2 * kg + kd for kg, kd in ch_l) == u_l

    pairs_unreach = ((2, 2), (2, 3), (4, 4))
    with pytest.raises(RuntimeError):
        mckp.enforce_max_groups_mckp(costs, pairs_unreach, target_units=25, max_groups=2)


def test_mckp_large_comb_keeps_candidates_and_exact_feasibility_fallback() -> None:
    """Large-comb branch keeps non-unconstrained candidates (6+7+12 -> 7+9+9) and runs exact fallback on dead-end."""
    pairs13 = (
        (2, 2),
        (2, 3),
        (3, 3),
        (4, 4),
        (4, 5),
        (4, 6),
        (5, 4),
        (5, 5),
        (5, 6),
        (6, 4),
        (6, 5),
        (6, 6),
        (7, 6),
    )
    costs_a = np.full((3, len(pairs13)), 100.0, dtype=np.float64)
    costs_a[0, 0] = 0.1
    costs_a[1, 1] = 0.1
    costs_a[2, 3] = 0.1
    costs_a[0, 2] = 5.0
    costs_a[2, 2] = 5.0

    ch0, _ = mckp.solve_mckp_pairs_dp(costs_a, pairs13, target_units=25)
    assert sorted(2 * kg + kd for kg, kd in ch0) == [6, 7, 12]
    assert len(set(ch0)) == 3

    ch_fix, opt_fix, ng_fix = mckp.enforce_max_groups_mckp(
        costs_a, pairs13, target_units=25, max_groups=2
    )
    assert sum(2 * kg + kd for kg, kd in ch_fix) == 25
    assert ng_fix <= 2
    assert sorted(2 * kg + kd for kg, kd in ch_fix) == [7, 9, 9]
    assert opt_fix == pytest.approx(10.1, abs=1e-12)

    pairs_dead = (
        (1, 3),
        (3, 4),
        (2, 2),
        (3, 3),
        (4, 3),
        (4, 4),
        (5, 2),
        (6, 0),
        (3, 6),
        (2, 8),
        (1, 10),
        (0, 12),
        (6, 6),
    )
    costs_b = np.full((4, len(pairs_dead)), 200.0, dtype=np.float64)
    costs_b[0, 0] = 0.1
    costs_b[1, 2] = 0.1
    costs_b[2, 5] = 0.1
    costs_b[3, 5] = 0.1
    costs_b[0, 2] = 0.25
    costs_b[1, 3] = 0.25
    costs_b[2, 3] = 0.25
    costs_b[3, 4] = 0.25
    costs_b[1, 1] = 13.3
    costs_b[2, 1] = 13.3
    costs_b[3, 1] = 13.3

    with mock.patch.object(
        mckp_solver,
        "_exact_feasibility_search_mckp",
        wraps=mckp_solver._exact_feasibility_search_mckp,
    ) as spy_exact:
        ch_b, opt_b, ng_b = mckp.enforce_max_groups_mckp(
            costs_b, pairs_dead, target_units=35, max_groups=2
        )
        assert spy_exact.call_count == 1
    assert sum(2 * kg + kd for kg, kd in ch_b) == 35
    assert ng_b <= 2
    assert sorted(2 * kg + kd for kg, kd in ch_b) == [5, 10, 10, 10]
    assert opt_b == pytest.approx(40.0, abs=1e-12)

    pairs_inf = (
        (2, 2),
        (2, 3),
        (4, 4),
        (4, 6),
        (5, 4),
        (5, 6),
        (6, 4),
        (6, 6),
        (7, 4),
        (7, 6),
        (8, 4),
        (8, 6),
        (9, 6),
    )
    c_inf = np.full((3, len(pairs_inf)), 10.0, dtype=np.float64)
    c_inf[0, 0], c_inf[1, 1], c_inf[2, 2] = 0.1, 0.1, 0.1
    with pytest.raises(RuntimeError):
        mckp.enforce_max_groups_mckp(c_inf, pairs_inf, target_units=25, max_groups=2)


def test_mckp_per_layer_npz_symlink_escape_rejected(tmp_path: Path) -> None:
    """allocate_layers, allocate_cross_layer_qe02b, and cli.run_inline_allocate reject symlinked NPZ escapes."""
    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_costs = allowed_dir / "mckp_costs"
    allowed_costs.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    _write_synthetic_costs_and_fisher(
        outside_dir,
        allowed_dir / "fisher_summary.json",
        grid_name="grid_9pair_gu2to4_dn2to4",
        n_layers=1,
        n_exp=16,
        seed=7,
    )
    outside_npz = outside_dir / "mckp_costs_L00.npz"
    (allowed_costs / "mckp_costs_L00.npz").symlink_to(outside_npz)
    fisher_p = allowed_dir / "fisher_summary.json"

    with pytest.raises(ValueError, match="outside allowed_read_roots"):
        mckp.allocate_layers(
            allowed_costs,
            [0],
            "grid_9pair_gu2to4_dn2to4",
            16 * 9,
            cost=mckp.CostSpec(cost_mode="orig"),
            allowed_read_roots=(allowed_dir,),
        )
    with pytest.raises(ValueError, match="outside allowed_read_roots"):
        mckp.allocate_layers(
            allowed_costs,
            [0],
            "grid_9pair_gu2to4_dn2to4",
            16 * 9,
            cost=mckp.CostSpec(cost_mode="orig"),
        )
    with pytest.raises(ValueError, match="outside allowed_read_roots"):
        mckp.allocate_cross_layer_qe02b(
            allowed_costs,
            1,
            "grid_9pair_gu2to4_dn2to4",
            mckp.CrossLayerSpec(fisher_summary_json=fisher_p, u_ref=16 * 9, u_step=8),
            cost=mckp.CostSpec(cost_mode="orig"),
            allowed_read_roots=(allowed_dir,),
        )

    site, _ = _make_site(tmp_path, extra_read_roots=(str(allowed_dir),))
    cand_root = Path(site.vars_dict()["candidate_root"])
    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["allocation"] = {"mode": "inline", "cost": {"cost_mode": "orig"}}
    cfg = parse_config(raw, site=site)
    with pytest.raises(ValueError, match="outside allowed_read_roots"):
        cli.run_inline_allocate(
            cfg, out_dir=cand_root / "out_sym", costs_dir=allowed_costs, layers="0"
        )


def test_mckp_direct_non_orig_requires_explicit_envelope_or_none_sentinel(tmp_path: Path) -> None:
    """Direct allocate_layer/allocate_layers/allocate_cross_layer_qe02b reject omitted envelope on non-orig."""
    costs_dir = tmp_path / "costs"
    fisher_p = tmp_path / "fisher_summary.json"
    _write_synthetic_costs_and_fisher(
        costs_dir, fisher_p, grid_name="grid_9pair_gu2to4_dn2to4", n_layers=2, n_exp=16, seed=9
    )
    cp = costs_dir / "mckp_costs_L00.npz"

    for bad_mode in ("robust", "pen2_only", "rob_only"):
        spec = mckp.CostSpec(cost_mode=bad_mode, gamma=0.35, lam_rob=1.0, pen2=2.0)
        with pytest.raises(ValueError, match="envelope"):
            mckp.allocate_layer(cp, "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec)
        with pytest.raises(ValueError, match="envelope"):
            mckp.allocate_layer(cp, "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec, envelope=None)
        with pytest.raises(ValueError, match="envelope"):
            mckp.allocate_layers(costs_dir, [0], "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec)
        with pytest.raises(ValueError, match="envelope"):
            mckp.allocate_cross_layer_qe02b(
                costs_dir,
                2,
                "grid_9pair_gu2to4_dn2to4",
                mckp.CrossLayerSpec(fisher_summary_json=fisher_p, u_ref=16 * 9, u_step=4),
                cost=spec,
            )

    spec_rob = mckp.CostSpec(cost_mode="robust", gamma=0.35, lam_rob=1.0, pen2=2.0)
    lp_um = mckp.allocate_layer(
        cp, "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec_rob, envelope="none"
    )
    assert lp_um.masked_entries == 0
    assert lp_um.envelope_components is None
    layers_um = mckp.allocate_layers(
        costs_dir, [0], "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec_rob, envelope="none"
    )
    assert layers_um[0][0].choices == lp_um.choices
    cl_um = mckp.allocate_cross_layer_qe02b(
        costs_dir,
        2,
        "grid_9pair_gu2to4_dn2to4",
        mckp.CrossLayerSpec(
            fisher_summary_json=fisher_p, u_ref=16 * 9, u_step=4, u_min=16 * 9, u_max=16 * 10
        ),
        cost=spec_rob,
        envelope="none",
    )
    assert cl_um.summary["pool_masked"] is False

    with pytest.raises(ValueError, match="envelope"):
        mckp.allocate_layer(
            cp, "grid_9pair_gu2to4_dn2to4", 16 * 9, cost=spec_rob, envelope="invalid"
        )  # type: ignore[arg-type]


def test_mckp_cross_layer_rejects_masked_out_reference_solution() -> None:
    """solve_homologous_cross_layer fails closed if u_ref picks a masked-out or outside-pool pair."""
    pairs = ((2, 2), (3, 3), (4, 4))
    base_c = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    comps = {"gu2": {0, 1}, "d2": {0, 1}}
    masked_c, _ = mckp.apply_pool_mask(base_c, pairs, comps)

    with pytest.raises(RuntimeError, match=r"infeasible|outside pool|j_ref"):
        mckp.solve_homologous_cross_layer(
            [masked_c, masked_c],
            pairs,
            [1.0, 1.0],
            total_units=24,
            u_ref=18,
            u_min=12,
            u_max=18,
            step=6,
            max_groups=3,
            pool_components_by_layer=[comps, comps],
        )
    with pytest.raises(RuntimeError, match=r"infeasible|j_ref"):
        mckp.solve_homologous_cross_layer(
            [masked_c, masked_c],
            pairs,
            [1.0, 1.0],
            total_units=24,
            u_ref=18,
            u_min=12,
            u_max=18,
            step=6,
            max_groups=3,
        )
    with pytest.raises(RuntimeError, match="outside pool"):
        mckp.solve_homologous_cross_layer(
            [base_c, base_c],
            pairs,
            [1.0, 1.0],
            total_units=24,
            u_ref=18,
            u_min=12,
            u_max=18,
            step=6,
            max_groups=3,
            pool_components_by_layer=[comps, comps],
        )


def test_mckp_rejects_non_finite_costs_and_forbids_nan_json(tmp_path: Path) -> None:
    """Non-finite cost inputs fail closed at load/solve and _atomic_write_json forbids NaN/Inf."""
    g_b = "grid_9pair_gu2to4_dn2to4"
    pairs = mckp.pair_grid_def(g_b)[0]
    base_arrs = {
        "e_in": np.ones((4, len(pairs)), dtype=np.float64),
        "e_ood": np.ones((4, len(pairs)), dtype=np.float64),
        "sig_in": np.array(1.0, dtype=np.float64),
        "sig_ood": np.array(1.0, dtype=np.float64),
        "expert_tok_counts": np.full((4,), 100.0, dtype=np.float64),
        "pairs": np.array(pairs, dtype=np.int64),
    }
    for bad_val in (float("nan"), float("-inf"), float("inf")):
        for field_name in ("e_in", "e_ood", "expert_tok_counts"):
            bad = {k: v.copy() for k, v in base_arrs.items()}
            bad[field_name].ravel()[0] = bad_val
            with pytest.raises(ValueError, match="non-finite"):
                mckp.allocate_layer(bad, g_b, 4 * 9, cost=mckp.CostSpec(cost_mode="orig"))
        for scalar_name in ("sig_in", "sig_ood"):
            bad = {k: v.copy() for k, v in base_arrs.items()}
            bad[scalar_name] = np.array(bad_val, dtype=np.float64)
            with pytest.raises(ValueError, match="non-finite"):
                mckp.allocate_layer(bad, g_b, 4 * 9, cost=mckp.CostSpec(cost_mode="orig"))
        bad_c = np.ones((4, len(pairs)), dtype=np.float64)
        bad_c[0, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            mckp.solve_mckp_pairs_dp(bad_c, pairs, 4 * 9)
        with pytest.raises(ValueError, match="non-finite"):
            mckp.enforce_max_groups_mckp(bad_c, pairs, 4 * 9, max_groups=8)

    target = tmp_path / "alloc_plan.json"
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            cli_alloc._atomic_write_json(target, {"opt_cost": bad_val})
        assert not target.exists()


def test_parse_layers_rejects_huge_and_oob_ranges_in_o1() -> None:
    """parse_layers validates bounds before range expansion so giant ranges fail in O(1)."""
    assert mckp.parse_layers("0,2-3,2", 5) == [0, 2, 3]
    for bad in ("0-1000000000", "0-5", "5", "4-2", ",,,", "-1"):
        with pytest.raises(ValueError):
            mckp.parse_layers(bad, 5)


def test_resolve_units_vector_read_guards_prefix_and_driver_delegation(tmp_path: Path) -> None:
    """resolve_units_vector enforces read roots/not-tmp/require_file/allow_prefix and backs _resolve_pass1_units."""
    from erallm_quant.driver import experts_stage

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    pairs = ((4, 4), (5, 5))
    payload = {"units_by_layer": [10, 20, 30], "pairs": [[4, 4], [5, 5]]}
    ok_json = allowed / "plan.json"
    ok_json.write_text(json.dumps(payload), encoding="utf-8")
    out_json = outside / "escape.json"
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    link_json = allowed / "escape_link.json"
    link_json.symlink_to(out_json)

    assert mckp.resolve_units_vector(
        n_layers=3, units_by_layer_json=ok_json, pairs=pairs, allowed_read_roots=(allowed,)
    ) == [10, 20, 30]
    with pytest.raises(ValueError, match="!= n_layers=2"):
        mckp.resolve_units_vector(
            n_layers=2, units_by_layer_json=ok_json, pairs=pairs, allowed_read_roots=(allowed,)
        )
    assert mckp.resolve_units_vector(
        n_layers=2,
        units_by_layer_json=ok_json,
        pairs=pairs,
        allowed_read_roots=(allowed,),
        allow_prefix=True,
    ) == [10, 20]
    with pytest.raises(ValueError, match="< n_layers=4"):
        mckp.resolve_units_vector(
            n_layers=4,
            units_by_layer_json=ok_json,
            pairs=pairs,
            allowed_read_roots=(allowed,),
            allow_prefix=True,
        )

    missing = allowed / "missing.json"
    assert (
        mckp.resolve_units_vector(
            n_layers=2,
            units_by_layer_json=missing,
            require_file=False,
            allowed_read_roots=(allowed,),
        )
        is None
    )
    with pytest.raises(FileNotFoundError, match="missing units_by_layer_json"):
        mckp.resolve_units_vector(
            n_layers=2,
            units_by_layer_json=missing,
            require_file=True,
            allowed_read_roots=(allowed,),
        )

    for bad_path in (out_json, link_json, Path("/" + "t" + "mp") / "plan.json"):
        with pytest.raises(ValueError):
            mckp.resolve_units_vector(
                n_layers=3,
                units_by_layer_json=bad_path,
                require_file=False,
                allowed_read_roots=(allowed,),
            )

    class _FakeExp:
        units_per_layer = None
        units_by_layer = None
        units_by_layer_json = str(ok_json)
        pair_grid = "grid_5pair_gu4to5_dn4to6"

    class _FakeCfg:
        n_layers = 2
        experts = _FakeExp()
        site_allowed_read_roots = (str(allowed),)

    assert mckp.resolve_units_by_layer(_FakeCfg(), require_file=True, allow_prefix=True) == [10, 20]
    assert experts_stage._resolve_pass1_units(_FakeCfg(), pairs, 2, (str(allowed),)) == [10, 20]  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        experts_stage._resolve_pass1_units(_FakeCfg(), pairs, 2, (str(outside),))  # type: ignore[arg-type]
