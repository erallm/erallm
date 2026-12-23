"""0-GPU CPU unit tests for `mckp` mechanism grids, DP, envelope, QE-02b cross-layer, and inline CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from erallm_quant import cli_alloc, mckp
from erallm_quant.config import (
    GRID_4PAIR_GU5TO6_DN5TO6,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    GRID_9PAIR_GU3TO5_DN4TO6,
    GRID_9PAIR_GU4TO6_DN4TO6,
    GRID_17PAIR_GU2TO5_DN2TO6,
    PAIR_GRID_PAIRS,
    PRESETS_DIR,
    VALID_PAIR_GRIDS,
    load_config,
)


def _synth_costs_npz(
    rng: np.random.Generator, n_exp: int, pairs: tuple[tuple[int, int], ...]
) -> dict[str, Any]:
    n_p = len(pairs)
    e_in = np.zeros((n_exp, n_p), dtype=np.float64)
    e_ood = np.zeros((n_exp, n_p), dtype=np.float64)
    for j, (kg, kd) in enumerate(pairs):
        u = 2 * kg + kd
        base = 2.5 ** (-(u - 6) * 0.35)
        e_in[:, j] = base * (0.5 + rng.random(n_exp))
        e_ood[:, j] = base * (0.5 + rng.random(n_exp))
    return {
        "e_in": e_in,
        "e_ood": e_ood,
        "sig_in": np.float64(float(np.mean(e_in))),
        "sig_ood": np.float64(float(np.mean(e_ood))),
        "pairs": np.array(pairs, dtype=np.int32),
        "expert_tok_counts": rng.integers(64, 4096, size=(n_exp,), dtype=np.int64),
    }


def test_mechanism_pair_grids_and_name_invariance() -> None:
    expected = {
        GRID_4PAIR_GU5TO6_DN5TO6: (4, (5, 6), (5, 6)),
        GRID_9PAIR_GU4TO6_DN4TO6: (9, (4, 5, 6), (4, 5, 6)),
        GRID_9PAIR_GU3TO5_DN4TO6: (9, (3, 4, 5), (4, 5, 6)),
        GRID_5PAIR_GU4TO5_DN4TO6: (5, (4, 5), (4, 5, 6)),
        GRID_9PAIR_GU2TO4_DN2TO4: (9, (2, 3, 4), (2, 3, 4)),
        GRID_17PAIR_GU2TO5_DN2TO6: (17, (2, 3, 4, 5), (2, 3, 4, 5, 6)),
    }
    assert set(VALID_PAIR_GRIDS) == set(expected)
    for gname, (n_pairs, r_gu, r_dn) in expected.items():
        pairs, gu, dn = mckp.pair_grid_def(gname)
        assert len(pairs) == n_pairs
        assert pairs == PAIR_GRID_PAIRS[gname]
        assert gu == r_gu and dn == r_dn

    with pytest.raises(ValueError, match="unknown pair_grid"):
        mckp.pair_grid_def("nonexistent_grid")

    # Prove grid name never feeds numerics: solving directly on pairs tuple equals allocate_layer.
    rng = np.random.default_rng(7)
    pairs = mckp.pair_grid_def(GRID_9PAIR_GU2TO4_DN2TO4)[0]
    arrs = _synth_costs_npz(rng, 16, pairs)
    target = 16 * 9  # avg (3, 3) -> 9 units per expert
    lp = mckp.allocate_layer(arrs, GRID_9PAIR_GU2TO4_DN2TO4, target, max_groups=8)
    c_direct = mckp.combine_costs(
        arrs["e_in"], arrs["e_ood"], float(arrs["sig_in"]), float(arrs["sig_ood"])
    )
    ch_direct, opt_direct, ng_direct = mckp.enforce_max_groups_mckp(
        c_direct, pairs, target, max_groups=8
    )
    assert lp.choices == ch_direct
    assert lp.opt_cost == opt_direct
    assert lp.n_groups == ng_direct


def test_mckp_dp_group_cap_exact_search_and_robust_envelope() -> None:
    rng = np.random.default_rng(123)
    # 9-pair grid with max_groups=4 forces group reduction + exact feasibility search
    pairs_9 = mckp.pair_grid_def(GRID_9PAIR_GU2TO4_DN2TO4)[0]
    arrs = _synth_costs_npz(rng, 24, pairs_9)
    costs = mckp.combine_costs(
        arrs["e_in"], arrs["e_ood"], float(arrs["sig_in"]), float(arrs["sig_ood"])
    )
    target = 24 * 9
    choices, opt_cost, ng = mckp.enforce_max_groups_mckp(costs, pairs_9, target, max_groups=4)
    assert len(choices) == 24
    assert sum(2 * kg + kd for kg, kd in choices) == target
    assert ng <= 4
    assert np.isfinite(opt_cost)

    # 17-pair wide grid with max_groups=8
    pairs_17 = mckp.pair_grid_def(GRID_17PAIR_GU2TO5_DN2TO6)[0]
    arrs_w = _synth_costs_npz(rng, 20, pairs_17)
    costs_w = mckp.combine_costs(
        arrs_w["e_in"], arrs_w["e_ood"], float(arrs_w["sig_in"]), float(arrs_w["sig_ood"])
    )
    ch_w, _, ng_w = mckp.enforce_max_groups_mckp(costs_w, pairs_17, 20 * 11, max_groups=8)
    assert sum(2 * kg + kd for kg, kd in ch_w) == 20 * 11
    assert ng_w <= 8

    # Robust cost modes + envelope mask
    env = mckp.EnvelopeSpec(
        pool_u_range=((GRID_9PAIR_GU2TO4_DN2TO4, 24 * 8, 24 * 10, 8),),
        units_run=target,
        lam_ood=0.25,
        max_groups=8,
    )
    for mode in ("orig", "pen2_only", "rob_only", "robust"):
        cspec = mckp.CostSpec(cost_mode=mode, gamma=0.25, lam_rob=1.0, pen2=2.0)
        lp = mckp.allocate_layer(arrs, GRID_9PAIR_GU2TO4_DN2TO4, target, cost=cspec, envelope=env)
        assert sum(2 * kg + kd for kg, kd in lp.choices) == target
        assert lp.n_groups <= 8

    # Non-orig without envelope fails closed unless envelope='none'
    with pytest.raises(ValueError, match="requires an explicit EnvelopeSpec"):
        mckp.allocate_layer(
            arrs, GRID_9PAIR_GU2TO4_DN2TO4, target, cost=mckp.CostSpec(cost_mode="rob_only")
        )
    lp_unmasked = mckp.allocate_layer(
        arrs,
        GRID_9PAIR_GU2TO4_DN2TO4,
        target,
        cost=mckp.CostSpec(cost_mode="rob_only"),
        envelope="none",
    )
    assert sum(2 * kg + kd for kg, kd in lp_unmasked.choices) == target

    # Strict int checks reject bool and float budgets
    with pytest.raises(ValueError, match="must be an integer"):
        mckp.enforce_max_groups_mckp(costs, pairs_9, True, max_groups=8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an integer"):
        mckp.enforce_max_groups_mckp(costs, pairs_9, 216.0, max_groups=8)  # type: ignore[arg-type]


def test_qe02b_cross_layer_dp_and_inline_cli_allocate(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_layers = 4
    n_exp = 16
    pairs = mckp.pair_grid_def(GRID_9PAIR_GU2TO4_DN2TO4)[0]
    costs_dir = tmp_path / "costs"
    costs_dir.mkdir()
    for l_idx in range(n_layers):
        arrs = _synth_costs_npz(rng, n_exp, pairs)
        np.savez(costs_dir / f"mckp_costs_L{l_idx:02d}.npz", **arrs)

    fisher_p = tmp_path / "fisher_summary.json"
    fisher_obj = {
        "layer_g_rms": {f"L{l_idx:02d}": float(0.8 + 0.15 * l_idx) for l_idx in range(n_layers)}
    }
    fisher_p.write_text(json.dumps(fisher_obj), encoding="utf-8")

    cl_spec = mckp.CrossLayerSpec(
        kind="qe02b_fisher",
        fisher_summary_json=fisher_p,
        u_ref=n_exp * 9,
        u_step=8,
        headroom_frac=0.5,
        curv_transform="linear",
    )
    env_spec = mckp.EnvelopeSpec(
        pool_u_range=((GRID_9PAIR_GU2TO4_DN2TO4, n_exp * 8, n_exp * 10, 8),),
        units_run=n_exp * 9,
    )
    plan = mckp.allocate_cross_layer_qe02b(
        costs_dir,
        n_layers,
        GRID_9PAIR_GU2TO4_DN2TO4,
        cl_spec,
        cost=mckp.CostSpec(cost_mode="rob_only"),
        envelope=env_spec,
        allowed_read_roots=(costs_dir, fisher_p),
    )
    assert len(plan.units_by_layer) == n_layers
    assert sum(plan.units_by_layer) == n_layers * n_exp * 9
    assert plan.summary["pair_grid"] == GRID_9PAIR_GU2TO4_DN2TO4
    for l_idx in range(n_layers):
        lp, digest = plan.layers[l_idx]
        assert sum(2 * kg + kd for kg, kd in lp.choices) == plan.units_by_layer[l_idx]
        assert len(digest) == 64

    # Inline CLI allocate on a 40-layer preset (single layer 0 selected, non-cross-layer)
    sv = {
        "research_root": str(tmp_path / "res"),
        "calib_root": str(tmp_path / "cal"),
        "lock_path": str(tmp_path / "locks" / "q.lock"),
        "candidate_root": str(tmp_path / "out"),
        "cache_root": str(tmp_path / "cache"),
    }
    raw = json.loads((PRESETS_DIR / "3.3bpw.json").read_text(encoding="utf-8"))
    raw["allocation"]["cross_layer"] = None
    raw["allocation"]["envelope"] = "none"
    raw["experts"]["units_per_layer"] = n_exp * 9
    cfg_p = tmp_path / "cfg_inline.json"
    cfg_p.write_text(json.dumps(raw), encoding="utf-8")
    cfg = load_config(cfg_p, overrides=sv)
    out_d = Path(sv["candidate_root"]) / "inline_out"
    res = cli_alloc.run_inline_allocate(cfg, out_dir=out_d, costs_dir=costs_dir, layers="0,1")
    assert res["ok"] is True
    assert res["n_layers"] == 2
    plan_json = json.loads((out_d / "alloc_plan.json").read_text(encoding="utf-8"))
    assert plan_json["pair_grid"] == GRID_9PAIR_GU2TO4_DN2TO4
    assert sorted(plan_json["layers"].keys()) == ["L00", "L01"]
