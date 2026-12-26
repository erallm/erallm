"""0-GPU tests for v3 streaming recipe chain, frozen candidates, and plan-model CLI flags."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _gate2a_fixtures import build_full_qwen4_header_dir, expand_qwen4_fixture, make_site

from erallm_quant import cli
from erallm_quant.config import (
    GRID_9PAIR_GU4TO6_DN4TO6,
    GRID_17PAIR_GU2TO5_DN2TO6,
    PLANNER_SCHEMA_VERSION,
    parse_config,
)
from erallm_quant.planner import (
    BudgetInfeasibleError,
    get_v3_candidate,
    load_v3_candidates,
    plan_streaming,
    plan_v3_candidate,
)


def test_v3_streaming_candidates_load_and_emit_valid_recipes(tmp_path: Path) -> None:
    """Frozen 3.3bpw and 4.2bpw v3 candidates validate end-to-end through `parse_config`."""
    cands = load_v3_candidates()
    assert set(cands) == {"3.3bpw", "4.2bpw"}

    q4_dir = build_full_qwen4_header_dir(tmp_path / "q4_bf16")
    fisher_dir = tmp_path / "fisher_cache"
    base_ckpt = tmp_path / "base_ckpt"
    fisher_dir.mkdir()
    base_ckpt.mkdir()
    site_p = make_site(tmp_path, extra_read_roots=(q4_dir, fisher_dir, base_ckpt))

    expected = {
        "3.3bpw": (2352, 2512, 95360, 3),
        "4.2bpw": (3072, 3360, 125440, 4),
    }
    for variant, (u_min, u_max, total_u, ple_bits) in expected.items():
        cand = get_v3_candidate(variant)
        assert cand.status == "candidate"
        assert (cand.u_min, cand.u_max, cand.total_units) == (u_min, u_max, total_u)
        assert len(cand.spec_sha256()) == 64

        sp, recipe = plan_v3_candidate(
            q4_dir,
            variant,
            fisher_dir=str(fisher_dir),
            base_ckpt=str(base_ckpt),
            allowed_read_roots=(q4_dir,),
        )
        assert sp.budget.ple_bits == ple_bits
        assert sp.budget.pair_grid == GRID_17PAIR_GU2TO5_DN2TO6
        assert sp.budget.units_by_layer == cand.units_by_layer
        assert sp.budget.achieved_bytes <= sp.budget.disk_budget_bytes

        cfg = parse_config(recipe, site=site_p)
        assert cfg.schema_version == PLANNER_SCHEMA_VERSION
        assert cfg.experts.units_by_layer == cand.units_by_layer
        assert cfg.experts.pair_grid == GRID_17PAIR_GU2TO5_DN2TO6
        assert cfg.experts.probe_mode == "two_point"
        assert cfg.experts.probe_tail_frac == pytest.approx(0.02)
        assert cfg.experts.cold_min_bits == 0
        assert cfg.experts.yaqa_fisher is True
        assert cfg.experts.safe_yaqa is True
        assert cfg.experts.sequential_quant_path is True
        assert cfg.experts.fisher_dir == str(fisher_dir)
        assert cfg.experts.base_ckpt == str(base_ckpt)
        assert parse_config(cfg.to_dict(), site=site_p).fingerprint() == cfg.fingerprint()


def test_plan_streaming_overrides_and_fail_closed_guards() -> None:
    """Explicit `units_by_layer`, `pair_grid`, and execution guards fail closed and change digests."""
    _, inv = expand_qwen4_fixture()

    base_plan = plan_streaming(inv, "4.25")
    cand42 = get_v3_candidate("4.2bpw")
    ov_plan = plan_streaming(
        inv,
        "4.25",
        units_by_layer=cand42.units_by_layer,
        pair_grid=GRID_17PAIR_GU2TO5_DN2TO6,
        probe_tail_frac=0.02,
        cold_min_bits=0,
    )
    assert ov_plan.plan_sha256 != base_plan.plan_sha256
    assert ov_plan.provenance_sha256 != base_plan.provenance_sha256
    assert ov_plan.budget.units_by_layer == cand42.units_by_layer

    # Explicit 9-pair override at 5.1bpw (where default b=4 picks 17-pair) works and binds digest.
    p51_def = plan_streaming(inv, "5.1")
    p51_9p = plan_streaming(inv, "5.1", pair_grid=GRID_9PAIR_GU4TO6_DN4TO6)
    assert p51_def.budget.pair_grid == GRID_17PAIR_GU2TO5_DN2TO6
    assert p51_9p.budget.pair_grid == GRID_9PAIR_GU4TO6_DN4TO6
    assert p51_9p.plan_sha256 != p51_def.plan_sha256

    # Disk budget overflow fails closed when explicit units_by_layer exceeds target_bpw cap.
    with pytest.raises(BudgetInfeasibleError, match="disk_budget_bytes"):
        plan_streaming(inv, "4.2", units_by_layer=cand42.units_by_layer)

    # Incompatible pair_grid for two-point probes fails closed (3.3bpw b=3 needs (3,3)/(3,4)).
    with pytest.raises(ValueError, match=r"outside feasible range|missing required two_point"):
        plan_streaming(inv, "3.31", pair_grid=GRID_9PAIR_GU4TO6_DN4TO6)

    # Recipe execution guards fail closed when dependencies are missing.
    with pytest.raises(ValueError, match="fisher_dir"):
        ov_plan.to_recipe_dict(yaqa_fisher=True)
    with pytest.raises(ValueError, match="yaqa_fisher"):
        ov_plan.to_recipe_dict(safe_yaqa=True, fisher_dir="/srv/fisher")
    with pytest.raises(ValueError, match="base_ckpt"):
        ov_plan.to_recipe_dict(sequential_quant_path=True)


def test_plan_model_cli_candidate_and_custom_flags_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`erallm-quant plan-model --candidate` and `--units-by-layer-json` emit parseable v3 recipes."""
    monkeypatch.delenv("ERALLM_QUANT_SITE", raising=False)
    q4_dir = build_full_qwen4_header_dir(tmp_path / "q4_cli_cand")
    fisher_dir = tmp_path / "fisher"
    base_ckpt = tmp_path / "base_ckpt"
    fisher_dir.mkdir()
    base_ckpt.mkdir()
    site_p = make_site(tmp_path, extra_read_roots=(q4_dir, fisher_dir, base_ckpt))
    out_recipe = tmp_path / "cand_3p3_v3.json"

    rc = cli.main(
        [
            "plan-model",
            "--model",
            str(q4_dir),
            "--candidate",
            "3.3bpw",
            "--fisher-dir",
            str(fisher_dir),
            "--base-ckpt",
            str(base_ckpt),
            "--out",
            str(out_recipe),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    written = json.loads(out_recipe.read_text(encoding="utf-8"))
    assert written == payload["recipe"]
    cfg = parse_config(written, site=site_p)
    assert cfg.experts.yaqa_fisher is True
    assert cfg.experts.safe_yaqa is True
    assert cfg.experts.sequential_quant_path is True
    assert cfg.experts.units_by_layer == get_v3_candidate("3.3bpw").units_by_layer

    # Explicit --units-by-layer-json + --pair-grid + --yaqa-fisher + --safe-yaqa + --sequential.
    cand42 = get_v3_candidate("4.2bpw")
    units_path = tmp_path / "u42.json"
    units_path.write_text(
        json.dumps({"units_by_layer": list(cand42.units_by_layer)}), encoding="utf-8"
    )
    rc2 = cli.main(
        [
            "plan-model",
            "--model",
            str(q4_dir),
            "--bpw",
            "4.25",
            "--units-by-layer-json",
            str(units_path),
            "--pair-grid",
            GRID_17PAIR_GU2TO5_DN2TO6,
            "--probe-tail-frac",
            "0.02",
            "--cold-min-bits",
            "0",
            "--fisher-dir",
            str(fisher_dir),
            "--yaqa-fisher",
            "--safe-yaqa",
            "--sequential",
            "--base-ckpt",
            str(base_ckpt),
            "--json",
        ]
    )
    assert rc2 == 0
    pl2 = json.loads(capsys.readouterr().out)
    cfg2 = parse_config(pl2["recipe"], site=site_p)
    assert cfg2.experts.units_by_layer == cand42.units_by_layer
    assert cfg2.experts.safe_yaqa is True and cfg2.experts.sequential_quant_path is True
