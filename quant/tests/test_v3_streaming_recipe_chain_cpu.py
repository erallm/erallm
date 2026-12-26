"""0-GPU tests for v3 streaming recipe chain, frozen candidates, and plan-model CLI flags."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from _gate2a_fixtures import build_full_qwen4_header_dir, expand_qwen4_fixture, make_site

from erallm_quant import cli
from erallm_quant.calib_bundle import CALIB_BUNDLE_SCHEMA_VERSION
from erallm_quant.config import (
    GRID_9PAIR_GU4TO6_DN4TO6,
    GRID_17PAIR_GU2TO5_DN2TO6,
    PLANNER_SCHEMA_VERSION,
    parse_config,
)
from erallm_quant.driver.calib_wiring import load_expert_calib_bundle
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
        "3.3bpw": (
            2352,
            2512,
            95360,
            3,
            "288d8095572416b40da6a139ec14dcecef78966f74572217b790a468b079356b",
        ),
        "4.2bpw": (
            3072,
            3360,
            125440,
            4,
            "7474211fd3c65bbb06f756d3b2388cb317db160ff43f97c85b926fcbd891abed",
        ),
    }
    for variant, (u_min, u_max, total_u, ple_bits, exp_sha) in expected.items():
        cand = get_v3_candidate(variant)
        assert cand.status == "candidate"
        assert (cand.u_min, cand.u_max, cand.total_units) == (u_min, u_max, total_u)
        assert cand.spec_sha256() == exp_sha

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

    # Two distinct custom units_by_layer vectors must produce distinct provenance_sha256 digests.
    alt_units = list(cand42.units_by_layer)
    alt_units[0] += 16
    alt_units[-1] -= 16
    ov_plan_alt = plan_streaming(
        inv,
        "4.25",
        units_by_layer=alt_units,
        pair_grid=GRID_17PAIR_GU2TO5_DN2TO6,
        probe_tail_frac=0.02,
        cold_min_bits=0,
    )
    assert ov_plan_alt.provenance_sha256 != ov_plan.provenance_sha256
    assert ov_plan_alt.plan_sha256 != ov_plan.plan_sha256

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
    with pytest.raises(ValueError, match="public_kld_npz"):
        ov_plan.to_recipe_dict(expert_calib_bundle="/srv/bundle.json")
    with pytest.raises(ValueError, match="public_kld_npz"):
        ov_plan.to_recipe_dict(dense_calib_bundle="/srv/bundle.json")


def test_load_v3_candidates_rejects_malformed_json_types(tmp_path: Path) -> None:
    """Candidate loader rejects string booleans and fractional unit counts before coercion."""
    base_json = Path(load_v3_candidates.__globals__["_CANDIDATES_JSON"])
    doc = json.loads(base_json.read_text(encoding="utf-8"))

    bad_bool = json.loads(json.dumps(doc))
    bad_bool["candidates"]["3.3bpw"]["yaqa_fisher"] = "false"
    p_bool = tmp_path / "bad_bool.json"
    p_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a bool"):
        load_v3_candidates(p_bool)

    bad_unit = json.loads(json.dumps(doc))
    bad_unit["candidates"]["3.3bpw"]["units_by_layer"][0] = 2352.9
    p_unit = tmp_path / "bad_unit.json"
    p_unit.write_text(json.dumps(bad_unit), encoding="utf-8")
    with pytest.raises(ValueError, match="list of ints"):
        load_v3_candidates(p_unit)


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

    # Frozen --candidate rejects conflicting overrides and missing required inputs.
    for extra in (
        ["--probe", "grid"],
        ["--units-by-layer-json", str(units_path)],
        ["--pair-grid", GRID_17PAIR_GU2TO5_DN2TO6],
        ["--bpw", "3.3"],
        ["--yaqa-fisher"],
    ):
        with pytest.raises(ValueError, match="cannot combine frozen --candidate"):
            cli.main(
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
                    *extra,
                ]
            )
    with pytest.raises(ValueError, match="--fisher-dir"):
        cli.main(
            [
                "plan-model",
                "--model",
                str(q4_dir),
                "--candidate",
                "3.3bpw",
                "--base-ckpt",
                str(base_ckpt),
            ]
        )

    # --public-kld-npz + --expert-calib-bundle round-trips through parse_config, calib_wiring, and --stage all.
    rng = np.random.default_rng(20261226)
    cal_toks = rng.integers(100, 20_000, size=(6, 512), dtype=np.int64)
    ev_toks = rng.integers(30_000, 60_000, size=(2, 512), dtype=np.int64)
    pub_dir = tmp_path / "pub_eval"
    pub_dir.mkdir()
    pub_npz = pub_dir / "public_kld.npz"
    np.savez(pub_npz, input_ids=ev_toks)
    bdir = tmp_path / "calib_bundle_dir"
    bdir.mkdir()
    tok_p = bdir / "tokens.npz"
    np.savez(tok_p, input_ids=cal_toks)
    bundle_json = bdir / "bundle.json"
    bundle_json.write_text(
        json.dumps(
            {
                "schema_version": CALIB_BUNDLE_SCHEMA_VERSION,
                "bundle_id": "v3_cand_audit_test",
                "tokens_file": "tokens.npz",
                "tokens_sha256": hashlib.sha256(tok_p.read_bytes()).hexdigest(),
                "n_seqs": 6,
                "window_len": 512,
                "domain_mixture": {"code": 2, "math": 4},
                "tokenizer_revision": "test-rev",
                "generation": {"seed": 7, "temperature": 0.7, "top_p": 0.95},
                "source_license": "Apache-2.0",
                "source_provenance": "synthetic test",
            }
        ),
        encoding="utf-8",
    )
    stage_a_dir = tmp_path / "stage_a"
    stage_a_dir.mkdir()
    site_all = make_site(
        tmp_path, extra_read_roots=(q4_dir, fisher_dir, base_ckpt, pub_dir, bdir, stage_a_dir)
    )
    out_all = tmp_path / "cand_3p3_all.json"
    rc3 = cli.main(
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
            "--expert-calib-bundle",
            str(bundle_json),
            "--public-kld-npz",
            str(pub_npz),
            "--out",
            str(out_all),
            "--json",
        ]
    )
    assert rc3 == 0
    pl3 = json.loads(capsys.readouterr().out)
    pl3["recipe"]["dense"]["stage_a_dir"] = str(stage_a_dir)
    cfg3 = parse_config(pl3["recipe"], site=site_all)
    assert cfg3.calib.expert_calib_bundle == str(bundle_json)
    assert cfg3.calib.public_kld_npz == str(pub_npz)
    exp_cal = load_expert_calib_bundle(cfg3, pub_npz, cfg3.site_allowed_read_roots)
    assert exp_cal is not None
    e_ids, e_offs, e_aud = exp_cal
    assert e_ids.shape == (6, 512)
    assert e_offs == {"code": (0, 2 * 512), "math": (2 * 512, 6 * 512)}
    assert e_aud["public_kld_zero_overlap_verified"] is True
    spec_all = cli.build_launch_spec(
        cfg3, "all", out_dir=Path(cfg3.launch.candidate_root) / "run_out"
    )
    assert spec_all["stage"] == "all"
    assert "inprocess_experts" in spec_all and "inprocess_export" in spec_all
