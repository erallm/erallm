"""0-GPU regression tests for PR 3.5: unified policy CLI resolver and preflight read-root guard."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from erallm_quant import cli, config
from erallm_quant.config import (
    GRID_4PAIR_GU5TO6_DN5TO6,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    GRID_9PAIR_GU3TO5_DN4TO6,
    UNIFIED_SCHEMA_VERSION,
)
from erallm_quant.policy import (
    UNIFIED_POLICY_TABLE,
    build_unified_recipe_dict,
    resolve_recipe,
    resolve_unified_config,
)


def _make_site(
    tmp_path: Path,
    *,
    name: str = "unified_cli_site",
    include_candidate_in_read_roots: bool = True,
) -> tuple[Path, dict[str, str]]:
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
    read_roots = [sv["research_root"], sv["calib_root"]]
    if include_candidate_in_read_roots:
        read_roots.append(sv["candidate_root"])
    site_obj = {
        "schema_version": 1,
        "name": name,
        "vars": sv,
        "allowed_read_roots": read_roots,
        "allowed_write_roots": [sv["candidate_root"], str(base / "locks")],
        "allowed_cache_roots": [sv["cache_root"]],
        "allowed_lock_paths": [sv["lock_path"]],
    }
    sp = tmp_path / f"{name}.json"
    sp.write_text(json.dumps(site_obj), encoding="utf-8")
    return sp, sv


def test_presets_unified_cli_lists_all_four_operating_points_cleanly(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(config.SITE_ENV, raising=False)
    assert cli.main(["presets", "--unified", "--json"]) == 0
    raw = capsys.readouterr().out
    assert config.find_forbidden_public_terms(raw) == []
    data = json.loads(raw)
    assert data["schema_version"] == UNIFIED_SCHEMA_VERSION
    assert data["requires_site"] is True
    pts = data["operating_points"]
    assert [p["variant"] for p in pts] == ["3.3bpw", "4.2bpw", "5.1bpw", "6.1bpw"]
    assert [p["ple_bits"] for p in pts] == [3, 4, 5, 6]
    assert [p["u_ref"] for p in pts] == [2384, 3136, 3584, 4480]
    assert [p["units_run"] for p in pts] == [2384, 3072, 3584, 4480]
    for item, spec in zip(pts, UNIFIED_POLICY_TABLE, strict=True):
        assert item["policy_fingerprint"] == spec.fingerprint()

    assert cli.main(["presets", "--unified"]) == 0
    txt = capsys.readouterr().out
    assert config.find_forbidden_public_terms(txt) == []
    for variant in ("3.3bpw", "4.2bpw", "5.1bpw", "6.1bpw"):
        assert variant in txt
    assert "3136" in txt and "3072" in txt


@pytest.mark.parametrize(
    (
        "target_bpw",
        "exp_variant",
        "exp_pair_grid",
        "exp_alloc_grid",
        "exp_u_ref",
        "exp_units_run",
        "exp_ple_bits",
        "exp_ple_arm",
        "exp_trunk_codec",
        "exp_aux_codec",
        "exp_bf16_prefix",
        "exp_mtp_bpw",
    ),
    [
        (
            3.3,
            "3.3bpw",
            GRID_9PAIR_GU2TO4_DN2TO4,
            GRID_9PAIR_GU2TO4_DN2TO4,
            2384,
            2384,
            3,
            "u_3p10_f3",
            "trellis-w15",
            "affine",
            0,
            3.0,
        ),
        (
            4.2,
            "4.2bpw",
            GRID_9PAIR_GU3TO5_DN4TO6,
            GRID_5PAIR_GU4TO5_DN4TO6,
            3136,
            3072,
            4,
            "u_4p10_f4",
            "trellis-w15",
            "affine",
            0,
            4.0,
        ),
        (
            5.1,
            "5.1bpw",
            GRID_9PAIR_GU3TO5_DN4TO6,
            GRID_5PAIR_GU4TO5_DN4TO6,
            3584,
            3584,
            5,
            "u_5p10_f5",
            "affine",
            "raw",
            6,
            4.0,
        ),
        (
            6.1,
            "6.1bpw",
            GRID_4PAIR_GU5TO6_DN5TO6,
            GRID_4PAIR_GU5TO6_DN5TO6,
            4480,
            4480,
            6,
            "u_6p10_f6",
            "affine",
            "raw",
            6,
            5.0,
        ),
    ],
)
def test_unified_cli_validate_plan_and_dry_run_bind_all_four_operating_points(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_bpw: float,
    exp_variant: str,
    exp_pair_grid: str,
    exp_alloc_grid: str,
    exp_u_ref: int,
    exp_units_run: int,
    exp_ple_bits: int,
    exp_ple_arm: str,
    exp_trunk_codec: str,
    exp_aux_codec: str,
    exp_bf16_prefix: int,
    exp_mtp_bpw: float,
) -> None:
    site_p, sv = _make_site(tmp_path)
    resolved, cfg = resolve_unified_config(target_bpw, site=site_p)
    assert resolved.variant == exp_variant
    assert cfg.schema_version == UNIFIED_SCHEMA_VERSION
    assert cfg.experts.pair_grid == exp_pair_grid
    assert cfg.effective_allocation_pair_grid() == exp_alloc_grid
    assert cfg.experts.units_per_layer == exp_units_run
    assert cfg.allocation.cross_layer is not None
    assert cfg.allocation.cross_layer.u_ref == exp_u_ref
    assert cfg.dense.ple_bits == exp_ple_bits
    assert cfg.dense.ple_arm == exp_ple_arm
    assert cfg.dense.trunk_codec == exp_trunk_codec
    assert cfg.dense.aux_codec == exp_aux_codec
    assert cfg.dense.bf16_prefix_layers == exp_bf16_prefix
    assert cfg.dense.mtp_expert_bpw == pytest.approx(exp_mtp_bpw)
    assert cfg.dense.norm_convention == "zero_centred"
    assert cfg.dense.no_assemble is False

    # 1. `validate --bpw`
    assert cli.main(["validate", "--bpw", str(target_bpw), "--site", str(site_p)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True
    assert val_out["fingerprint"] == cfg.fingerprint()
    assert val_out["policy_fingerprint"] == resolved.fingerprint()
    assert val_out["policy"]["ple_bits"] == exp_ple_bits
    assert val_out["policy"]["trunk_codec"] == exp_trunk_codec
    assert val_out["policy"]["bf16_prefix_layers"] == exp_bf16_prefix
    assert val_out["unified_policy"]["experts"]["u_ref"] == exp_u_ref
    assert val_out["unified_policy"]["experts"]["units_run"] == exp_units_run

    # 2. `plan --bpw`
    assert cli.main(["plan", "--bpw", str(target_bpw), "--site", str(site_p)]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["fingerprint"] == cfg.fingerprint()
    assert plan_out["policy_fingerprint"] == resolved.fingerprint()
    assert plan_out["stages"] == ["experts", "export"]
    assert plan_out["units_total"] == exp_units_run * 40
    assert plan_out["cross_layer_u_ref"] == exp_u_ref
    assert plan_out["cross_layer_units_total"] == exp_u_ref * 40

    # 3. `run --bpw <X.Y> --unified --stage all --dry-run` (redacted public payload)
    out_ckpt = Path(sv["candidate_root"]) / f"ckpt_{exp_variant}"
    assert (
        cli.main(
            [
                "run",
                "--bpw",
                str(target_bpw),
                "--unified",
                "--site",
                str(site_p),
                "--out-dir",
                str(out_ckpt),
                "--stage",
                "all",
                "--dry-run",
            ]
        )
        == 0
    )
    dry_raw = capsys.readouterr().out
    assert config.find_forbidden_public_terms(dry_raw) == []
    assert exp_ple_arm not in dry_raw
    dry = json.loads(dry_raw)
    assert dry["variant"] == exp_variant
    assert dry["preset_id"] == exp_variant
    assert dry["inprocess_stages"] == ["experts", "export"]
    assert dry["fingerprint"] == cfg.fingerprint()
    assert dry["policy_fingerprint"] == resolved.fingerprint()
    assert "expert_variant" not in dry["inprocess_export"]
    assert "ple_variant" not in dry["inprocess_export"]
    assert dry["inprocess_export"]["policy"]["ple_bits"] == exp_ple_bits
    assert dry["inprocess_export"]["policy"]["trunk_codec"] == exp_trunk_codec
    assert dry["inprocess_export"]["policy"]["bf16_prefix_layers"] == exp_bf16_prefix
    assert dry["inprocess_export"]["reuse_ple_configured"] is False


def test_unified_cli_calib_bundles_and_determinism(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site_p, sv = _make_site(tmp_path)
    exp_b = Path(sv["calib_root"]) / "exp.bundle.json"
    den_b = Path(sv["calib_root"]) / "den.bundle.json"
    exp_b.write_text("{}", encoding="utf-8")
    den_b.write_text("{}", encoding="utf-8")

    # Deterministic dict & fingerprint across repeated calls.
    pol = resolve_recipe(3.3)
    d1 = build_unified_recipe_dict(
        pol, expert_calib_bundle=str(exp_b), dense_calib_bundle=str(den_b)
    )
    d2 = build_unified_recipe_dict(
        pol, expert_calib_bundle=str(exp_b), dense_calib_bundle=str(den_b)
    )
    assert d1 == d2

    assert (
        cli.main(
            [
                "validate",
                "--bpw",
                "3.3",
                "--expert-calib-bundle",
                str(exp_b),
                "--dense-calib-bundle",
                str(den_b),
                "--site",
                str(site_p),
            ]
        )
        == 0
    )
    v1 = json.loads(capsys.readouterr().out)
    assert (
        cli.main(
            [
                "validate",
                "--bpw",
                "3.3",
                "--site",
                str(site_p),
            ]
        )
        == 0
    )
    v2 = json.loads(capsys.readouterr().out)
    assert v1["fingerprint"] != v2["fingerprint"]
    assert v1["policy_fingerprint"] == v2["policy_fingerprint"]


def test_v2_atomic_all_preflight_rejects_disallowed_experts_read_root(tmp_path: Path) -> None:
    """Preflight fails in --dry-run / build_launch_spec before GPU work if candidate_root is not readable."""
    site_no_read, sv = _make_site(
        tmp_path, name="no_cand_read", include_candidate_in_read_roots=False
    )
    out_ckpt = Path(sv["candidate_root"]) / "ckpt_3p3_v2"
    with pytest.raises(ValueError, match=r"experts_dir.*outside site allowed_read_roots"):
        cli.main(
            [
                "run",
                "--bpw",
                "3.3",
                "--unified",
                "--site",
                str(site_no_read),
                "--out-dir",
                str(out_ckpt),
                "--stage",
                "all",
                "--dry-run",
            ]
        )


def test_unified_cli_rejects_invalid_flag_combinations_and_unsupported_bpw(tmp_path: Path) -> None:
    site_p, sv = _make_site(tmp_path)
    cfg_p = tmp_path / "r.json"
    cfg_p.write_text(json.dumps(build_unified_recipe_dict(resolve_recipe(3.3))), encoding="utf-8")

    bad_invocations: list[list[str]] = [
        ["presets", "--unified", "--presets", str(cfg_p)],
        ["run", "--config", str(cfg_p), "--unified", "--site", str(site_p), "--dry-run"],
        ["run", "--bpw", "3.3", "--unified", "--presets", str(cfg_p), "--site", str(site_p)],
        [
            "run",
            "--config",
            str(cfg_p),
            "--expert-calib-bundle",
            f"{sv['calib_root']}/b.json",
            "--site",
            str(site_p),
            "--dry-run",
        ],
        [
            "run",
            "--bpw",
            "4.2",
            "--expert-calib-bundle",
            f"{sv['calib_root']}/b.json",
            "--site",
            str(site_p),
            "--dry-run",
        ],
        [
            "validate",
            "--config",
            str(cfg_p),
            "--dense-calib-bundle",
            f"{sv['calib_root']}/b.json",
            "--site",
            str(site_p),
        ],
    ]
    for argv in bad_invocations:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(argv)
        assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="Unsupported target_bpw"):
        cli.main(["validate", "--bpw", "3.75", "--site", str(site_p)])

    # Bundle path outside site allowed_read_roots fails closed at config parse time.
    outside_b = tmp_path / "outside.bundle.json"
    outside_b.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="outside site allowed_read_roots"):
        cli.main(
            [
                "validate",
                "--bpw",
                "3.3",
                "--expert-calib-bundle",
                str(outside_b),
                "--site",
                str(site_p),
            ]
        )


def test_v2_atomic_all_rejects_out_dir_inside_job_dir_and_packed_experts_dir(
    tmp_path: Path,
) -> None:
    site_p, sv = _make_site(tmp_path)
    job_dir = Path(sv["candidate_root"]) / "shared_job"
    out_inside = job_dir / "experts"
    with pytest.raises(ValueError, match="must not be inside job_dir"):
        cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--unified",
                "--site",
                str(site_p),
                "--job-dir",
                str(job_dir),
                "--out-dir",
                str(out_inside),
                "--stage",
                "all",
                "--dry-run",
            ]
        )

    out_ok = Path(sv["candidate_root"]) / "ckpt_42"
    with pytest.raises(ValueError, match="--packed-experts-dir is unsupported with unified atomic"):
        cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--unified",
                "--site",
                str(site_p),
                "--out-dir",
                str(out_ok),
                "--packed-experts-dir",
                f"{sv['research_root']}/stage_a_4.2bpw",
                "--stage",
                "all",
                "--dry-run",
            ]
        )


def test_unified_cli_run_dispatches_atomic_all_and_redacts_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site_p, sv = _make_site(tmp_path)
    resolved = resolve_recipe(4.2)
    out_ckpt = Path(sv["candidate_root"]) / "u_4p10_f4_ckpt"
    lock_calls = 0

    def _fake_lock(_cfg: Any) -> Any:
        nonlocal lock_calls
        lock_calls += 1
        return nullcontext()

    with (
        mock.patch.object(cli.driver, "acquire_site_lock", side_effect=_fake_lock),
        mock.patch.object(
            cli.driver, "run_experts", return_value={"backends": {"triton": 2, "cuda": 1}}
        ) as m_exp,
        mock.patch.object(
            cli.driver,
            "run_export",
            return_value={"stage_d": {"verdict": "PASS"}, "backends": {"cuda": 3}},
        ) as m_ex,
    ):
        rc = cli.main(
            [
                "run",
                "--bpw",
                "4.2",
                "--unified",
                "--site",
                str(site_p),
                "--out-dir",
                str(out_ckpt),
                "--stage",
                "all",
            ]
        )
    assert rc == 0
    assert lock_calls == 1
    assert m_exp.call_count == 1 and m_ex.call_count == 1
    assert m_exp.call_args.kwargs["acquire_lock"] is False
    assert m_ex.call_args.kwargs["acquire_lock"] is False
    exp_dir = m_exp.call_args.kwargs["out_dir"]
    assert exp_dir == m_ex.call_args.kwargs["wave3_experts_dir"]
    assert exp_dir == m_ex.call_args.kwargs["job_dir"] / "experts"
    assert m_exp.call_args.kwargs["arm_name"] == f"{resolved.variant}_v2"
    assert m_ex.call_args.kwargs["out_dir"] == str(out_ckpt)
    raw = capsys.readouterr().out
    assert config.find_forbidden_public_terms(raw) == []
    assert "u_4p10_f4" not in raw
    res = json.loads(raw)
    assert res["ok"] is True
    assert res["variant"] == "4.2bpw"
    assert res["preset_id"] == "4.2bpw"
    assert res["policy_fingerprint"] == resolved.fingerprint()
    assert res["stages"] == ["experts", "export"]
    assert res["verdict"] == "PASS"
    assert res["backends"] == {"triton": 2, "cuda": 4}
    assert res["out_dir"] == "<redacted>"


@pytest.mark.parametrize("alloc_mode", ["inline", "repack"])
@pytest.mark.parametrize("no_assemble", [False, True])
def test_schema_v2_all_stage_matrix(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    alloc_mode: str,
    no_assemble: bool,
) -> None:
    site_p, sv = _make_site(tmp_path, name=f"mat_{alloc_mode}_{int(no_assemble)}")
    raw_cfg = build_unified_recipe_dict(resolve_recipe(4.2), no_assemble=no_assemble)
    if alloc_mode == "repack":
        pool_src = Path(sv["research_root"]) / "pool_src"
        pool_src.mkdir(parents=True, exist_ok=True)
        raw_cfg["allocation"] = {
            "mode": "repack",
            "source": str(pool_src),
            "pool_mask": True,
            "cost": {"cost_mode": "orig"},
        }
    cfg_p = tmp_path / f"cfg_{alloc_mode}_{int(no_assemble)}.json"
    cfg_p.write_text(json.dumps(raw_cfg), encoding="utf-8")
    out_dir = Path(sv["candidate_root"]) / "ckpt_out"

    with (
        mock.patch.object(cli.driver, "acquire_site_lock", return_value=nullcontext()),
        mock.patch.object(cli.driver, "run_experts", return_value={"backends": {"a": 1}}) as m_exp,
        mock.patch.object(cli.driver, "run_repack", return_value={"backends": {"a": 2}}) as m_rep,
        mock.patch.object(
            cli.driver, "run_stage_b", return_value={"backends": {"a": 3, "d": 1}}
        ) as m_sb,
        mock.patch.object(
            cli.driver,
            "run_export",
            return_value={"stage_d": {"verdict": "PASS"}, "backends": {"a": 4, "e": 1}},
        ) as m_ex,
    ):
        rc = cli.main(
            [
                "run",
                "--config",
                str(cfg_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_dir),
                "--stage",
                "all",
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    from erallm_quant.cli_alloc import build_plan

    assert build_plan(config.load_config(cfg_p, site=site_p))["stages"] == payload["stages"]
    first_mock = m_exp if alloc_mode == "inline" else m_rep
    assert first_mock.call_count == 1
    assert (m_rep if alloc_mode == "inline" else m_exp).call_count == 0
    assert first_mock.call_args.kwargs["acquire_lock"] is False
    if alloc_mode == "repack":
        assert "force" not in first_mock.call_args.kwargs
    first_name = "experts" if alloc_mode == "inline" else "allocate"
    if no_assemble:
        assert m_sb.call_count == 1 and m_ex.call_count == 0
        assert "arm_name" not in first_mock.call_args.kwargs
        assert m_sb.call_args.kwargs["out_dir"] == out_dir / "stage_b_job" / "out"
        assert m_sb.call_args.kwargs["job_dir"] == out_dir / "stage_b_job"
        assert payload["stages"] == [first_name, "dense"]
        assert payload["backends"] == {"a": (4 if alloc_mode == "inline" else 5), "d": 1}
        assert "dense_job_dir" in payload
    else:
        assert m_ex.call_count == 1 and m_sb.call_count == 0
        assert first_mock.call_args.kwargs["arm_name"] == raw_cfg["dense"]["expert_arm"]
        assert first_mock.call_args.kwargs["out_dir"] == m_ex.call_args.kwargs["wave3_experts_dir"]
        assert payload["stages"] == [first_name, "export"]
        assert payload["backends"] == {"a": (5 if alloc_mode == "inline" else 6), "e": 1}
        assert payload["verdict"] == "PASS"


def test_unified_inline_allocate_missing_costs_and_ple_maps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from erallm_quant.dense import policy as dense_policy
    from erallm_quant.driver.experts_stage import _build_cost_envelope_specs
    from erallm_quant.policy import PLE_ARM_BY_BITS as full_ple_map

    assert set(full_ple_map) == {2, 3, 4, 5, 6}
    assert set(dense_policy.PLE_ARM_BY_BITS) == {3, 4, 5, 6}
    assert all(dense_policy.PLE_ARM_BY_BITS[b] == full_ple_map[b] for b in (3, 4, 5, 6))

    site_p, sv = _make_site(tmp_path, name="alloc_missing_costs")
    out_dir = Path(sv["candidate_root"]) / "alloc_out"
    err_re = r"inline --stage allocate requires --costs-dir or allocation\.costs_dir"

    for rate in ("3.3", "4.2", "5.1", "6.1"):
        base_argv = [
            "run",
            "--bpw",
            rate,
            "--unified",
            "--site",
            str(site_p),
            "--out-dir",
            str(out_dir),
            "--stage",
            "allocate",
        ]
        with pytest.raises(ValueError, match=err_re):
            cli.main([*base_argv, "--dry-run"])
        with pytest.raises(ValueError, match=err_re):
            cli.main(base_argv)

    raw_none = build_unified_recipe_dict(resolve_recipe(4.2))
    raw_none["allocation"]["envelope"] = "none"
    raw_null = build_unified_recipe_dict(resolve_recipe(4.2))
    raw_null["allocation"]["cost"]["cost_mode"] = "orig"
    raw_null["allocation"]["envelope"] = None
    assert _build_cost_envelope_specs(config.parse_config(raw_none, site=site_p))[1] == "none"
    assert _build_cost_envelope_specs(config.parse_config(raw_null, site=site_p))[1] is None
    assert capsys.readouterr().out == ""


def test_inline_allocate_dry_run_costs_resolution_and_sibling_stages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site_p, sv = _make_site(tmp_path, name="alloc_costs_cases")
    research = Path(sv["research_root"])
    out_dir = Path(sv["candidate_root"]) / "alloc_out"
    costs_cli = research / "mckp_costs_cli"
    costs_cfg = research / "mckp_costs_cfg"
    costs_cli.mkdir(parents=True, exist_ok=True)
    costs_cfg.mkdir(parents=True, exist_ok=True)
    err_re = r"inline --stage allocate requires --costs-dir or allocation\.costs_dir"

    # Inline --config without costs fails closed in both dry-run and live execution.
    raw_inline = build_unified_recipe_dict(resolve_recipe(3.3))
    cfg_no_costs = tmp_path / "inline_no_costs.json"
    cfg_no_costs.write_text(json.dumps(raw_inline), encoding="utf-8")
    cfg_argv = [
        "run",
        "--config",
        str(cfg_no_costs),
        "--site",
        str(site_p),
        "--out-dir",
        str(out_dir),
        "--stage",
        "allocate",
    ]
    with pytest.raises(ValueError, match=err_re):
        cli.main([*cfg_argv, "--dry-run"])
    with pytest.raises(ValueError, match=err_re):
        cli.main(cfg_argv)

    # Empty/whitespace --costs-dir fails closed; symlink escaping read roots fails closed.
    for empty_val in ("", "   "):
        with pytest.raises(ValueError, match=err_re):
            cli.main([*cfg_argv, "--costs-dir", empty_val, "--dry-run"])
    outside = tmp_path / "outside_costs"
    outside.mkdir(parents=True, exist_ok=True)
    sym_escape = research / "sym_outside_costs"
    sym_escape.symlink_to(outside)
    with pytest.raises(ValueError, match=r"costs_dir.*outside site allowed_read_roots"):
        cli.main([*cfg_argv, "--costs-dir", str(sym_escape), "--dry-run"])

    # Unified --bpw 3.3 --stage allocate --costs-dir <valid_dir> --dry-run succeeds cleanly.
    rc = cli.main(
        [
            "run",
            "--bpw",
            "3.3",
            "--unified",
            "--site",
            str(site_p),
            "--out-dir",
            str(out_dir),
            "--stage",
            "allocate",
            "--costs-dir",
            str(costs_cli),
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert config.find_forbidden_public_terms(raw_out) == []
    spec = json.loads(raw_out)
    assert spec["inprocess_stages"] == ["allocate"]
    assert spec["inprocess_allocate"]["costs_dir"] == str(costs_cli.resolve())
    assert spec["inprocess_allocate"]["layers"] == list(range(40))
    assert spec["inprocess_allocate"]["alloc_plan_path"] == str(
        (out_dir / "alloc_plan.json").resolve()
    )
    assert spec["inprocess_allocate"]["cross_layer"]["u_ref"] == 2384

    # Config allocation.costs_dir succeeds without --costs-dir and is overridden by --costs-dir.
    raw_with_costs = build_unified_recipe_dict(resolve_recipe(3.3))
    raw_with_costs["allocation"]["costs_dir"] = str(costs_cfg)
    cfg_with_costs = tmp_path / "inline_with_costs.json"
    cfg_with_costs.write_text(json.dumps(raw_with_costs), encoding="utf-8")
    base_with_costs = [
        "run",
        "--config",
        str(cfg_with_costs),
        "--site",
        str(site_p),
        "--out-dir",
        str(out_dir),
        "--stage",
        "allocate",
        "--dry-run",
    ]
    assert cli.main(base_with_costs) == 0
    spec_cfg = json.loads(capsys.readouterr().out)
    assert spec_cfg["inprocess_stages"] == ["allocate"]
    assert spec_cfg["inprocess_allocate"]["costs_dir"] == str(costs_cfg.resolve())

    assert cli.main([*base_with_costs, "--costs-dir", str(costs_cli)]) == 0
    spec_ovr = json.loads(capsys.readouterr().out)
    assert spec_ovr["inprocess_stages"] == ["allocate"]
    assert spec_ovr["inprocess_allocate"]["costs_dir"] == str(costs_cli.resolve())

    # Empty CLI --costs-dir overrides config and fails closed instead of resolving cwd.
    with pytest.raises(ValueError, match=err_re):
        cli.main([*base_with_costs, "--costs-dir", ""])

    # Repack mode --stage allocate --dry-run keeps reading allocation.source without --costs-dir.
    pool_src = research / "repack_pool"
    pool_src.mkdir(parents=True, exist_ok=True)
    raw_repack = build_unified_recipe_dict(resolve_recipe(3.3))
    raw_repack["allocation"] = {
        "mode": "repack",
        "source": str(pool_src),
        "pool_mask": True,
        "cost": {"cost_mode": "orig"},
    }
    cfg_repack = tmp_path / "repack_alloc.json"
    cfg_repack.write_text(json.dumps(raw_repack), encoding="utf-8")
    assert (
        cli.main(
            [
                "run",
                "--config",
                str(cfg_repack),
                "--site",
                str(site_p),
                "--out-dir",
                str(out_dir),
                "--stage",
                "allocate",
                "--dry-run",
            ]
        )
        == 0
    )
    spec_rep = json.loads(capsys.readouterr().out)
    assert spec_rep["inprocess_stages"] == ["allocate"]
    assert spec_rep["inprocess_repack"]["costs_dir"] == f"{pool_src}/mckp_costs"

    # Sibling stages without costs still succeed cleanly.
    exp_dir = research / "experts_dir"
    exp_dir.mkdir(parents=True, exist_ok=True)
    for stg, extra, exp_stages in (
        ("all", [], ["experts", "export"]),
        ("experts", [], ["experts"]),
        ("dense", [], ["dense"]),
        ("export", ["--experts-dir", str(exp_dir)], ["export"]),
    ):
        assert (
            cli.main(
                [
                    "run",
                    "--bpw",
                    "3.3",
                    "--unified",
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(out_dir),
                    "--stage",
                    stg,
                    *extra,
                    "--dry-run",
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["inprocess_stages"] == exp_stages
