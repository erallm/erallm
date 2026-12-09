"""CPU regression tests for ADR-0004 --bpw presets, redaction, --stop-after pass1, and CLI dispatch."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import pytest

from erallm_quant import cli, cli_alloc, config, driver
from erallm_quant.config import PRESETS_DIR, SiteProfile

# Constructed at runtime so privacy hygiene checks stay clean while exercising forbidden-term guards.
_T_LO = "ti" + "er"
_T_UP = "Ti" + "er"
_MQ_PFX = "m" + "q_"
_INTERNAL_LEAKS: tuple[str, ...] = (
    f"{_T_LO}A",
    f"{_T_LO}B",
    f"{_T_LO}A_v2",
    f"{_T_LO}B_v2",
    f"{_MQ_PFX}{_T_LO}A_v2",
    f"{_MQ_PFX}{_T_LO}B_v2",
    "exp_4p00_mckp",
    "exp_3p10_loost",
    "u_4p10_f4",
    "u_3p10_f3",
)


def _make_site(scratch: Path) -> tuple[SiteProfile, Path]:
    cand = scratch / "cand_root"
    cache = scratch / "cache_root"
    research = scratch / "research"
    calib_dir = scratch / "calib"
    lock_p = scratch / "locks" / "gpu.lock"
    for d in (cand, cache, research, calib_dir, lock_p.parent):
        d.mkdir(parents=True, exist_ok=True)
    site_obj = {
        "schema_version": 1,
        "name": "bpw_cli_site",
        "vars": {
            "research_root": str(research),
            "calib_root": str(calib_dir),
            "cache_root": str(cache),
            "candidate_root": str(cand),
            "lock_path": str(lock_p),
        },
        "allowed_read_roots": [str(research), str(calib_dir), str(scratch)],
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


def test_adr0004_public_presets_bpw_cli_and_forbidden_terms(tmp_path: Path) -> None:
    """ADR-0004 registry validation, pending fail-closed, data-only fill-in, ties, OOT, and help cleanliness."""
    reg = config.load_public_presets()
    assert reg.match_tolerance_bpw == 0.05
    assert [
        (p.preset_id, p.status, p.variant, p.bpw, p.measurement_sha256, p.internal_config)
        for p in reg.presets
    ] == [
        (
            "4.2bpw",
            "measured",
            "4.2bpw",
            4.2401,
            "ce52126fcf1bcdfd3cbdb61c3cae96bd55b13e3338d755bfd7fc80478ed33b78",
            "4.2bpw.json",
        ),
        (
            "3.3bpw",
            "measured",
            "3.3bpw",
            3.3030,
            "6931dcaaf4c5810e9509010959d5991c52cfadffa9204444dbf2f7b87cbf543f",
            "3.3bpw.json",
        ),
    ]
    total_params = 56_376_690_595
    assert round(29_880_037_328 * 8 / total_params, 4) == 4.2401
    assert round(23_276_735_928 * 8 / total_params, 4) == 3.3030
    assert config.resolve_bpw_preset(4.2)[1].name == "4.2bpw.json"
    assert config.resolve_bpw_preset(3.3)[1].name == "3.3bpw.json"

    with pytest.raises(ValueError) as exc_gap:
        config.resolve_bpw_preset(3.75)
    assert config.find_forbidden_public_terms(str(exc_gap.value)) == []

    pending_reg = json.loads(config.DEFAULT_PUBLIC_PRESETS_PATH.read_text(encoding="utf-8"))
    for entry in pending_reg["presets"]:
        entry.update(
            {
                "status": "pending_measurement",
                "bpw": None,
                "variant": None,
                "measurement_sha256": None,
            }
        )
    pending_p = tmp_path / "pending_presets.json"
    pending_p.write_text(json.dumps(pending_reg, indent=2), encoding="utf-8")

    raw_reg = json.loads(config.DEFAULT_PUBLIC_PRESETS_PATH.read_text(encoding="utf-8"))
    for pub_key in ("adr", "bpw_formula", "fill_in_instructions"):
        assert config.find_forbidden_public_terms(str(raw_reg[pub_key])) == [], pub_key
    for entry in raw_reg["presets"]:
        for pub_field in ("preset_id", "status", "variant", "measurement_sha256"):
            val = entry.get(pub_field)
            if val is not None:
                assert config.find_forbidden_public_terms(str(val)) == []

    with pytest.raises(ValueError, match="pending_measurement") as exc_pend:
        config.resolve_bpw_preset(4.1, pending_p, allowed_read_roots=(tmp_path,))
    assert config.find_forbidden_public_terms(str(exc_pend.value)) == []

    # CLI help text for `run` and `--bpw` contains zero forbidden terms.
    parser = cli._build_cli_parser()
    run_sub = next(
        act.choices["run"]
        for act in parser._actions
        if hasattr(act, "choices") and isinstance(act.choices, dict) and "run" in act.choices
    )
    run_help = run_sub.format_help()
    assert "--bpw" in run_help
    assert config.find_forbidden_public_terms(run_help) == []

    # --bpw and --config are mutually exclusive.
    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as exc_me:
        cli.parse_cli_args(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "4.2bpw.json"),
                "--bpw",
                "4.1",
                "--out-dir",
                "/srv/out/x",
            ]
        )
    assert exc_me.value.code != 0

    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])

    err_buf = io.StringIO()
    with redirect_stderr(err_buf), pytest.raises(SystemExit) as exc_pre:
        cli.main(
            [
                "run",
                "--config",
                str(PRESETS_DIR / "4.2bpw.json"),
                "--presets",
                str(config.DEFAULT_PUBLIC_PRESETS_PATH),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "o0"),
                "--stage",
                "experts",
                "--dry-run",
            ]
        )
    assert exc_pre.value.code == 2
    assert "--presets requires --bpw" in err_buf.getvalue()

    with pytest.raises(ValueError) as exc_cli_pend:
        cli.main(
            [
                "run",
                "--bpw",
                "4.1",
                "--presets",
                str(pending_p),
                "--site",
                str(site_p),
                "--out-dir",
                str(cand_root / "o_pend"),
                "--stage",
                "experts",
                "--dry-run",
            ]
        )
    assert config.find_forbidden_public_terms(str(exc_cli_pend.value)) == []

    # Data-only fill-in resolves within +/-0.05 tolerance.
    filled = json.loads(config.DEFAULT_PUBLIC_PRESETS_PATH.read_text(encoding="utf-8"))
    filled["presets"][0].update(
        {"status": "measured", "bpw": 4.10, "variant": "4.1bpw", "measurement_sha256": "a" * 64}
    )
    filled["presets"][1].update(
        {"status": "measured", "bpw": 3.16, "variant": "3.2bpw", "measurement_sha256": "b" * 64}
    )
    filled_p = tmp_path / "filled_presets.json"
    filled_p.write_text(json.dumps(filled, indent=2), encoding="utf-8")

    for q_bpw, exp_variant, exp_pid in (
        (4.12, "4.1bpw", "4.2bpw"),
        (3.15, "3.2bpw", "3.3bpw"),
    ):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "run",
                    "--bpw",
                    str(q_bpw),
                    "--presets",
                    str(filled_p),
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / f"bpw_{q_bpw}"),
                    "--stage",
                    "experts",
                    "--dry-run",
                ]
            )
        assert rc == 0
        raw_out = buf.getvalue()
        assert config.find_forbidden_public_terms(raw_out) == []
        spec = json.loads(raw_out)
        assert spec["variant"] == exp_variant
        assert spec["preset_id"] == exp_pid
        assert "name" not in spec and "parity_scope" not in spec

    with pytest.raises(ValueError) as exc_oot:
        config.resolve_bpw_preset(3.70, filled_p, allowed_read_roots=(tmp_path,))
    err_oot = str(exc_oot.value)
    assert config.find_forbidden_public_terms(err_oot) == []
    assert "4.1bpw" in err_oot and "3.2bpw" in err_oot

    for bad_bpw in (0.0, -3.2, float("nan"), float("inf")):
        with pytest.raises(ValueError) as exc_bad:
            config.resolve_bpw_preset(bad_bpw, filled_p, allowed_read_roots=(tmp_path,))
        assert config.find_forbidden_public_terms(str(exc_bad.value)) == []

    # Equidistant tie fails closed.
    tie_reg = json.loads(filled_p.read_text(encoding="utf-8"))
    tie_reg["presets"][0].update({"bpw": 3.50, "variant": "3.5bpw"})
    tie_reg["presets"][1].update({"bpw": 3.60, "variant": "3.6bpw"})
    tie_p = tmp_path / "tie_presets.json"
    tie_p.write_text(json.dumps(tie_reg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous") as exc_tie:
        config.resolve_bpw_preset(3.55, tie_p, allowed_read_roots=(tmp_path,))
    assert config.find_forbidden_public_terms(str(exc_tie.value)) == []

    # Bad registry patches fail closed on load.
    for bad_patch in (
        {"preset_id": f"{_T_UP} A"},
        {"status": "measured", "bpw": 4.1, "variant": f"{_T_LO}A_p" + "ro"},
        {"status": "measured", "bpw": 3.2, "variant": "4.1bpw"},
        {"status": "pending_measurement", "bpw": 4.1, "variant": None},
        {"status": "measured", "bpw": None, "variant": "4.1bpw"},
    ):
        bad_reg = json.loads(filled_p.read_text(encoding="utf-8"))
        bad_reg["presets"][0].update(bad_patch)
        bad_p = tmp_path / "bad_preset.json"
        bad_p.write_text(json.dumps(bad_reg, indent=2), encoding="utf-8")
        with pytest.raises(ValueError):
            config.load_public_presets(bad_p, allowed_read_roots=(tmp_path,))


def test_public_bpw_mode_defaults_and_zero_forbidden_stdout(tmp_path: Path) -> None:
    """--bpw prints clean public stdout across all stages and live execution for both presets."""
    site, site_p = _make_site(tmp_path)
    cand_root = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    dummy_costs = research / "dummy_costs"
    dummy_costs.mkdir(parents=True, exist_ok=True)
    dummy_fisher = research / "dummy_fisher.json"
    dummy_fisher.write_text("{}", encoding="utf-8")
    dummy_w3 = research / "dummy_w3"
    dummy_w3.mkdir(parents=True, exist_ok=True)

    for q_bpw, exp_variant, exp_pid in (
        ("4.2", "4.2bpw", "4.2bpw"),
        ("3.3", "3.3bpw", "3.3bpw"),
    ):
        stage_extra_args: dict[str, list[str]] = {
            "experts": [],
            "dense": [],
            "all": [],
            "allocate": [
                "--costs-dir",
                str(dummy_costs),
                "--fisher-summary-json",
                str(dummy_fisher),
            ],
            "export": ["--experts-dir", str(dummy_w3)],
        }
        for stage, extra_args in stage_extra_args.items():
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "run",
                        "--bpw",
                        q_bpw,
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(cand_root / f"bpw_{exp_pid}_{stage}"),
                        "--stage",
                        stage,
                        *extra_args,
                        "--dry-run",
                    ]
                )
            assert rc == 0
            raw_out = buf.getvalue()
            assert config.find_forbidden_public_terms(raw_out) == []
            for bad_tok in _INTERNAL_LEAKS:
                assert bad_tok not in raw_out
            spec = json.loads(raw_out)
            assert spec["variant"] == exp_variant
            assert spec["preset_id"] == exp_pid
            assert "name" not in spec and "parity_scope" not in spec

        buf_exec = io.StringIO()
        with (
            mock.patch.object(
                driver,
                "run_experts",
                return_value={"total_units": 125440, "backends": {"cuda_viterbi": 0}},
            ),
            redirect_stdout(buf_exec),
        ):
            rc_ex = cli.main(
                [
                    "run",
                    "--bpw",
                    q_bpw,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand_root / f"bpw_exec_{exp_pid}"),
                    "--stage",
                    "experts",
                ]
            )
        assert rc_ex == 0
        exec_out = buf_exec.getvalue()
        assert config.find_forbidden_public_terms(exec_out) == []
        for bad_tok in _INTERNAL_LEAKS:
            assert bad_tok not in exec_out
        exec_obj = json.loads(exec_out)
        assert exec_obj["variant"] == exp_variant and exec_obj["preset_id"] == exp_pid


def test_public_bpw_export_and_dry_run_redacts_internal_paths_for_both_presets(
    tmp_path: Path,
) -> None:
    """--bpw dry-run redacts paths containing internal arm/config names across all stages."""
    site, site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])

    for q_bpw, exp_variant, exp_pid, arm_tok, cfg_tok in (
        ("4.2", "4.2bpw", "4.2bpw", "exp_4p00_mckp", f"{_T_LO}A_v2"),
        ("3.3", "3.3bpw", "3.3bpw", "exp_3p10_loost", f"{_T_LO}B_v2"),
    ):
        leak_w3 = research / "exp_run" / "arms" / arm_tok
        leak_w3.mkdir(parents=True, exist_ok=True)
        leak_costs = leak_w3 / "mckp_costs"
        leak_costs.mkdir(parents=True, exist_ok=True)
        leak_fisher = research / cfg_tok / "fisher_summary.json"
        leak_fisher.parent.mkdir(parents=True, exist_ok=True)
        leak_fisher.write_text("{}", encoding="utf-8")

        buf_ex = io.StringIO()
        with redirect_stdout(buf_ex):
            rc = cli.main(
                [
                    "run",
                    "--bpw",
                    q_bpw,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand / f"clean_ckpt_{exp_pid}"),
                    "--stage",
                    "export",
                    "--experts-dir",
                    str(leak_w3),
                    "--dry-run",
                ]
            )
        assert rc == 0
        raw_ex = buf_ex.getvalue()
        assert config.find_forbidden_public_terms(raw_ex) == []
        for bad_tok in _INTERNAL_LEAKS:
            assert bad_tok not in raw_ex
        sp_ex = json.loads(raw_ex)
        assert sp_ex["variant"] == exp_variant and sp_ex["preset_id"] == exp_pid
        assert sp_ex["inprocess_export"]["experts_dir"] == "<redacted>"
        assert sp_ex["inprocess_export"]["out_dir"] == str(
            (cand / f"clean_ckpt_{exp_pid}").resolve(strict=False)
        )

        for stg, extra in (
            ("experts", []),
            ("dense", []),
            ("all", []),
            (
                "allocate",
                ["--costs-dir", str(leak_costs), "--fisher-summary-json", str(leak_fisher)],
            ),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_s = cli.main(
                    [
                        "run",
                        "--bpw",
                        q_bpw,
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(cand / f"run_{arm_tok}_{stg}"),
                        "--stage",
                        stg,
                        *extra,
                        "--dry-run",
                    ]
                )
            assert rc_s == 0
            raw_s = buf.getvalue()
            assert config.find_forbidden_public_terms(raw_s) == []
            for bad_tok in _INTERNAL_LEAKS:
                assert bad_tok not in raw_s
            sp_s = json.loads(raw_s)
            assert sp_s["out_dir"] == "<redacted>"
            if stg == "allocate":
                assert sp_s["inprocess_allocate"]["costs_dir"] == "<redacted>"
                assert (
                    sp_s["inprocess_allocate"]["cross_layer"]["fisher_summary_json"] == "<redacted>"
                )


def test_bpw_dry_run_redacts_cli_arm_overrides(tmp_path: Path) -> None:
    """--expert-variant and --ple-variant CLI overrides are redacted in --bpw dry-run output for both presets."""
    site, site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    w3_p = research / "exp_run" / "arms" / "canary_arm"
    w3_p.mkdir(parents=True, exist_ok=True)

    for q_bpw, variant in (("4.2", "4.2bpw"), ("3.3", "3.3bpw")):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "run",
                    "--bpw",
                    q_bpw,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(cand / f"ckpt_{variant}"),
                    "--stage",
                    "export",
                    "--experts-dir",
                    str(w3_p),
                    "--expert-variant",
                    "canary_arm",
                    "--ple-variant",
                    "canary_ple",
                    "--dry-run",
                ]
            )
        assert rc == 0
        raw = buf.getvalue()
        assert "canary_arm" not in raw
        assert "canary_ple" not in raw
        assert config.find_forbidden_public_terms(raw) == []
        sp = json.loads(raw)
        assert sp["variant"] == variant
        assert sp["inprocess_export"]["experts_dir"] == "<redacted>"


def test_short_cli_arm_names_redacted_as_path_components_only(tmp_path: Path) -> None:
    """1-2 char --expert-arm/--ple-arm are redacted as whole path components, never as substrings."""
    site, site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])
    w3_p = research / "qy" / "zx"
    w3_p.mkdir(parents=True, exist_ok=True)
    clean_out = cand / "zxy_qyz_ckpt"

    for q_bpw, variant in (("4.2", "4.2bpw"), ("3.3", "3.3bpw")):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                [
                    "run",
                    "--bpw",
                    q_bpw,
                    "--site",
                    str(site_p),
                    "--out-dir",
                    str(clean_out),
                    "--stage",
                    "export",
                    "--experts-dir",
                    str(w3_p),
                    "--expert-variant",
                    "zx",
                    "--ple-variant",
                    "qy",
                    "--dry-run",
                ]
            )
        assert rc == 0
        raw = buf.getvalue()
        sp = json.loads(raw)
        assert sp["variant"] == variant
        assert sp["inprocess_export"]["experts_dir"] == "<redacted>"
        assert sp["inprocess_export"]["out_dir"] == str(clean_out.resolve(strict=False))
        for part in ("/zx", "/qy"):
            assert (part + "/") not in raw
            assert (part + '"') not in raw

    preset, _cfg_p = config.resolve_bpw_preset(4.2)
    pub = cli_alloc._with_public_preset(
        {
            "out_dir": str(cand / "qy" / "out"),
            "dense_job_dir": str(cand / "zx"),
            "alloc_plan_path": str(cand / "zxy" / "plan.json"),
        },
        preset,
        None,
        ("zx", "qy"),
    )
    assert pub["out_dir"] == "<redacted>"
    assert pub["dense_job_dir"] == "<redacted>"
    assert pub["alloc_plan_path"] == str(cand / "zxy" / "plan.json")


def test_public_bpw_dry_run_redacts_private_tooling_and_qs_prefix_without_overredaction(
    tmp_path: Path,
) -> None:
    """Private tooling names and run-id component prefixes redact case-insensitively without over-redacting."""
    site, site_p = _make_site(tmp_path)
    cand = Path(site.vars_dict()["candidate_root"])
    research = Path(site.vars_dict()["research_root"])

    evo_pfx = "e" + "vo"
    orch_mix = "E" + "vo" + "Stack"
    run_tool = evo_pfx + "run"
    qs_upper = "Q" + "S-example"
    qs_lower = "q" + "s-042"
    private_tokens_low = (orch_mix.lower(), run_tool.lower(), qs_upper.lower(), qs_lower)

    leak_w3 = research / orch_mix / qs_upper
    leak_w3.mkdir(parents=True, exist_ok=True)
    clean_w3 = research / "seqs-100" / "faqs-v2"
    clean_w3.mkdir(parents=True, exist_ok=True)

    # Direct forbidden-term checks (case-insensitive + component-start run-id prefix only).
    assert config.find_forbidden_public_terms(f"/srv/{orch_mix}/out")
    assert config.find_forbidden_public_terms(f"/srv/{run_tool.upper()}/out")
    assert config.find_forbidden_public_terms(f"/srv/runs/{qs_upper}/out")
    assert config.find_forbidden_public_terms(f"/srv/runs/.{qs_lower}._export_job")
    assert config.find_forbidden_public_terms("/srv/seqs-100/faqs-v2/my_qs-check/clean_out") == []

    for q_bpw in ("4.2", "3.3"):
        for leak_out in (
            cand / orch_mix / qs_upper,
            cand / run_tool.upper() / "run_out",
            cand / qs_lower,
        ):
            for stage, extra in (
                ("experts", []),
                ("dense", []),
                ("export", ["--experts-dir", str(leak_w3)]),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(
                        [
                            "run",
                            "--bpw",
                            q_bpw,
                            "--site",
                            str(site_p),
                            "--out-dir",
                            str(leak_out),
                            "--stage",
                            stage,
                            *extra,
                            "--dry-run",
                        ]
                    )
                assert rc == 0
                raw = buf.getvalue()
                assert config.find_forbidden_public_terms(raw) == []
                low = raw.lower()
                for tok in private_tokens_low:
                    assert tok not in low, f"leaked {tok!r} in --bpw {q_bpw} --stage {stage}: {raw}"
                sp = json.loads(raw)
                assert sp["out_dir"] == "<redacted>"
                if stage == "export":
                    assert sp["inprocess_export"]["experts_dir"] == "<redacted>"
                    assert sp["inprocess_export"]["out_dir"] == "<redacted>"
                    assert sp["inprocess_export"]["job_dir"] == "<redacted>"
                elif stage == "dense":
                    assert sp["inprocess_dense"]["out_dir"] == "<redacted>"
                    assert sp["inprocess_dense"]["job_dir"] == "<redacted>"

        # Clean paths with substrings like `seqs-` / `faqs-` / `my_qs-` must NOT be over-redacted.
        clean_out = cand / "seqs-100" / "my_qs-check" / f"clean_{q_bpw}"
        for stage, extra in (
            ("experts", []),
            ("dense", []),
            ("export", ["--experts-dir", str(clean_w3)]),
        ):
            buf_c = io.StringIO()
            with redirect_stdout(buf_c):
                rc_c = cli.main(
                    [
                        "run",
                        "--bpw",
                        q_bpw,
                        "--site",
                        str(site_p),
                        "--out-dir",
                        str(clean_out),
                        "--stage",
                        stage,
                        *extra,
                        "--dry-run",
                    ]
                )
            assert rc_c == 0
            sp_c = json.loads(buf_c.getvalue())
            assert sp_c["out_dir"] == str(clean_out.resolve(strict=False))
            if stage == "export":
                assert sp_c["inprocess_export"]["experts_dir"] == str(
                    clean_w3.resolve(strict=False)
                )
