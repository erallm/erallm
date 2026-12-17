"""0-GPU unit tests for `erallm-eval` core protocol and backward-compatible CLI."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest

import erallm_eval
from erallm_eval import Evidence, Protocol, Subject, paired_bootstrap_ratio
from erallm_eval.cli import main as cli_main


def test_public_all_snapshot() -> None:
    assert sorted(erallm_eval.__all__) == [
        "ComparisonRecord",
        "Evidence",
        "EvidenceBundle",
        "McNemarResult",
        "PackManifest",
        "PairedDelta",
        "PromptMode",
        "Protocol",
        "ReplayCheckSummary",
        "ReplayMismatch",
        "RunConfig",
        "RunRecord",
        "RunSummary",
        "ScoreSummary",
        "ServerProfile",
        "Subject",
        "__version__",
        "build_completion_payload",
        "classify_truncation",
        "compare_binary_metrics",
        "detect_repetition_loop",
        "exact_mcnemar",
        "extract_gsm8k_answer",
        "extract_mmlu_answer",
        "grade_gsm8k",
        "grade_ifeval",
        "grade_mmlu",
        "holm_bonferroni",
        "inspect_checkpoint_manifest",
        "paired_bootstrap_diff",
        "paired_bootstrap_ratio",
        "run_benchmark",
        "verify_pack",
    ]
    assert isinstance(erallm_eval.__version__, str) and erallm_eval.__version__


def test_paired_bootstrap_ratio_detects_improvement() -> None:
    ref = np.array([0.050, 0.052, 0.049, 0.051, 0.053, 0.048], dtype=np.float64)
    cand = ref * 0.95
    delta, lo, hi = paired_bootstrap_ratio(cand, ref, n_boot=500, seed=42)
    assert delta == pytest.approx(-5.0)
    assert lo < 0.0 and hi < 0.0

    subj = Subject(id="erallm-4b", runtime="erallm", is_baseline=False)
    proto = Protocol(id="public-kld-530k", sealed=False, metric="kld")
    ev = Evidence(
        protocol_id=proto.id, subject_id=subj.id, point_estimate=delta, ci_lo=lo, ci_hi=hi
    )
    assert ev.point_estimate < 0.0

    for bad_n in (0, -5, False):
        with pytest.raises(ValueError, match="n_boot must be an int >= 1"):
            paired_bootstrap_ratio(cand, ref, n_boot=bad_n)


def test_cli_version() -> None:
    assert cli_main(["--version"]) == 0


def test_cli_bootstrap_json_and_text(tmp_path: Path) -> None:
    ref_vals = [0.050, 0.052, 0.049, 0.051, 0.053, 0.048]
    cand_vals = [v * 0.95 for v in ref_vals]
    ref_p = tmp_path / "ref.json"
    cand_p = tmp_path / "cand.json"
    ref_p.write_text(json.dumps(ref_vals), encoding="utf-8")
    cand_p.write_text(json.dumps({"values": cand_vals}), encoding="utf-8")

    expected = paired_bootstrap_ratio(
        np.asarray(cand_vals, dtype=np.float64),
        np.asarray(ref_vals, dtype=np.float64),
        n_boot=500,
        seed=42,
    )

    out_json = io.StringIO()
    with redirect_stdout(out_json):
        rc = cli_main(
            [
                "bootstrap",
                "--candidate",
                str(cand_p),
                "--reference",
                str(ref_p),
                "--resamples",
                "500",
                "--seed",
                "42",
                "--json",
            ]
        )
    assert rc == 0
    data = json.loads(out_json.getvalue())
    assert data["status"] == "ok"
    assert data["n"] == 6
    assert data["resamples"] == 500
    assert data["seed"] == 42
    assert data["delta_pct"] == pytest.approx(expected[0])
    assert data["ci_lo_pct"] == pytest.approx(expected[1])
    assert data["ci_hi_pct"] == pytest.approx(expected[2])
    assert data["significant_95"] is True

    out_txt = io.StringIO()
    with redirect_stdout(out_txt):
        rc_txt = cli_main(
            [
                "bootstrap",
                "--candidate",
                str(cand_p),
                "--reference",
                str(ref_p),
                "--resamples",
                "200",
                "--seed",
                "7",
            ]
        )
    assert rc_txt == 0
    assert "paired bootstrap (n=6, resamples=200, seed=7)" in out_txt.getvalue()
    assert "-5.0000%" in out_txt.getvalue()


def test_cli_bootstrap_rejects_bad_inputs(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps([1.0, 2.0]), encoding="utf-8")
    b.write_text(json.dumps([1.0]), encoding="utf-8")

    err = io.StringIO()
    with redirect_stderr(err):
        assert cli_main(["bootstrap", "--candidate", str(a), "--reference", str(b)]) == 1
    assert "equal shape" in err.getvalue()

    bad_bool = tmp_path / "bool.json"
    bad_bool.write_text(json.dumps([True, 1.0]), encoding="utf-8")
    out_err = io.StringIO()
    with redirect_stdout(out_err):
        rc_b = cli_main(
            ["bootstrap", "--candidate", str(bad_bool), "--reference", str(a), "--json"]
        )
    assert rc_b == 1
    assert json.loads(out_err.getvalue())["status"] == "error"

    err_res = io.StringIO()
    with redirect_stderr(err_res):
        assert (
            cli_main(
                ["bootstrap", "--candidate", str(a), "--reference", str(a), "--resamples", "0"]
            )
            == 1
        )
    assert "--resamples must be >= 1" in err_res.getvalue()


def test_paired_bootstrap_ratio_nonproportional_api_and_cli(tmp_path: Path) -> None:
    ref_vals = [1.0, 2.0, 4.0, 5.0, 8.0, 10.0]
    cand_vals = [0.90, 1.94, 3.68, 4.90, 7.60, 9.20]
    ref = np.asarray(ref_vals, dtype=np.float64)
    cand = np.asarray(cand_vals, dtype=np.float64)
    n_boot = 500
    seed = 42

    idx = np.random.default_rng(seed).integers(0, ref.size, size=(n_boot, ref.size))
    boot_ratios = cand[idx].mean(axis=1) / ref[idx].mean(axis=1)
    exp_delta = (float(cand.mean()) / float(ref.mean()) - 1.0) * 100.0
    exp_lo, exp_hi = (float(v) for v in (np.percentile(boot_ratios, [2.5, 97.5]) - 1.0) * 100.0)

    delta, lo, hi = paired_bootstrap_ratio(cand, ref, n_boot=n_boot, seed=seed)
    assert lo < delta < hi < 0.0
    assert delta == pytest.approx(exp_delta)
    assert lo == pytest.approx(exp_lo)
    assert hi == pytest.approx(exp_hi)

    ref_p = tmp_path / "ref_nonprop.json"
    cand_p = tmp_path / "cand_nonprop.json"
    ref_p.write_text(json.dumps(ref_vals), encoding="utf-8")
    cand_p.write_text(json.dumps({"values": cand_vals}), encoding="utf-8")

    out_json = io.StringIO()
    with redirect_stdout(out_json):
        rc_json = cli_main(
            [
                "bootstrap",
                "--candidate",
                str(cand_p),
                "--reference",
                str(ref_p),
                "--resamples",
                str(n_boot),
                "--seed",
                str(seed),
                "--json",
            ]
        )
    assert rc_json == 0
    data = json.loads(out_json.getvalue())
    assert data["status"] == "ok"
    assert data["n"] == len(ref_vals)
    assert data["resamples"] == n_boot
    assert data["seed"] == seed
    assert data["candidate_mean"] == pytest.approx(float(cand.mean()))
    assert data["reference_mean"] == pytest.approx(float(ref.mean()))
    assert data["delta_pct"] == pytest.approx(exp_delta)
    assert data["ci_lo_pct"] == pytest.approx(exp_lo)
    assert data["ci_hi_pct"] == pytest.approx(exp_hi)
    assert data["ci_lo_pct"] < data["delta_pct"] < data["ci_hi_pct"]
    assert data["significant_95"] is True

    out_txt = io.StringIO()
    with redirect_stdout(out_txt):
        rc_txt = cli_main(
            [
                "bootstrap",
                "--candidate",
                str(cand_p),
                "--reference",
                str(ref_p),
                "--resamples",
                str(n_boot),
                "--seed",
                str(seed),
            ]
        )
    assert rc_txt == 0
    txt = out_txt.getvalue()
    assert f"paired bootstrap (n={len(ref_vals)}, resamples={n_boot}, seed={seed})" in txt
    assert f"candidate_mean = {float(cand.mean()):.6f}" in txt
    assert f"reference_mean = {float(ref.mean()):.6f}" in txt
    assert f"{exp_delta:+.4f}% (95% CI [{exp_lo:+.4f}%, {exp_hi:+.4f}%])" in txt


def test_paired_bootstrap_ratio_preserves_pairing_alignment() -> None:
    ref = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    cand = ref * np.array([0.94, 0.96, 0.95, 0.95], dtype=np.float64)
    cand_unpaired = cand[::-1]

    paired_delta, paired_lo, paired_hi = paired_bootstrap_ratio(cand, ref, n_boot=1000, seed=42)
    unpaired_delta, unpaired_lo, unpaired_hi = paired_bootstrap_ratio(
        cand_unpaired, ref, n_boot=1000, seed=42
    )

    paired_width = paired_hi - paired_lo
    unpaired_width = unpaired_hi - unpaired_lo

    assert unpaired_delta == pytest.approx(paired_delta)
    assert -6.0 <= paired_lo < paired_delta < paired_hi <= -4.0
    assert paired_width < 2.0
    assert unpaired_lo < paired_lo
    assert unpaired_hi > paired_hi
    assert unpaired_width > 100.0
    assert unpaired_width > 50.0 * paired_width
