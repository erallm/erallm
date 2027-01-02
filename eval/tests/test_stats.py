"""0-GPU tests for paired bootstrap diff, log-space exact McNemar, and Holm-Bonferroni."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from erallm_eval import (
    ScoreSummary,
    compare_binary_metrics,
    exact_mcnemar,
    holm_bonferroni,
    paired_bootstrap_diff,
    paired_bootstrap_ratio,
    stats,
)
from erallm_eval.cli import main as cli_main


def _exact_mcnemar_reference(n10: int, n01: int) -> float:
    disc = n10 + n01
    if disc == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(disc, j) for j in range(k + 1)) / (2**disc))


def _make_binary_pair(
    n_both: int, n10: int, n01: int, n_neither: int
) -> tuple[list[int], list[int]]:
    a = [1] * n_both + [1] * n10 + [0] * n01 + [0] * n_neither
    b = [1] * n_both + [0] * n10 + [1] * n01 + [0] * n_neither
    return a, b


def test_paired_bootstrap_diff_deterministic_and_accepts_bools() -> None:
    cand = [True, True, True, False, True, True]
    ref = [True, False, True, False, False, True]
    d1 = paired_bootstrap_diff(cand, ref, n_boot=1000, seed=123)
    d2 = paired_bootstrap_diff([int(x) for x in cand], [int(x) for x in ref], n_boot=1000, seed=123)
    assert d1 == d2
    assert d1[0] == pytest.approx(2 / 6 * 100.0)
    assert d1[1] <= d1[0] <= d1[2]

    with pytest.raises(ValueError, match="equal shape"):
        paired_bootstrap_diff([1, 0], [1])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_diff([1.0, float("nan")], [1.0, 0.0])


@pytest.mark.parametrize(
    ("n10", "n01"),
    [
        (0, 0),  # disc = 0
        (8, 2),  # disc = 10 asymmetric
        (5, 5),  # disc = 10 symmetric
        (33, 17),  # disc = 50 asymmetric
        (25, 25),  # disc = 50 symmetric
    ],
)
def test_exact_mcnemar_matches_exact_combinatorics(n10: int, n01: int) -> None:
    a, b = _make_binary_pair(n_both=10, n10=n10, n01=n01, n_neither=5)
    res = exact_mcnemar(a, b)
    expected = _exact_mcnemar_reference(n10, n01)
    assert res.n == len(a)
    assert res.n10 == n10
    assert res.n01 == n01
    assert res.discordant == n10 + n01
    assert res.p_value == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_exact_mcnemar_no_overflow_at_disc_1500_and_2048() -> None:
    # Traditional `sum(comb(disc, j)) / (2 ** disc)` raises OverflowError for disc >= 1024.
    a_sym, b_sym = _make_binary_pair(n_both=100, n10=750, n01=750, n_neither=100)
    res_sym = exact_mcnemar(a_sym, b_sym)
    assert res_sym.discordant == 1500
    assert res_sym.p_value == pytest.approx(1.0)

    a_sig, b_sig = _make_binary_pair(n_both=50, n10=800, n01=700, n_neither=50)
    res_sig = exact_mcnemar(a_sig, b_sig)
    assert res_sig.discordant == 1500
    assert math.isfinite(res_sig.p_value)
    assert 0.0 < res_sig.p_value < 0.02

    a_ext, b_ext = _make_binary_pair(n_both=10, n10=1500, n01=0, n_neither=10)
    res_ext = exact_mcnemar(a_ext, b_ext)
    assert res_ext.discordant == 1500
    assert math.isfinite(res_ext.p_value)
    assert 0.0 <= res_ext.p_value < 1e-100

    a_2048, b_2048 = _make_binary_pair(n_both=0, n10=1060, n01=988, n_neither=0)
    res_2048 = exact_mcnemar(a_2048, b_2048)
    assert res_2048.discordant == 2048
    assert math.isfinite(res_2048.p_value)
    assert 0.0 < res_2048.p_value < 0.2


def test_exact_mcnemar_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="binary"):
        exact_mcnemar([0, 2], [0, 1])
    with pytest.raises(ValueError, match="equal length"):
        exact_mcnemar([1, 0, 1], [1, 0])
    with pytest.raises(ValueError, match="non-empty"):
        exact_mcnemar([], [])


def test_holm_bonferroni_exact_and_monotonic() -> None:
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.03]) == [pytest.approx(0.03)]

    raw = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> max(0.06, 0.04)=0.06
    adj = holm_bonferroni(raw)
    assert adj == [
        pytest.approx(0.03),
        pytest.approx(0.06),
        pytest.approx(0.06),
        pytest.approx(0.02),
    ]

    # Step-down monotonicity enforcement + clamping at 1.0
    assert holm_bonferroni([0.01, 0.012, 0.5]) == [
        pytest.approx(0.03),
        pytest.approx(0.03),
        pytest.approx(0.5),
    ]
    assert holm_bonferroni([0.4, 0.6]) == [pytest.approx(0.8), pytest.approx(0.8)]
    assert holm_bonferroni([0.6, 0.8]) == [pytest.approx(1.0), pytest.approx(1.0)]

    for bad in ([-0.01], [1.01], [float("nan")], [True]):
        with pytest.raises(ValueError):
            holm_bonferroni(bad)  # type: ignore[arg-type]


def test_compare_binary_metrics_and_cli_item_id_alignment(tmp_path: Path) -> None:
    cand_items = ["q3", "q1", "q2", "q4", "q5", "q6", "q7", "q8", "q9", "q10"]
    ref_items = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"]
    # Aligning by ID: candidate wins on q1..q8, ties on q9..q10 (n10=8, n01=0)
    ref_acc = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    cand_by_id = {f"q{i}": 1 for i in range(1, 11)}
    cand_acc = [cand_by_id[item_id] for item_id in cand_items]

    pack_sha = "a" * 64
    cand_sum = ScoreSummary(
        task="gsm8k",
        subject_id="cand_arm",
        n=10,
        metrics={"acc_pct": 100.0, "strict_hash_acc_pct": 100.0},
        diagnostics={"trunc_cnt": 0, "loop_cnt": 0, "empty_cnt": 0},
        per_item={"acc": cand_acc, "strict_hash_acc": cand_acc},
        item_ids=cand_items,
        pack_sha256=pack_sha,
    )
    ref_sum = ScoreSummary(
        task="gsm8k",
        subject_id="ref_arm",
        n=10,
        metrics={"acc_pct": 20.0, "strict_hash_acc_pct": 20.0},
        diagnostics={"trunc_cnt": 0, "loop_cnt": 0, "empty_cnt": 0},
        per_item={"acc": ref_acc, "strict_hash_acc": ref_acc},
        item_ids=ref_items,
        pack_sha256=pack_sha,
    )

    cand_path = tmp_path / "cand_score.json"
    ref_path = tmp_path / "ref_score.json"
    out_path = tmp_path / "cmp.json"
    cand_path.write_text(json.dumps(cand_sum.to_dict()), encoding="utf-8")
    ref_path.write_text(json.dumps(ref_sum.to_dict()), encoding="utf-8")

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        rc = cli_main(
            [
                "compare",
                "--candidate",
                str(cand_path),
                "--reference",
                str(ref_path),
                "--resamples",
                "500",
                "--seed",
                "77",
                "--output",
                str(out_path),
                "--json",
            ]
        )
    assert rc == 0
    payload = json.loads(stdout.getvalue())
    assert payload["status"] == "ok"
    assert len(payload["comparisons"]) == 2
    row0 = payload["comparisons"][0]
    assert row0["n10"] == 8 and row0["n01"] == 0
    assert row0["delta_pp"] == pytest.approx(80.0)
    assert row0["mcnemar_p"] == pytest.approx(2.0 / (2**8))
    # Two identical metrics -> Holm-Bonferroni multiplies smallest by 2
    assert row0["holm_p"] == pytest.approx(min(1.0, 2.0 * row0["mcnemar_p"]))
    assert out_path.is_file()

    # Text output smoke check
    txt_out = io.StringIO()
    with redirect_stdout(txt_out):
        assert (
            cli_main(
                [
                    "compare",
                    "--candidate",
                    str(cand_path),
                    "--reference",
                    str(ref_path),
                    "--metrics",
                    "acc",
                ]
            )
            == 0
        )
    assert "holm_p=" in txt_out.getvalue()

    # Mismatched item IDs must fail
    bad_ref = ScoreSummary(
        task="gsm8k",
        subject_id="bad_ref",
        n=10,
        metrics={"acc_pct": 20.0},
        diagnostics={},
        per_item={"acc": ref_acc},
        item_ids=[f"other_{i}" for i in range(10)],
        pack_sha256=pack_sha,
    )
    bad_ref_p = tmp_path / "bad_ref.json"
    bad_ref_p.write_text(json.dumps(bad_ref.to_dict()), encoding="utf-8")
    err = io.StringIO()
    with redirect_stderr(err):
        assert (
            cli_main(["compare", "--candidate", str(cand_path), "--reference", str(bad_ref_p)]) == 1
        )
    assert "exact same item_ids" in err.getvalue()

    # Direct library helper sanity check
    deltas = compare_binary_metrics({"a": [1, 1, 1, 1]}, {"a": [1, 0, 0, 0]}, n_boot=200, seed=1)
    assert len(deltas) == 1 and deltas[0].n10 == 3


def test_stratified_paired_bootstrap_ratio_and_diff_strict_strata() -> None:
    """Stratified c92 and block paired bootstrap never mix strata and handle ratio + diff accurately."""
    import numpy as np

    from erallm_eval.stats import (
        _stratified_chunk_groups,
        stratified_paired_bootstrap_diff,
        stratified_paired_bootstrap_ratio,
    )

    # Mirror Public 530k strata counts (1038 blocks across 8 corpora).
    stratum_sizes = [
        ("wikitext2_test", 580),
        ("flores_en", 55),
        ("flores_zh", 50),
        ("flores_ja", 64),
        ("flores_ko", 68),
        ("flores_es", 72),
        ("flores_fr", 77),
        ("flores_de", 72),
    ]
    strata = np.asarray([name for name, cnt in stratum_sizes for _ in range(cnt)], dtype=object)
    groups = _stratified_chunk_groups(strata, 92)
    assert sum(len(g) for g in groups) == 92
    # Every chunk must contain indices from a single stratum and partition all 1038 blocks cleanly.
    covered: list[int] = []
    for g in groups:
        for ch in g:
            assert len(set(strata[ch].tolist())) == 1
            covered.extend(ch.tolist())
    assert sorted(covered) == list(range(1038))

    # Exact constant ratio (0.95) across strata with different scales -> zero variance CI [0.95, 0.95].
    ref = np.concatenate(
        [np.full(cnt, float(idx + 1) * 0.05) for idx, (_, cnt) in enumerate(stratum_sizes)]
    )
    cand = 0.95 * ref
    pt, lo, hi = stratified_paired_bootstrap_ratio(
        cand, ref, strata, n_chunks=92, n_boot=500, seed=0
    )
    assert pt == pytest.approx(0.95)
    assert lo == pytest.approx(0.95) and hi == pytest.approx(0.95)

    # Exact constant diff (+0.001) across strata -> zero variance CI [+0.001, +0.001].
    d_pt, d_lo, d_hi = stratified_paired_bootstrap_diff(
        ref + 0.001, ref, strata, n_chunks=92, n_boot=500, seed=0
    )
    assert d_pt == pytest.approx(0.001)
    assert d_lo == pytest.approx(0.001) and d_hi == pytest.approx(0.001)

    # Block-level (n_chunks=None) and deterministic seed reproducibility.
    rng = np.random.default_rng(42)
    cand_noisy = ref * rng.uniform(0.92, 0.98, size=ref.size)
    r1 = stratified_paired_bootstrap_ratio(
        cand_noisy, ref, strata, n_chunks=None, n_boot=400, seed=7
    )
    r2 = stratified_paired_bootstrap_ratio(
        cand_noisy, ref, strata, n_chunks=None, n_boot=400, seed=7
    )
    assert r1 == r2
    assert r1[1] < r1[0] < r1[2] < 1.0

    # Fail-closed validation on invalid n_chunks or mismatched strata length.
    with pytest.raises(ValueError, match="number of unique strata"):
        stratified_paired_bootstrap_ratio(cand, ref, strata, n_chunks=4, n_boot=100, seed=0)
    with pytest.raises(ValueError, match="length"):
        stratified_paired_bootstrap_diff(cand, ref, strata[:-1], n_boot=100, seed=0)

    # Skewed strata [97, 1, 1, 1] with n_chunks=4 allocates >=1 chunk per stratum without error.
    skew_strata = np.array(["a"] * 97 + ["b", "c", "d"])
    skew_groups = _stratified_chunk_groups(skew_strata, 4)
    assert [len(g) for g in skew_groups] == [1, 1, 1, 1]
    assert sum(sum(c.size for c in g) for g in skew_groups) == 100

    # Unequal chunk lengths inside strata must NOT introduce stratum-weight drift.
    u_strata = np.array(["a"] * 5 + ["b"] * 4)
    u_ref = np.ones(9, dtype=np.float64)
    u_cand = np.array([1.0] * 5 + [2.0] * 4, dtype=np.float64)
    d_pt_u, d_lo_u, d_hi_u = stratified_paired_bootstrap_diff(
        u_cand, u_ref, u_strata, n_chunks=4, n_boot=500, seed=0
    )
    assert d_pt_u == pytest.approx(4.0 / 9.0)
    assert d_lo_u == pytest.approx(4.0 / 9.0)
    assert d_hi_u == pytest.approx(4.0 / 9.0)
    r_pt_u, r_lo_u, r_hi_u = stratified_paired_bootstrap_ratio(
        u_cand, u_ref, u_strata, n_chunks=4, n_boot=500, seed=0
    )
    assert r_pt_u == pytest.approx(13.0 / 9.0)
    assert r_lo_u == pytest.approx(13.0 / 9.0)
    assert r_hi_u == pytest.approx(13.0 / 9.0)

    # Negative reference mean and negative resampled denominators fail closed for ratio.
    with pytest.raises(ValueError, match="strictly positive"):
        stratified_paired_bootstrap_ratio(
            np.array([1.0, 2.0, 1.0, 2.0]),
            np.array([-1.0, -2.0, -1.0, -2.0]),
            np.array(["a", "a", "b", "b"]),
            n_boot=100,
            seed=0,
        )
    with pytest.raises(ValueError, match="non-positive"):
        stratified_paired_bootstrap_ratio(
            np.array([1.0, 1.0, 1.0, 1.0]),
            np.array([-10.0, 12.0, -10.0, 12.0]),
            np.array(["a", "a", "b", "b"]),
            n_boot=200,
            seed=0,
        )


def test_paired_bootstrap_ratio_validates_inputs_and_denominators() -> None:
    # Empty & non-1D & mismatched lengths
    with pytest.raises(ValueError, match="non-empty 1D"):
        paired_bootstrap_ratio(np.array([], dtype=np.float64), np.array([], dtype=np.float64))
    with pytest.raises(ValueError, match="non-empty 1D"):
        paired_bootstrap_ratio(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="equal shape"):
        paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([1.0]))

    # Non-finite values (NaN / +inf / -inf) in candidate or reference
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            paired_bootstrap_ratio(np.array([1.0, bad_val]), np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="finite"):
            paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([1.0, bad_val]))

    # Booleans and numeric strings rejected (including mixed [True, 2] and ["1", "2"])
    with pytest.raises(ValueError, match="booleans"):
        paired_bootstrap_ratio(np.array([True, False]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="no bools/strings"):
        paired_bootstrap_ratio([True, 2], [1.0, 2.0])
    with pytest.raises(ValueError, match="no bools/strings"):
        paired_bootstrap_ratio(["1", "2"], [1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="numeric dtype"):
        paired_bootstrap_ratio(np.array(["1", "2"]), np.array([1.0, 2.0]))

    # Zero overall reference mean
    with pytest.raises(ValueError, match="non-zero"):
        paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="non-zero"):
        paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([-1.0, 1.0]))

    # Zero resample denominator (e.g., [0.0, 1.0] draws [0.0, 0.0] in bootstrap)
    with pytest.raises(ValueError, match="zero or non-finite reference mean"):
        paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([0.0, 1.0]), n_boot=200, seed=42)

    # Overflowing finite reference values -> non-finite mean
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_ratio(np.array([1.0, 1.0]), np.array([1e308, 1e308]))

    # Invalid seed
    with pytest.raises(ValueError, match="seed"):
        paired_bootstrap_ratio(np.array([1.0, 2.0]), np.array([1.0, 2.0]), seed=True)


@pytest.mark.parametrize("n", [1, 7, 128, 1001])
@pytest.mark.parametrize("n_boot", [1, 31, 32, 33, 100])
def test_batched_resampling_matches_single_draw_bit_for_bit(n: int, n_boot: int) -> None:
    data = np.random.default_rng(n)
    a, b = data.normal(size=n), data.normal(size=n)
    idx = np.random.default_rng(5).integers(0, n, size=(n_boot, n))
    got_a, got_b = stats._resample_means(np.random.default_rng(5), n_boot, a, b)
    assert np.array_equal(got_a, a[idx].mean(axis=1))
    assert np.array_equal(got_b, b[idx].mean(axis=1))
