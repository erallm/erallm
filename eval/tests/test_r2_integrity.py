"""0-GPU integrity regression tests for R2 P0/P1 fixes in `erallm-eval`."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from erallm_eval import (
    RunConfig,
    ScoreSummary,
    compare_binary_metrics,
    extract_mmlu_answer,
    grade_gsm8k,
    grade_mmlu,
    run_benchmark,
    verify_pack,
)
from erallm_eval.cli import main as cli_main
from erallm_eval.schema import (
    RUN_RECORD_SCHEMA_VERSION,
    compute_run_fingerprint,
    infer_pack_task,
    load_json_object,
    load_jsonl,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    raw = content.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_native_record(
    *,
    item_id: str,
    text: str,
    pack_sha256: str,
    model: str = "model-a",
    seed: int = 20261207,
    prompt_mode: str = "ids",
    prompt_tokens: int | None = 3,
    task: str | None = None,
) -> dict[str, Any]:
    fp = compute_run_fingerprint(
        schema_version=RUN_RECORD_SCHEMA_VERSION,
        pack_sha256=pack_sha256,
        model=model,
        server_profile="erallm",
        prompt_mode=prompt_mode,
        max_tokens=128,
        temperature=0.0,
        top_p=1.0,
        seed=seed,
        stop=[],
    )
    rec: dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "id": item_id,
        "text": text,
        "finish_reason": "stop",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 5,
        "max_tokens": 128,
        "wall_s": 0.25,
        "pack_sha256": pack_sha256,
        "prompt_mode": prompt_mode,
        "server_profile": "erallm",
        "model": model,
        "seed": seed,
        "temperature": 0.0,
        "top_p": 1.0,
        "stop": [],
        "run_fingerprint": fp,
    }
    if task is not None:
        rec["task"] = task
    return rec


def test_p01_score_rejects_duplicate_ids_bad_text_extra_ids_and_bad_native_identity(
    tmp_path: Path,
) -> None:
    pack = tmp_path / "gsm.jsonl"
    pack_sha = _write_jsonl(
        pack,
        [
            {"id": "a", "prompt_ids": [1, 2, 3], "rendered": "Q1", "gold": "1"},
            {"id": "b", "prompt_ids": [4, 5, 6], "rendered": "Q2", "gold": "2"},
        ],
    )

    # 1. Duplicate prediction IDs must fail closed (never silent last-write-wins)
    dup_preds = tmp_path / "dup.jsonl"
    _write_jsonl(
        dup_preds,
        [
            {"id": "a", "text": "#### 999"},
            {"id": "a", "text": "#### 1"},
            {"id": "b", "text": "#### 2"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate prediction id"):
        grade_gsm8k(pack, dup_preds)

    # 2. Missing or non-string text must fail closed
    for bad_row in ({"id": "a"}, {"id": "a", "text": None}, {"id": "a", "text": 123}):
        bad_txt = tmp_path / "bad_txt.jsonl"
        _write_jsonl(bad_txt, [bad_row, {"id": "b", "text": "#### 2"}])
        with pytest.raises(ValueError, match="requires string 'text'"):
            grade_gsm8k(pack, bad_txt)

    # 3. Extra prediction IDs not present in pack must fail closed (exact 1:1 ID equality)
    extra_preds = tmp_path / "extra.jsonl"
    _write_jsonl(
        extra_preds,
        [
            {"id": "a", "text": "#### 1"},
            {"id": "b", "text": "#### 2"},
            {"id": "c", "text": "#### 3"},
        ],
    )
    with pytest.raises(ValueError, match="unexpected extra prediction id"):
        grade_gsm8k(pack, extra_preds)

    # 4. Native records with wrong pack_sha256 (synthetic or full) fail closed
    wrong_sha_min = tmp_path / "wrong_sha_min.jsonl"
    _write_jsonl(
        wrong_sha_min,
        [
            {"id": "a", "text": "#### 1", "pack_sha256": "0" * 64},
            {"id": "b", "text": "#### 2", "pack_sha256": "0" * 64},
        ],
    )
    with pytest.raises(ValueError, match="pack_sha256"):
        grade_gsm8k(pack, wrong_sha_min)

    wrong_sha_full = tmp_path / "wrong_sha_full.jsonl"
    _write_jsonl(
        wrong_sha_full,
        [
            _make_native_record(item_id="a", text="#### 1", pack_sha256="f" * 64),
            _make_native_record(item_id="b", text="#### 2", pack_sha256="f" * 64),
        ],
    )
    with pytest.raises(ValueError, match="pack_sha256"):
        grade_gsm8k(pack, wrong_sha_full)

    # 5. Native records with mismatched task fail closed
    wrong_task = tmp_path / "wrong_task.jsonl"
    _write_jsonl(
        wrong_task,
        [
            _make_native_record(item_id="a", text="#### 1", pack_sha256=pack_sha, task="mmlu"),
            _make_native_record(item_id="b", text="#### 2", pack_sha256=pack_sha, task="mmlu"),
        ],
    )
    with pytest.raises(ValueError, match="prediction task"):
        grade_gsm8k(pack, wrong_task)

    # 6. Mixed native run_fingerprints fail closed
    mixed_runs = tmp_path / "mixed_runs.jsonl"
    _write_jsonl(
        mixed_runs,
        [
            _make_native_record(item_id="a", text="#### 1", pack_sha256=pack_sha, model="m1"),
            _make_native_record(item_id="b", text="#### 2", pack_sha256=pack_sha, model="m2"),
        ],
    )
    with pytest.raises(ValueError, match="inconsistent run_fingerprint"):
        grade_gsm8k(pack, mixed_runs)

    # 7. Mixing native and plain records fails closed
    mixed_kinds = tmp_path / "mixed_kinds.jsonl"
    _write_jsonl(
        mixed_kinds,
        [
            _make_native_record(item_id="a", text="#### 1", pack_sha256=pack_sha),
            {"id": "b", "text": "#### 2"},
        ],
    )
    with pytest.raises(ValueError, match="cannot mix native runner records and plain predictions"):
        grade_gsm8k(pack, mixed_kinds)

    # 8. Valid reordered plain predictions and reordered native predictions both succeed
    plain_rev = tmp_path / "plain_rev.jsonl"
    _write_jsonl(plain_rev, [{"id": "b", "text": "#### 2"}, {"id": "a", "text": "#### 1"}])
    s_plain = grade_gsm8k(pack, plain_rev, subject_id="plain")
    assert s_plain.metrics["acc_pct"] == pytest.approx(100.0)
    assert s_plain.pack_sha256 == pack_sha
    assert s_plain.pack_name == "gsm.jsonl"
    assert s_plain.run_fingerprint is None

    native_rev = tmp_path / "native_rev.jsonl"
    rec_b = _make_native_record(item_id="b", text="#### 2", pack_sha256=pack_sha, task="gsm8k")
    rec_a = _make_native_record(item_id="a", text="#### 1", pack_sha256=pack_sha, task="gsm8k")
    _write_jsonl(native_rev, [rec_b, rec_a])
    s_native = grade_gsm8k(pack, native_rev, subject_id="native")
    assert s_native.metrics["acc_pct"] == pytest.approx(100.0)
    assert s_native.pack_sha256 == pack_sha
    assert s_native.run_fingerprint == rec_a["run_fingerprint"]


def test_p01_compare_enforces_pack_sha256_rejects_legacy_and_allows_distinct_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact audit repro: two different packs sharing item ID "a" (gold 1 vs gold 2)
    pack_1 = tmp_path / "pack_1.jsonl"
    pack_2 = tmp_path / "pack_2.jsonl"
    sha_1 = _write_jsonl(
        pack_1, [{"id": "a", "prompt_ids": [1, 2, 3], "rendered": "Q1", "gold": "1"}]
    )
    sha_2 = _write_jsonl(
        pack_2, [{"id": "a", "prompt_ids": [1, 2, 3], "rendered": "Q2", "gold": "2"}]
    )
    assert sha_1 != sha_2

    preds = tmp_path / "preds.jsonl"
    _write_jsonl(preds, [{"id": "a", "text": "#### 1"}])

    sum_1_path = tmp_path / "sum1.json"
    sum_2_path = tmp_path / "sum2.json"
    out_s1 = io.StringIO()
    with redirect_stdout(out_s1):
        assert (
            cli_main(
                ["score", "--pack", str(pack_1), "--preds", str(preds), "--output", str(sum_1_path)]
            )
            == 0
        )
    out_s2 = io.StringIO()
    with redirect_stdout(out_s2):
        assert (
            cli_main(
                ["score", "--pack", str(pack_2), "--preds", str(preds), "--output", str(sum_2_path)]
            )
            == 0
        )

    # Comparing different packs with same item ID must fail closed
    err_mm = io.StringIO()
    with redirect_stderr(err_mm):
        rc_mm = cli_main(
            ["compare", "--candidate", str(sum_1_path), "--reference", str(sum_2_path)]
        )
    assert rc_mm == 1
    assert "pack_sha256 mismatch" in err_mm.getvalue()

    # Legacy summaries lacking pack_sha256 must fail closed by default
    legacy_obj = json.loads(sum_1_path.read_text(encoding="utf-8"))
    legacy_obj.pop("pack_sha256", None)
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy_obj), encoding="utf-8")
    err_leg = io.StringIO()
    with redirect_stderr(err_leg):
        rc_leg = cli_main(
            ["compare", "--candidate", str(legacy_path), "--reference", str(sum_1_path)]
        )
    assert rc_leg == 1
    assert "legacy ScoreSummary without verified pack_sha256" in err_leg.getvalue()

    # Same pack with distinct native run_fingerprints must compare cleanly
    preds_m1 = tmp_path / "preds_m1.jsonl"
    preds_m2 = tmp_path / "preds_m2.jsonl"
    _write_jsonl(
        preds_m1, [_make_native_record(item_id="a", text="#### 1", pack_sha256=sha_1, model="m1")]
    )
    _write_jsonl(
        preds_m2, [_make_native_record(item_id="a", text="#### 9", pack_sha256=sha_1, model="m2")]
    )
    sum_m1 = tmp_path / "sum_m1.json"
    sum_m2 = tmp_path / "sum_m2.json"
    with redirect_stdout(io.StringIO()):
        assert (
            cli_main(
                ["score", "--pack", str(pack_1), "--preds", str(preds_m1), "--output", str(sum_m1)]
            )
            == 0
        )
        assert (
            cli_main(
                ["score", "--pack", str(pack_1), "--preds", str(preds_m2), "--output", str(sum_m2)]
            )
            == 0
        )
    d1 = json.loads(sum_m1.read_text(encoding="utf-8"))
    d2 = json.loads(sum_m2.read_text(encoding="utf-8"))
    assert d1["pack_sha256"] == d2["pack_sha256"] == sha_1
    assert d1["run_fingerprint"] != d2["run_fingerprint"]

    cmp_out = io.StringIO()
    with redirect_stdout(cmp_out):
        rc_ok = cli_main(
            ["compare", "--candidate", str(sum_m1), "--reference", str(sum_m2), "--json"]
        )
    assert rc_ok == 0
    cmp_payload = json.loads(cmp_out.getvalue())
    assert cmp_payload["status"] == "ok"
    assert cmp_payload["pack_sha256"] == sha_1

    # Also verify CLI `score` verifies/loads the pack exactly once (no double reload)
    import erallm_eval.cli as cli_mod
    import erallm_eval.graders as graders_mod

    calls = 0
    real_load = cli_mod.load_verified_pack

    def _counting_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "load_verified_pack", _counting_load)
    monkeypatch.setattr(graders_mod, "load_verified_pack", _counting_load)
    with redirect_stdout(io.StringIO()):
        assert cli_main(["score", "--pack", str(pack_1), "--preds", str(preds_m1)]) == 0
    assert calls == 1


def test_p02_mmlu_gold_independence_and_last_textual_cue_precedence(tmp_path: Path) -> None:
    # Mixed explicit cue precedence: last textual match wins regardless of pattern list order
    assert extract_mmlu_answer("#### A\nFinal answer: B.") == ("B", "explicit")
    assert extract_mmlu_answer("Answer: A.\n**#### B**") == ("B", "explicit")
    assert extract_mmlu_answer("Final answer: B.\n#### A") == ("A", "explicit")
    assert extract_mmlu_answer(r"The answer is C.\nTherefore \boxed{D}.") == ("D", "explicit")
    assert extract_mmlu_answer(r"\boxed{A}\nBest option: D.") == ("D", "explicit")

    # Identical response invariance under gold change:
    resp = "Answer: A.\nFinal answer: J."
    preds = {"m1": {"id": "m1", "text": resp}}

    # 1. Explicit 10 choices: extracts "J" regardless of whether gold is "A" or "J"
    ten_choices = [f"choice {i}" for i in range(10)]
    p10_a = tmp_path / "mmlu10_a.jsonl"
    p10_j = tmp_path / "mmlu10_j.jsonl"
    _write_jsonl(p10_a, [{"id": "m1", "rendered": "Q", "choices": ten_choices, "gold": "A"}])
    _write_jsonl(p10_j, [{"id": "m1", "rendered": "Q", "choices": ten_choices, "gold": "J"}])
    s10_a = grade_mmlu(p10_a, preds)
    s10_j = grade_mmlu(p10_j, preds)
    assert s10_a.metrics["acc_pct"] == pytest.approx(0.0)
    assert s10_j.metrics["acc_pct"] == pytest.approx(100.0)
    assert s10_j.metrics["explicit_acc_pct"] == pytest.approx(100.0)

    # 1b. Explicit num_choices=10 without choices list: identical gold-independent behavior
    pn10_a = tmp_path / "mmlun10_a.jsonl"
    pn10_j = tmp_path / "mmlun10_j.jsonl"
    _write_jsonl(pn10_a, [{"id": "m1", "rendered": "Q", "num_choices": 10, "gold": "A"}])
    _write_jsonl(pn10_j, [{"id": "m1", "rendered": "Q", "num_choices": 10, "gold": "J"}])
    assert grade_mmlu(pn10_a, preds).metrics["acc_pct"] == pytest.approx(0.0)
    assert grade_mmlu(pn10_j, preds).metrics["acc_pct"] == pytest.approx(100.0)

    # 2. 4-choice default (no choices, no num_choices): extracts "A" regardless of gold,
    #    and rejects out-of-alphabet gold "J" at pack validation time!
    p4_a = tmp_path / "mmlu4_a.jsonl"
    p4_b = tmp_path / "mmlu4_b.jsonl"
    p4_j = tmp_path / "mmlu4_j.jsonl"
    _write_jsonl(p4_a, [{"id": "m1", "rendered": "Q", "gold": "A"}])
    _write_jsonl(p4_b, [{"id": "m1", "rendered": "Q", "gold": "B"}])
    _write_jsonl(p4_j, [{"id": "m1", "rendered": "Q", "gold": "J"}])
    assert grade_mmlu(p4_a, preds).metrics["acc_pct"] == pytest.approx(100.0)
    assert grade_mmlu(p4_b, preds).metrics["acc_pct"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="invalid mmlu answer 'J'"):
        verify_pack(p4_j, task="mmlu")

    # Conflicting or invalid num_choices fails closed
    p_conflict = tmp_path / "mmlu_conflict.jsonl"
    _write_jsonl(
        p_conflict,
        [
            {
                "id": "m1",
                "rendered": "Q",
                "choices": ["a", "b", "c", "d"],
                "num_choices": 10,
                "gold": "A",
            }
        ],
    )
    with pytest.raises(ValueError, match="conflicts with len\\(choices\\)"):
        verify_pack(p_conflict, task="mmlu")


def test_p11_strict_manifest_validation_across_all_three_shapes(tmp_path: Path) -> None:
    pack = tmp_path / "p.jsonl"
    sha = _write_jsonl(pack, [{"id": "g1", "rendered": "Q1", "gold": "1"}])
    manifest = tmp_path / "manifest.json"

    # Valid digest-only manifests across all 3 shapes
    for shape in (
        {"files": {"p.jsonl": sha}},
        {"files": {"p.jsonl": {"sha256": sha}}},
        {"packs": [{"file": "p.jsonl", "sha256": sha}]},
        {"sha256": sha},
    ):
        manifest.write_text(json.dumps(shape), encoding="utf-8")
        info = verify_pack(pack, manifest_path=manifest)
        assert info.manifest_verified is True

    # Mistyped count or task must fail closed across all 3 shapes (never coerced to None)
    bad_entries: list[dict[str, Any]] = [
        {"sha256": sha, "count": "99"},
        {"sha256": sha, "count": True},
        {"sha256": sha, "count": 1.5},
        {"sha256": sha, "count": 0},
        {"sha256": sha, "count": -1},
        {"sha256": sha, "count": None},
        {"sha256": sha, "task": 123},
        {"sha256": sha, "task": "unknown"},
        {"sha256": sha, "count": 1, "n_items": 2},
        {"sha256": sha, "count": 1, "item_count": 2},
        {"sha256": sha, "pack_sha256": "0" * 64},
    ]
    for bad in bad_entries:
        for wrapped in (
            {"files": {"p.jsonl": bad}},
            {"packs": [{"file": "p.jsonl", **bad}]},
            bad,
        ):
            manifest.write_text(json.dumps(wrapped), encoding="utf-8")
            with pytest.raises(ValueError):
                verify_pack(pack, manifest_path=manifest)

    # Duplicate matching pack entries fail closed (within packs and across sections)
    for dup_manifest in (
        {
            "packs": [
                {"file": "p.jsonl", "sha256": sha},
                {"file": "p.jsonl", "sha256": sha},
            ]
        },
        {
            "files": {"p.jsonl": sha},
            "packs": [{"file": "p.jsonl", "sha256": sha}],
        },
    ):
        manifest.write_text(json.dumps(dup_manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate manifest entries"):
            verify_pack(pack, manifest_path=manifest)


def test_p12_lf_jsonl_strict_json_and_shared_nonblank_prompt_selection(tmp_path: Path) -> None:
    # 1. Literal U+2028 / U+2029 inside JSONL strings round-trips cleanly
    sep_pack = tmp_path / "sep.jsonl"
    sep_text = "Line 1\u2028Line 2\u2029End"
    _write_jsonl(sep_pack, [{"id": "s1", "rendered": sep_text, "gold": "7"}])
    loaded = load_jsonl(sep_pack)
    assert loaded[0]["rendered"] == sep_text
    assert verify_pack(sep_pack, task="gsm8k").item_count == 1

    sep_preds = tmp_path / "sep_preds.jsonl"
    _write_jsonl(sep_preds, [{"id": "s1", "text": "Thought\u2028more\u2029\n#### 7"}])
    assert grade_gsm8k(sep_pack, sep_preds).metrics["acc_pct"] == pytest.approx(100.0)

    # CRLF framing also loads cleanly
    crlf_path = tmp_path / "crlf.jsonl"
    crlf_path.write_bytes(b'{"id": "c1", "rendered": "Q", "gold": "5"}\r\n')
    assert load_jsonl(crlf_path)[0]["id"] == "c1"

    # 2. Strict JSON decoding rejects duplicate object keys and overflowing floats
    dup_key_json = tmp_path / "dup_key.json"
    dup_key_json.write_text('{"id": "a", "id": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        load_json_object(dup_key_json)

    overflow_jsonl = tmp_path / "overflow.jsonl"
    overflow_jsonl.write_text('{"id": "a", "x": 1e999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON float"):
        load_jsonl(overflow_jsonl)

    neg_overflow = tmp_path / "neg_overflow.json"
    neg_overflow.write_text('{"x": -1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON float"):
        load_json_object(neg_overflow)

    # 3. Unified nonblank prompt selection between schema.py and runner.py
    from erallm_eval.runner import _extract_prompt

    prompt_pack = tmp_path / "ws_prompt.jsonl"
    _write_jsonl(
        prompt_pack,
        [
            {"id": "w1", "rendered": "   ", "prompt": "  real prompt  ", "gold": "1"},
            {"id": "w2", "rendered": "  real rendered  ", "prompt": "fallback", "gold": "2"},
        ],
    )
    info = verify_pack(prompt_pack, task="gsm8k")
    assert info.has_rendered is False
    rows = load_jsonl(prompt_pack)
    assert _extract_prompt(rows[0], "rendered", "w1") == "  real prompt  "
    assert _extract_prompt(rows[1], "rendered", "w2") == "  real rendered  "

    # Also verify end-to-end with mock server via run_benchmark using runner's own prompt path
    from test_runner import _mock_completions_server, _MockServerState

    state = _MockServerState()
    with _mock_completions_server(state) as base_url:
        run_benchmark(
            prompt_pack,
            tmp_path / "ws_out.jsonl",
            RunConfig(base_url=base_url, prompt_mode="rendered", max_tokens=64),
        )
    assert [req["prompt"] for req in state.requests] == ["  real prompt  ", "  real rendered  "]


def test_p13_duplicate_metric_names_rejected_in_api_and_cli(tmp_path: Path) -> None:
    # Exact 6-discordance example from audit: 6 candidate wins vs 6 reference losses
    cand = [1, 1, 1, 1, 1, 1]
    ref = [0, 0, 0, 0, 0, 0]

    single = compare_binary_metrics({"acc": cand}, {"acc": ref}, metric_names=["acc"], n_boot=200)
    assert len(single) == 1
    assert single[0].mcnemar_p == pytest.approx(0.03125)
    assert single[0].holm_p == pytest.approx(0.03125)

    with pytest.raises(ValueError, match="duplicate metric name"):
        compare_binary_metrics({"acc": cand}, {"acc": ref}, metric_names=["acc", "acc"], n_boot=200)

    # CLI compare rejects --metrics acc,acc
    pack_sha = "b" * 64
    item_ids = [f"q{i}" for i in range(6)]
    cand_sum = ScoreSummary(
        task="gsm8k",
        subject_id="c",
        n=6,
        metrics={"acc_pct": 100.0},
        diagnostics={},
        per_item={"acc": cand},
        item_ids=item_ids,
        pack_sha256=pack_sha,
    )
    ref_sum = ScoreSummary(
        task="gsm8k",
        subject_id="r",
        n=6,
        metrics={"acc_pct": 0.0},
        diagnostics={},
        per_item={"acc": ref},
        item_ids=item_ids,
        pack_sha256=pack_sha,
    )
    cand_p = tmp_path / "c.json"
    ref_p = tmp_path / "r.json"
    cand_p.write_text(json.dumps(cand_sum.to_dict()), encoding="utf-8")
    ref_p.write_text(json.dumps(ref_sum.to_dict()), encoding="utf-8")

    err = io.StringIO()
    with redirect_stderr(err):
        rc = cli_main(
            [
                "compare",
                "--candidate",
                str(cand_p),
                "--reference",
                str(ref_p),
                "--metrics",
                "acc,acc",
            ]
        )
    assert rc == 1
    assert "duplicate metric name" in err.getvalue()


def test_r2_native_prompt_mode_requires_pack_inputs_and_digest_rejects_trailing_lf(
    tmp_path: Path,
) -> None:
    import hashlib

    from erallm_eval._io import parse_hex_digest
    from erallm_eval.graders import grade_gsm8k
    from erallm_eval.schema import compute_run_fingerprint

    with pytest.raises(ValueError, match="64 hex chars"):
        parse_hex_digest(("a" * 64) + "\n", field_name="pack_sha256", context="test")

    # Pack with prompt text only (no prompt_ids) must reject native prompt_mode='ids'
    p_text = tmp_path / "gsm8k_text_only.jsonl"
    _write_jsonl(p_text, [{"id": "q1", "prompt": "1+1?", "gold": "2"}])
    sha_text = hashlib.sha256(p_text.read_bytes()).hexdigest()
    fp_ids = compute_run_fingerprint(
        schema_version=1,
        pack_sha256=sha_text,
        server_profile="erallm",
        prompt_mode="ids",
        model="m",
        seed=0,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        stop=[],
    )
    preds_ids = tmp_path / "preds_ids.jsonl"
    _write_jsonl(
        preds_ids,
        [
            {
                "schema_version": 1,
                "id": "q1",
                "task": "gsm8k",
                "pack_sha256": sha_text,
                "run_fingerprint": fp_ids,
                "prompt_mode": "ids",
                "server_profile": "erallm",
                "model": "m",
                "seed": 0,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 16,
                "stop": [],
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "wall_s": 0.1,
                "text": "#### 2",
            }
        ],
    )
    with pytest.raises(ValueError, match="has no prompt_ids"):
        grade_gsm8k(p_text, preds_ids)

    # Pack with prompt_ids only (no prompt/rendered text) must reject native prompt_mode='rendered'
    p_ids = tmp_path / "gsm8k_ids_only.jsonl"
    _write_jsonl(p_ids, [{"id": "q1", "prompt_ids": [1, 2, 3], "gold": "2"}])
    sha_ids = hashlib.sha256(p_ids.read_bytes()).hexdigest()
    fp_rend = compute_run_fingerprint(
        schema_version=1,
        pack_sha256=sha_ids,
        server_profile="erallm",
        prompt_mode="rendered",
        model="m",
        seed=0,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        stop=[],
    )
    preds_rend = tmp_path / "preds_rend.jsonl"
    _write_jsonl(
        preds_rend,
        [
            {
                "schema_version": 1,
                "id": "q1",
                "task": "gsm8k",
                "pack_sha256": sha_ids,
                "run_fingerprint": fp_rend,
                "prompt_mode": "rendered",
                "server_profile": "erallm",
                "model": "m",
                "seed": 0,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 16,
                "stop": [],
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "wall_s": 0.1,
                "text": "#### 2",
            }
        ],
    )
    with pytest.raises(ValueError, match="has no nonblank prompt text"):
        grade_gsm8k(p_ids, preds_rend)


def test_r3_null_optional_fields_do_not_switch_task_inference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Null num_choices/choices/answer/ifeval fields must not switch numeric packs to MMLU."""
    pack = tmp_path / "pack.jsonl"
    preds = tmp_path / "preds.jsonl"
    _write_jsonl(
        pack,
        [
            {
                "id": "a",
                "prompt": "What is 1 + 1? Give the number.",
                "gold": 2,
                "num_choices": None,
            }
        ],
    )
    _write_jsonl(preds, [{"id": "a", "text": "Final answer: C."}])

    assert infer_pack_task([{"id": "a", "prompt": "Q", "gold": 2, "num_choices": None}]) == "gsm8k"
    assert infer_pack_task([{"id": "a", "prompt": "Q", "gold": 2, "choices": None}]) == "gsm8k"
    assert infer_pack_task([{"id": "a", "prompt": "Q", "gold": 2, "answer": None}]) == "gsm8k"
    assert (
        infer_pack_task(
            [{"id": "a", "prompt": "Q", "gold": 2, "instruction_id_list": None, "kwargs": None}]
        )
        == "gsm8k"
    )
    assert infer_pack_task([{"id": "a", "prompt": "Q", "gold": "A", "num_choices": None}]) == "mmlu"
    assert infer_pack_task([{"id": "a", "prompt": "Q", "gold": 2, "num_choices": 4}]) == "mmlu"

    rc = cli_main(["score", "--pack", str(pack), "--preds", str(preds), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["task"] == "gsm8k"
    assert out["metrics"]["acc_pct"] == 0.0
    assert out["metrics"]["strict_hash_acc_pct"] == 0.0

    # Order-independent ambiguity rejection: mixing numeric-gold rows with `num_choices`
    # `[None, 10]` vs `[10, None]` must fail closed in both permutations until `--task` is given.
    row_null = {"id": "a", "prompt": "Q1", "gold": 2, "num_choices": None}
    row_ten = {"id": "b", "prompt": "Q2", "gold": 2, "num_choices": 10}
    for perm in ([row_null, row_ten], [row_ten, row_null]):
        with pytest.raises(ValueError, match="ambiguous pack task across rows"):
            infer_pack_task(perm)
    # Explicit `--task mmlu` still scores both permutations deterministically.
    p_mix = tmp_path / "mix_pack.jsonl"
    pr_mix = tmp_path / "mix_preds.jsonl"
    _write_jsonl(p_mix, [row_null, row_ten])
    _write_jsonl(
        pr_mix, [{"id": "a", "text": "Final answer: C."}, {"id": "b", "text": "Final answer: C."}]
    )
    assert (
        cli_main(
            ["score", "--task", "mmlu", "--pack", str(p_mix), "--preds", str(pr_mix), "--json"]
        )
        == 0
    )
    out_mix = json.loads(capsys.readouterr().out)
    assert out_mix["task"] == "mmlu"
    assert out_mix["metrics"]["acc_pct"] == 100.0
