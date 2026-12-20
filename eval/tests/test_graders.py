"""0-GPU tests for pack verification, GSM8K/MMLU/IFEval graders, loops, and truncation."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import types
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from erallm_eval import (
    ScoreSummary,
    classify_truncation,
    detect_repetition_loop,
    extract_gsm8k_answer,
    extract_mmlu_answer,
    grade_gsm8k,
    grade_ifeval,
    grade_mmlu,
    inspect_checkpoint_manifest,
    verify_pack,
)
from erallm_eval.cli import main as cli_main


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_verify_pack_schema_ids_and_sha256_manifest(tmp_path: Path) -> None:
    pack = tmp_path / "gsm8k.jsonl"
    sha = _write_jsonl(
        pack,
        [
            {"id": "g1", "prompt_ids": [1, 2, 3], "rendered": "Q1", "gold": "42"},
            {"id": "g2", "prompt_ids": [4, 5, 6, 7], "rendered": "Q2", "gold": "1,234.5"},
        ],
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"files": {"gsm8k.jsonl": {"sha256": sha, "count": 2, "task": "gsm8k"}}}),
        encoding="utf-8",
    )

    info = verify_pack(pack, manifest_path=manifest, require_prompt_ids=True)
    assert info.task == "gsm8k"
    assert info.item_count == 2
    assert info.sha256 == sha
    assert info.has_prompt_ids is True
    assert info.min_prompt_tokens == 3
    assert info.max_prompt_tokens == 4
    assert info.manifest_verified is True

    # CLI verify-pack JSON
    out = io.StringIO()
    with redirect_stdout(out):
        rc = cli_main(
            [
                "verify-pack",
                "--pack",
                str(pack),
                "--manifest",
                str(manifest),
                "--require-prompt-ids",
                "--json",
            ]
        )
    assert rc == 0
    assert json.loads(out.getvalue())["status"] == "ok"

    # Duplicate ID rejected
    dup_pack = tmp_path / "dup.jsonl"
    _write_jsonl(
        dup_pack,
        [
            {"id": "same", "prompt_ids": [1, 2], "gold": "1"},
            {"id": "same", "prompt_ids": [3, 4], "gold": "2"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate item id"):
        verify_pack(dup_pack, task="gsm8k")

    # Bad prompt_ids (bool / negative) rejected
    bad_ids = tmp_path / "bad_ids.jsonl"
    _write_jsonl(bad_ids, [{"id": "x1", "prompt_ids": [1, True], "gold": "1"}])
    with pytest.raises(ValueError, match="prompt_ids\\[1\\] must be an integer"):
        verify_pack(bad_ids, task="gsm8k")

    # SHA-256 mismatch rejected
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_pack(pack, expected_sha256="0" * 64)


def test_inspect_checkpoint_manifest_via_erallm_format(tmp_path: Path) -> None:
    import shutil

    repo_root = Path(__file__).resolve().parents[2]
    minimal_manifest = repo_root / "format/vectors/minimal_checkpoint/manifest.json"
    info = inspect_checkpoint_manifest(minimal_manifest)
    assert info["format"] == "erallm-checkpoint"
    assert info["tensor_count"] == 1
    assert len(info["manifest_sha256"]) == 64

    # F01: passing a non-manifest.json file inside a valid checkpoint dir must fail closed.
    cp = shutil.copytree(repo_root / "format/vectors/minimal_checkpoint", tmp_path / "cp")
    other = cp / "other.json"
    other.write_text('{"format":"legacy","format_version":999}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"manifest\.json"):
        inspect_checkpoint_manifest(other)

    # Optional shard digest inspection distinguishes payload edits with identical manifests.
    d1 = inspect_checkpoint_manifest(cp, include_shard_digests=True)
    assert "shard_digests" in d1 and len(d1["payload_sha256"]) == 64
    raw_shard = bytearray((cp / "weights_00001.bin").read_bytes())
    raw_shard[-1] ^= 0x01
    (cp / "weights_00001.bin").write_bytes(bytes(raw_shard))
    d2 = inspect_checkpoint_manifest(cp, include_shard_digests=True)
    assert d1["manifest_sha256"] == d2["manifest_sha256"]
    assert d1["payload_sha256"] != d2["payload_sha256"]


def test_gsm8k_extractor_and_grader(tmp_path: Path) -> None:
    assert extract_gsm8k_answer("Step 1... #### 1,234.50.") == (pytest.approx(1234.5), "hash")
    assert extract_gsm8k_answer("#### -1,234.50") == (pytest.approx(-1234.5), "hash")
    assert extract_gsm8k_answer("#### -.5") == (pytest.approx(-0.5), "hash")
    assert extract_gsm8k_answer("#### .5") == (pytest.approx(0.5), "hash")
    assert extract_gsm8k_answer("#### $42") == (pytest.approx(42.0), "hash")
    assert extract_gsm8k_answer("Debt: #### -$42.00") == (pytest.approx(-42.0), "hash")
    assert extract_gsm8k_answer("Debt: #### $-15") == (pytest.approx(-15.0), "hash")
    assert extract_gsm8k_answer(r"So we get \boxed{\text{$104}}") == (pytest.approx(104.0), "boxed")
    assert extract_gsm8k_answer(r"So we get \boxed{-.5}") == (pytest.approx(-0.5), "boxed")
    assert extract_gsm8k_answer("Therefore the answer is 99.") == (
        pytest.approx(99.0),
        "fallback_last_num",
    )
    assert extract_gsm8k_answer("Therefore the answer is -.5.") == (
        pytest.approx(-0.5),
        "fallback_last_num",
    )
    assert extract_gsm8k_answer("Therefore the answer is .5.") == (
        pytest.approx(0.5),
        "fallback_last_num",
    )
    # Unsupported/malformed trailing expressions & fractions must fail closed (never partial-match)
    for bad_gsm in (
        "#### 1/2",
        "#### 3 1/2",
        "#### 1 + 2",
        "#### 5x",
        "#### +-5",
        r"\boxed{1/2}",
        "The ratio is 1/2.",
        "Mixed number 3 1/2.",
        "Expression 5x.",
        "1 + 2",
        "1+2",
        "1 + (2)",
        "(1) + 2",
        "1 + -2",
        "1 + -(2)",
        "We compute 1 + 2",
        "We compute 1-2",
        "No numbers here at all.",
    ):
        assert extract_gsm8k_answer(bad_gsm) == (None, "parse_fail"), bad_gsm
    assert extract_gsm8k_answer("So 1 + 2 = 3.") == (3.0, "fallback_last_num")
    assert extract_gsm8k_answer("So the result is -5.") == (-5.0, "fallback_last_num")

    pack = tmp_path / "gsm.jsonl"
    _write_jsonl(
        pack,
        [
            {"id": "g1", "rendered": "Q1", "gold": "42"},
            {"id": "g2", "rendered": "Q2", "gold": "104"},
            {"id": "g3", "rendered": "Q3", "gold": "7"},
            {"id": "g4", "rendered": "Q4", "gold": "5"},
        ],
    )
    preds = tmp_path / "preds.jsonl"
    _write_jsonl(
        preds,
        [
            {
                "id": "g1",
                "text": "Work...\n#### 42",
                "completion_tokens": 50,
                "max_tokens": 256,
                "finish_reason": "stop",
                "wall_s": 0.5,
            },
            {
                "id": "g2",
                "text": r"Answer is \boxed{104}",
                "completion_tokens": 256,
                "max_tokens": 256,
                "finish_reason": "length",
                "wall_s": 2.0,
            },
            {
                "id": "g3",
                "text": "No digits",
                "completion_tokens": 10,
                "max_tokens": 256,
                "finish_reason": "stop",
                "wall_s": 0.2,
            },
            {
                "id": "g4",
                "text": "   ",
                "completion_tokens": 0,
                "max_tokens": 256,
                "finish_reason": "stop",
                "wall_s": 0.1,
            },
        ],
    )
    summary = grade_gsm8k(pack, preds, subject_id="demo_gsm")
    assert summary.metrics["acc_pct"] == pytest.approx(50.0)
    assert summary.metrics["strict_hash_acc_pct"] == pytest.approx(25.0)
    assert summary.diagnostics["parse_fail"] == 2
    assert summary.diagnostics["fallback_parse"] == 1
    assert summary.diagnostics["trunc_cnt"] == 1
    assert summary.diagnostics["empty_cnt"] == 1
    assert summary.diagnostics["loop_cnt"] == 0


def test_mmlu_generative_extractor_and_grader(tmp_path: Path) -> None:
    assert extract_mmlu_answer("Reasoning... #### C") == ("C", "explicit")
    assert extract_mmlu_answer(r"Therefore \boxed{D}.") == ("D", "explicit")
    assert extract_mmlu_answer("The answer is (B).") == ("B", "explicit")
    assert extract_mmlu_answer("The answer is B because the other choices are incorrect.") == (
        "B",
        "explicit",
    )
    assert extract_mmlu_answer("The answer is A because the other choices are incorrect.") == (
        "A",
        "explicit",
    )
    assert extract_mmlu_answer("**Final answer: B**") == ("B", "explicit")
    assert extract_mmlu_answer("**Final answer: A**") == ("A", "explicit")
    assert extract_mmlu_answer("*Final answer: B*") == ("B", "explicit")
    assert extract_mmlu_answer("*Final answer: A*") == ("A", "explicit")
    assert extract_mmlu_answer("*The answer is B*") == ("B", "explicit")
    assert extract_mmlu_answer("**#### B**") == ("B", "explicit")
    assert extract_mmlu_answer("*#### A*") == ("A", "explicit")
    assert extract_mmlu_answer("Answer: A.\n**#### B**") == ("B", "explicit")
    assert extract_mmlu_answer("The answer is B—because it fits.") == ("B", "explicit")
    assert extract_mmlu_answer("Answer: C") == ("C", "explicit")
    assert extract_mmlu_answer("Final answer: E.", valid_choices=tuple("ABCDEFGHIJ")) == (
        "E",
        "explicit",
    )
    assert extract_mmlu_answer("The final answer is **D**.") == ("D", "explicit")
    assert extract_mmlu_answer("A") == ("A", "standalone")
    assert extract_mmlu_answer("B) Mitosis is the process.") == ("B", "standalone")
    assert extract_mmlu_answer("Eliminating others leaves (D) as correct.") == (
        "D",
        "fallback_letter",
    )
    assert extract_mmlu_answer("Therefore, D.") == ("D", "fallback_letter")

    # False-positive regressions: indefinite article "a", sentence-initial "A <word>", prose letters
    for bad_mmlu in (
        "The answer is a type of animal.",
        "The answer is A type of animal.",
        "A reasonable explanation exists.",
        "First note. A reasonable explanation exists.",
        "Answer: a dog",
        "The answer is B-cell lymphoma.",
        "The answer is C++.",
        "The answer is C#.",
        "The answer is A* search.",
        "The answer is A*B.",
        "The answer is B*C.",
        "The answer is B**2.",
        "**The answer is A* search.**",
        "Vitamin B is essential for metabolism.",
        "cannot decide",
    ):
        assert extract_mmlu_answer(bad_mmlu) == (None, "parse_fail"), bad_mmlu
    assert extract_mmlu_answer(
        "I think this cannot be determined.", valid_choices=tuple("ABCDEFGHIJ")
    ) == (None, "parse_fail")

    # 10-choice MMLU-Pro support
    assert extract_mmlu_answer("The answer is (I).", valid_choices=tuple("ABCDEFGHIJ")) == (
        "I",
        "explicit",
    )

    pack = tmp_path / "mmlu.jsonl"
    _write_jsonl(
        pack,
        [
            {"id": "m1", "rendered": "Q1", "choices": ["a", "b", "c", "d"], "answer": 2},
            {"id": "m2", "rendered": "Q2", "choices": ["a", "b", "c", "d"], "gold": "A"},
            {"id": "m3", "rendered": "Q3", "choices": [str(i) for i in range(10)], "gold": "H"},
        ],
    )
    preds = tmp_path / "mmlu_preds.jsonl"
    _write_jsonl(
        preds,
        [
            {
                "id": "m1",
                "text": "The answer is C.",
                "finish_reason": "stop",
                "completion_tokens": 12,
                "max_tokens": 128,
            },
            {
                "id": "m2",
                "text": "Clearly option A matches.",
                "finish_reason": "stop",
                "completion_tokens": 10,
                "max_tokens": 128,
            },
            {
                "id": "m3",
                "text": "#### H",
                "finish_reason": "stop",
                "completion_tokens": 5,
                "max_tokens": 128,
            },
        ],
    )
    summary = grade_mmlu(pack, preds, subject_id="demo_mmlu")
    assert summary.metrics["acc_pct"] == pytest.approx(100.0)
    assert summary.metrics["explicit_acc_pct"] == pytest.approx(66.67)
    assert summary.diagnostics["fallback_parse"] == 1
    assert summary.diagnostics["parse_fail"] == 0


def test_detect_repetition_loop_general_multi_span() -> None:
    # Arbitrary periods beyond fixed (20, 32, 48), including partial trailing cycle
    phrase_73 = "This step repeats endlessly without making any further progress toward 42. "
    assert len(phrase_73) > 50
    loop_73 = "Initial reasoning.\n" + phrase_73 * 4 + phrase_73[:31]
    assert detect_repetition_loop(loop_73) is True

    # Short token loop (period 11)
    assert detect_repetition_loop("repeat_tok " * 12) is True

    # Normal text, short non-loop, pure whitespace, and markdown table borders must not trigger
    assert detect_repetition_loop("The quick brown fox jumps over the lazy dog. " * 2) is False
    assert detect_repetition_loop("   \n   " * 40) is False
    assert detect_repetition_loop("| --- " * 30) is False
    assert detect_repetition_loop("-" * 200) is False


def test_truncation_uses_actual_max_tokens_and_reports_na_when_missing(tmp_path: Path) -> None:
    # Never hardcode 1024: completion_tokens=1024 with max_tokens=2048 & stop is NOT truncated.
    assert (
        classify_truncation(
            {"completion_tokens": 1024, "max_tokens": 2048, "finish_reason": "stop"}
        )
        is False
    )
    # Smaller custom cap max_tokens=256 MUST trigger truncation at 256.
    assert classify_truncation({"completion_tokens": 256, "max_tokens": 256}) is True
    # Explicit finish_reason="length" always counts as truncated even without completion_tokens.
    assert classify_truncation({"finish_reason": "length"}) is True
    # Missing completion_tokens & finish_reason -> None (N/A).
    assert classify_truncation({"text": "hello"}) is None
    # Completion tokens present without max_tokens or finish_reason -> None (N/A, never assumes 1024).
    assert classify_truncation({"completion_tokens": 1024}) is None

    # CLI score text output prints `trunc=N/A` and JSON emits `null` when length info is absent.
    pack = tmp_path / "gsm_na.jsonl"
    _write_jsonl(pack, [{"id": "g1", "rendered": "Q", "gold": "5"}])
    preds = tmp_path / "preds_na.jsonl"
    _write_jsonl(preds, [{"id": "g1", "text": "#### 5"}])

    out_json = io.StringIO()
    with redirect_stdout(out_json):
        assert cli_main(["score", "--pack", str(pack), "--preds", str(preds), "--json"]) == 0
    scored = json.loads(out_json.getvalue())
    assert scored["diagnostics"]["trunc_cnt"] is None
    assert scored["diagnostics"]["trunc_unknown_cnt"] == 1

    out_txt = io.StringIO()
    with redirect_stdout(out_txt):
        assert cli_main(["score", "--pack", str(pack), "--preds", str(preds)]) == 0
    assert "trunc=N/A" in out_txt.getvalue()


def test_ifeval_missing_extra_raises_clean_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pack = tmp_path / "if.jsonl"
    _write_jsonl(
        pack,
        [
            {
                "id": "if_1",
                "key": 1,
                "prompt": "Say hello in Spanish.",
                "rendered": "Say hello in Spanish.",
                "instruction_id_list": ["language:response_language"],
                "kwargs": [{"language": "es"}],
            }
        ],
    )
    preds = tmp_path / "if_preds.jsonl"
    _write_jsonl(preds, [{"id": "if_1", "text": "Hola mundo."}])

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name in ("langdetect", "evalscope.benchmarks.ifeval.utils"):
            raise ImportError(f"missing {name}")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(
        ImportError, match=r"uv pip install 'evalscope>=1\.15\.1' 'langdetect>=1\.0\.9'"
    ):
        grade_ifeval(pack, preds)


def test_ifeval_resets_langdetect_seed_per_item_for_order_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "id": "if_1",
            "key": 101,
            "prompt": "Prompt 1",
            "rendered": "Prompt 1",
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": "en", "unused": None}],
        },
        {
            "id": "if_2",
            "key": 102,
            "prompt": "Prompt 2",
            "rendered": "Prompt 2",
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": "es"}],
        },
        {
            "id": "if_3",
            "key": 103,
            "prompt": "Prompt 3",
            "rendered": "Prompt 3",
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": "fr"}],
        },
    ]
    preds = {
        "if_1": {
            "id": "if_1",
            "text": "Hello world",
            "finish_reason": "stop",
            "completion_tokens": 4,
            "max_tokens": 64,
        },
        "if_2": {
            "id": "if_2",
            "text": "Hola mundo",
            "finish_reason": "stop",
            "completion_tokens": 4,
            "max_tokens": 64,
        },
        "if_3": {
            "id": "if_3",
            "text": "Bonjour monde",
            "finish_reason": "stop",
            "completion_tokens": 4,
            "max_tokens": 64,
        },
    }

    # Simulated langdetect + evalscope where forgetting per-item seed reset causes order-dependent drift.
    seed_events: list[int] = []
    raise_on_key: int | None = None

    class FakeDetectorFactory:
        _seed: int = 42

        @classmethod
        def _set_seed(cls, val: int) -> None:
            cls._seed = val
            seed_events.append(val)

    class _SeedDescriptor:
        def __get__(self, obj: Any, owner: Any = None) -> int:
            return FakeDetectorFactory._seed

        def __set__(self, obj: Any, value: int) -> None:
            FakeDetectorFactory._set_seed(value)

    class DetectorFactoryObj:
        seed = _SeedDescriptor()

    fake_factory = DetectorFactoryObj()

    @dataclass
    class FakeInputExample:
        key: int
        prompt: str
        instruction_id_list: list[str]
        kwargs: list[dict[str, Any]]

    @dataclass
    class FakeOutcome:
        follow_all_instructions: bool
        follow_instruction_list: list[bool]

    def _eval_with_stateful_seed(inp: FakeInputExample, response: str, loose: bool) -> FakeOutcome:
        if raise_on_key is not None and inp.key == raise_on_key:
            FakeDetectorFactory._seed = 999
            raise RuntimeError("simulated grader crash")
        # Only returns deterministic item score when DetectorFactory.seed was freshly reset to 0!
        ok = fake_factory.seed == 0 and (inp.key != 102 or loose)
        # Mutate seed state to simulate langdetect RNG advancing across calls.
        fake_factory._seed_mutated = True  # type: ignore[attr-defined]
        FakeDetectorFactory._seed += 1
        return FakeOutcome(follow_all_instructions=ok, follow_instruction_list=[ok])

    fake_langdetect = types.SimpleNamespace(DetectorFactory=fake_factory)
    fake_ifeval_utils = types.SimpleNamespace(
        InputExample=FakeInputExample,
        test_instruction_following_strict=lambda inp, txt: _eval_with_stateful_seed(
            inp, txt, False
        ),
        test_instruction_following_loose=lambda inp, txt: _eval_with_stateful_seed(inp, txt, True),
    )

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "langdetect":
            return fake_langdetect
        if name == "evalscope.benchmarks.ifeval.utils":
            return fake_ifeval_utils
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    pack_fwd = tmp_path / "if_fwd.jsonl"
    pack_rev = tmp_path / "if_rev.jsonl"
    _write_jsonl(pack_fwd, items)
    _write_jsonl(pack_rev, list(reversed(items)))

    s_fwd = grade_ifeval(pack_fwd, preds, subject_id="fwd")
    # 3 items * 2 calls (strict + loose): each sets seed=0 then restores caller seed=42
    assert seed_events == [0, 42, 0, 42, 0, 42, 0, 42, 0, 42, 0, 42]
    assert fake_factory.seed == 42

    seed_events.clear()
    s_rev = grade_ifeval(pack_rev, preds, subject_id="rev")
    assert seed_events == [0, 42, 0, 42, 0, 42, 0, 42, 0, 42, 0, 42]
    assert fake_factory.seed == 42

    assert s_fwd.metrics == s_rev.metrics
    assert s_fwd.metrics["prompt_strict_pct"] == pytest.approx(66.67)
    assert s_fwd.metrics["prompt_loose_pct"] == pytest.approx(100.0)
    assert dict(zip(s_fwd.item_ids, s_fwd.per_item["prompt_strict"], strict=True)) == dict(
        zip(s_rev.item_ids, s_rev.per_item["prompt_strict"], strict=True)
    )

    # Seed MUST still be restored when an IFEval grading call raises an exception
    import random as py_random

    py_random.seed(12345)
    expected_next = py_random.random()
    py_random.seed(12345)
    _ = grade_ifeval(pack_fwd, preds, subject_id="rand_check")
    assert py_random.random() == expected_next

    py_random.seed(12345)
    raise_on_key = 102
    with pytest.raises(RuntimeError, match="simulated grader crash"):
        grade_ifeval(pack_fwd, preds, subject_id="crash")
    assert fake_factory.seed == 42
    assert py_random.random() == expected_next


def test_score_summary_deserialization_validates_schema_version_and_binary_fields() -> None:
    valid_raw: dict[str, Any] = {
        "schema_version": 1,
        "task": "gsm8k",
        "subject_id": "arm_a",
        "n": 2,
        "metrics": {"acc_pct": 50.0},
        "diagnostics": {"trunc_cnt": 0},
        "per_item": {"acc": [True, 0], "strict": [1, False]},
        "item_ids": ["q1", "q2"],
    }
    parsed = ScoreSummary.from_dict(valid_raw)
    assert parsed.per_item == {"acc": [1, 0], "strict": [1, 0]}

    # Missing or unsupported / non-exact schema_version must fail closed
    missing_sv = dict(valid_raw)
    missing_sv.pop("schema_version")
    with pytest.raises(ValueError, match="schema_version"):
        ScoreSummary.from_dict(missing_sv)

    for bad_sv in (0, 2, "1", 1.0, True, None):
        bad_obj = dict(valid_raw, schema_version=bad_sv)
        with pytest.raises(ValueError, match="schema_version"):
            ScoreSummary.from_dict(bad_obj)

    # Non-binary per_item values (floats, strings, out-of-range ints, None) must fail closed
    for bad_vec in ([0.5, 1], [1.0, 0], [0.0, 1], ["1", 0], [2, 0], [-1, 1], [None, 1]):
        bad_obj = dict(valid_raw, per_item={"acc": bad_vec})
        with pytest.raises(ValueError, match="must be binary"):
            ScoreSummary.from_dict(bad_obj)
