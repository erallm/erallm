"""Task graders (GSM8K, IFEval, MMLU) and response diagnostics for `erallm-eval`."""

from __future__ import annotations

import importlib
import importlib.metadata
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from erallm_eval.schema import (
    ScoreSummary,
    load_jsonl,
    normalize_mmlu_gold,
    parse_gsm8k_gold,
    verify_pack,
)

# GSM8K extraction patterns
_HASH_LINE_RE = re.compile(r"####\s*([^\n\r]+)")
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")
_CURRENCY_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\s*[$€£]?\s*[+-]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
)

# MMLU extraction patterns
_MMLU_EXPLICIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"####\s*(?:\*\*|\*)?\s*\(?([A-J])\)?(?:\*\*|\*)?(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}?\s*\}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:final\s+|correct\s+)?answer\s*(?:is|:)\s*(?:option\s+|choice\s+)?"
        r"(?:\*\*|\*)?\s*\(?([A-J])\)?(?:\*\*|\*)?(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:best\s+)?(?:option|choice)\s*(?:is|:)\s*"
        r"(?:\*\*|\*)?\s*\(?([A-J])\)?(?:\*\*|\*)?(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
)
_MMLU_STANDALONE_RE = re.compile(r"^(?:\*\*|\*)?\(?([A-J])\)?(?:\*\*|\*)?\.?$", re.IGNORECASE)
_MMLU_LEADING_RE = re.compile(r"^\(?([A-J])\)?[.):](?:\s|$)")
_MMLU_ISOLATED_UPPER_RE = re.compile(r"(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])")


def detect_repetition_loop(
    text: str,
    *,
    tail_window: int = 512,
    min_period: int = 8,
    max_period: int = 160,
    min_repeats: int = 4,
    min_total_chars: int = 80,
) -> bool:
    """Detect degenerate multi-span repetition loops in the trailing window of a completion.

    Scans contiguous periodic runs across periods `[min_period, max_period]` so arbitrary
    n-gram/substring cycles and partial trailing cycles are detected without relying on
    a handful of hardcoded tail lengths.
    """
    if not text or len(text) < min_total_chars:
        return False
    tail = text[-tail_window:] if len(text) > tail_window else text
    n = len(tail)
    upper = min(max_period, n // min_repeats)
    if upper < min_period:
        return False

    for period in range(min_period, upper + 1):
        threshold = max(min_total_chars, min_repeats * period)
        if threshold > n:
            continue
        streak = 0
        for i in range(period, n):
            if tail[i] == tail[i - period]:
                streak += 1
                if streak + period >= threshold:
                    unit = tail[i - period + 1 : i + 1]
                    if unit.strip() and any(ch.isalnum() for ch in unit):
                        return True
            else:
                streak = 0
    return False


def classify_truncation(
    rec: Mapping[str, Any],
    *,
    default_max_tokens: int | None = None,
) -> bool | None:
    """Determine whether a completion record hit the generation token limit.

    Never assumes a hardcoded token cap: compares against `rec["max_tokens"]` (or
    `default_max_tokens`) and `finish_reason`, returning `None` when neither signal
    is available.
    """
    fr = rec.get("finish_reason")
    if isinstance(fr, str) and fr.strip().lower() == "length":
        return True

    raw_ct = rec.get("completion_tokens")
    ct: int | None = None
    if not isinstance(raw_ct, bool) and isinstance(raw_ct, int) and raw_ct >= 0:
        ct = raw_ct

    raw_limit = rec.get("max_tokens")
    limit: int | None = None
    if not isinstance(raw_limit, bool) and isinstance(raw_limit, int) and raw_limit > 0:
        limit = raw_limit
    elif (
        default_max_tokens is not None
        and not isinstance(default_max_tokens, bool)
        and default_max_tokens > 0
    ):
        limit = default_max_tokens

    if ct is not None and limit is not None and ct >= limit:
        return True
    if isinstance(fr, str) and fr.strip():
        return False
    if ct is not None and limit is not None:
        return False
    return None


def _parse_numeric_token(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    # Strip currency symbols while rejecting ambiguous double signs like `+-5` or `--5`.
    stripped = cleaned.replace("$", "").replace("€", "").replace("£", "").replace(",", "")
    stripped = re.sub(r"\s+", "", stripped)
    if re.search(r"[+-]{2,}", stripped):
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def extract_gsm8k_answer(text: str) -> tuple[float | None, str]:
    """Extract a GSM8K numeric answer via strict `####` match or flexible fallback.

    Returns `(value, source)` where `source` is one of:
    `"hash"`, `"boxed"`, `"fallback_last_num"`, or `"parse_fail"`.
    """
    if not text:
        return None, "parse_fail"

    # 1. Strict #### marker (last occurrence).
    hash_matches = list(_HASH_LINE_RE.finditer(text))
    if hash_matches:
        tail = hash_matches[-1].group(1)
        nums = _CURRENCY_NUM_RE.findall(tail)
        for cand in nums:
            val = _parse_numeric_token(cand)
            if val is not None:
                return val, "hash"

    # 2. Flexible fallback: last \boxed{...}.
    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        nums = _CURRENCY_NUM_RE.findall(boxed_matches[-1])
        for cand in reversed(nums):
            val = _parse_numeric_token(cand)
            if val is not None:
                return val, "boxed"

    # 3. Flexible fallback: last numeric literal in completion.
    all_nums = _CURRENCY_NUM_RE.findall(text)
    for cand in reversed(all_nums):
        val = _parse_numeric_token(cand)
        if val is not None:
            return val, "fallback_last_num"

    return None, "parse_fail"


def extract_mmlu_answer(
    text: str,
    *,
    valid_choices: Sequence[str] = ("A", "B", "C", "D"),
) -> tuple[str | None, str]:
    """Extract a generative MMLU multiple-choice letter (`A`..`J`).

    Returns `(choice_letter, source)` where `source` is one of:
    `"explicit"`, `"standalone"`, `"fallback_letter"`, or `"parse_fail"`.
    """
    if not text or not text.strip():
        return None, "parse_fail"

    valid = {c.strip().upper() for c in valid_choices if c.strip()}
    if not valid:
        raise ValueError("valid_choices must be non-empty")

    # 1. Explicit answer / boxed / hash patterns (take last valid match).
    for pattern in _MMLU_EXPLICIT_PATTERNS:
        matches = [m.upper() for m in pattern.findall(text) if m.upper() in valid]
        if matches:
            return matches[-1], "explicit"

    # 2. Standalone single-letter response, leading `B) ...`, or standalone final line.
    stripped = text.strip()
    m_single = _MMLU_STANDALONE_RE.match(stripped)
    if m_single and m_single.group(1).upper() in valid:
        return m_single.group(1).upper(), "standalone"

    non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if non_empty_lines:
        m_last = _MMLU_STANDALONE_RE.match(non_empty_lines[-1])
        if m_last and m_last.group(1).upper() in valid:
            return m_last.group(1).upper(), "standalone"

    m_lead = _MMLU_LEADING_RE.match(stripped)
    if m_lead and m_lead.group(1).upper() in valid:
        return m_lead.group(1).upper(), "standalone"

    # 3. Fallback: last isolated uppercase valid choice letter.
    isolated = [m for m in _MMLU_ISOLATED_UPPER_RE.findall(text) if m in valid]
    if isolated:
        return isolated[-1], "fallback_letter"

    return None, "parse_fail"


def _load_pred_map(preds: Path | Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    if isinstance(preds, Path):
        rows = load_jsonl(preds)
        pred_map: dict[str, dict[str, Any]] = {}
        for idx, row in enumerate(rows, 1):
            item_id = row.get("id")
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(f"{preds.name}:{idx}: prediction missing non-empty string 'id'")
            pred_map[item_id] = row
        return pred_map
    return {str(k): dict(v) for k, v in preds.items()}


def _build_common_diagnostics(
    records: Sequence[Mapping[str, Any]],
    *,
    default_max_tokens: int | None,
) -> dict[str, int | float | None]:
    trunc_true = 0
    trunc_known = 0
    trunc_unknown = 0
    loop_cnt = 0
    empty_cnt = 0
    ctoks: list[int] = []
    walls: list[float] = []
    paired_ctoks: list[int] = []
    paired_walls: list[float] = []

    for rec in records:
        txt = rec.get("text")
        text_str = txt if isinstance(txt, str) else ""
        if not text_str.strip():
            empty_cnt += 1
        if detect_repetition_loop(text_str):
            loop_cnt += 1

        tr = classify_truncation(rec, default_max_tokens=default_max_tokens)
        if tr is None:
            trunc_unknown += 1
        else:
            trunc_known += 1
            if tr:
                trunc_true += 1

        raw_ct = rec.get("completion_tokens")
        ct: int | None = None
        if not isinstance(raw_ct, bool) and isinstance(raw_ct, int) and raw_ct >= 0:
            ct = raw_ct
            ctoks.append(ct)

        raw_wall = rec.get("wall_s")
        wall: float | None = None
        if (
            not isinstance(raw_wall, bool)
            and isinstance(raw_wall, (int, float))
            and math.isfinite(float(raw_wall))
            and float(raw_wall) >= 0.0
        ):
            wall = float(raw_wall)
            walls.append(wall)

        if ct is not None and wall is not None:
            paired_ctoks.append(ct)
            paired_walls.append(wall)

    total_wall = round(sum(walls), 3) if walls else None
    eff_tok_s: float | None = None
    if paired_walls and sum(paired_walls) > 0.0:
        eff_tok_s = round(sum(paired_ctoks) / sum(paired_walls), 2)

    return {
        "trunc_cnt": trunc_true if trunc_known > 0 else None,
        "trunc_unknown_cnt": trunc_unknown,
        "loop_cnt": loop_cnt,
        "empty_cnt": empty_cnt,
        "avg_completion_tokens": round(sum(ctoks) / len(ctoks), 2) if ctoks else None,
        "total_wall_s": total_wall,
        "effective_tok_s": eff_tok_s,
    }


def grade_gsm8k(
    pack_path: Path,
    preds: Path | Mapping[str, Mapping[str, Any]],
    *,
    subject_id: str = "subject",
    default_max_tokens: int | None = None,
) -> ScoreSummary:
    """Grade GSM8K predictions with strict `####` and flexible fallback tracking."""
    verify_pack(pack_path, task="gsm8k")
    items = load_jsonl(pack_path)
    pred_map = _load_pred_map(preds)

    acc: list[int] = []
    strict_hash_acc: list[int] = []
    item_ids: list[str] = []
    ordered_recs: list[dict[str, Any]] = []
    parse_fail = 0
    fallback_parse = 0

    for idx, item in enumerate(items, 1):
        item_id = str(item["id"])
        if item_id not in pred_map:
            raise ValueError(f"missing prediction for gsm8k item {item_id!r}")
        rec = pred_map[item_id]
        ordered_recs.append(rec)
        item_ids.append(item_id)

        gold_val = parse_gsm8k_gold(item["gold"], context=f"{pack_path.name}:{idx}")
        txt = rec.get("text")
        pred_val, src = extract_gsm8k_answer(txt if isinstance(txt, str) else "")
        ok = pred_val is not None and abs(pred_val - gold_val) <= 1e-6
        acc.append(int(ok))
        strict_hash_acc.append(int(ok and src == "hash"))
        if src == "parse_fail":
            parse_fail += 1
        elif src != "hash":
            fallback_parse += 1

    n = len(items)
    diag = _build_common_diagnostics(ordered_recs, default_max_tokens=default_max_tokens)
    diag["parse_fail"] = parse_fail
    diag["fallback_parse"] = fallback_parse

    return ScoreSummary(
        task="gsm8k",
        subject_id=subject_id,
        n=n,
        metrics={
            "acc_pct": round(sum(acc) / n * 100.0, 2),
            "strict_hash_acc_pct": round(sum(strict_hash_acc) / n * 100.0, 2),
        },
        diagnostics=diag,
        per_item={
            "acc": acc,
            "strict_hash_acc": strict_hash_acc,
        },
        item_ids=item_ids,
    )


def grade_mmlu(
    pack_path: Path,
    preds: Path | Mapping[str, Mapping[str, Any]],
    *,
    subject_id: str = "subject",
    default_max_tokens: int | None = None,
) -> ScoreSummary:
    """Grade MMLU / MMLU-Pro generative predictions (`A`..`J`)."""
    verify_pack(pack_path, task="mmlu")
    items = load_jsonl(pack_path)
    pred_map = _load_pred_map(preds)

    acc: list[int] = []
    explicit_acc: list[int] = []
    item_ids: list[str] = []
    ordered_recs: list[dict[str, Any]] = []
    parse_fail = 0
    fallback_parse = 0

    for idx, item in enumerate(items, 1):
        item_id = str(item["id"])
        if item_id not in pred_map:
            raise ValueError(f"missing prediction for mmlu item {item_id!r}")
        rec = pred_map[item_id]
        ordered_recs.append(rec)
        item_ids.append(item_id)

        gold_letter, valid_choices = normalize_mmlu_gold(item, context=f"{pack_path.name}:{idx}")
        txt = rec.get("text")
        pred_letter, src = extract_mmlu_answer(
            txt if isinstance(txt, str) else "",
            valid_choices=valid_choices,
        )
        ok = pred_letter == gold_letter
        acc.append(int(ok))
        explicit_acc.append(int(ok and src in ("explicit", "standalone")))
        if src == "parse_fail":
            parse_fail += 1
        elif src == "fallback_letter":
            fallback_parse += 1

    n = len(items)
    diag = _build_common_diagnostics(ordered_recs, default_max_tokens=default_max_tokens)
    diag["parse_fail"] = parse_fail
    diag["fallback_parse"] = fallback_parse

    return ScoreSummary(
        task="mmlu",
        subject_id=subject_id,
        n=n,
        metrics={
            "acc_pct": round(sum(acc) / n * 100.0, 2),
            "explicit_acc_pct": round(sum(explicit_acc) / n * 100.0, 2),
        },
        diagnostics=diag,
        per_item={
            "acc": acc,
            "explicit_acc": explicit_acc,
        },
        item_ids=item_ids,
    )


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_ifeval_backend() -> tuple[Any, Any, Any, Any, dict[str, str]]:
    try:
        langdetect_mod = importlib.import_module("langdetect")
        ifeval_utils = importlib.import_module("evalscope.benchmarks.ifeval.utils")
    except ImportError as exc:
        raise ImportError(
            "IFEval grading requires the optional `[ifeval]` dependencies "
            "(`evalscope` and `langdetect`). Install them with "
            "`pip install 'erallm-eval[ifeval]'` or `uv sync --extra ifeval`."
        ) from exc

    detector_factory = getattr(langdetect_mod, "DetectorFactory", None)
    input_example = getattr(ifeval_utils, "InputExample", None)
    test_strict = getattr(ifeval_utils, "test_instruction_following_strict", None)
    test_loose = getattr(ifeval_utils, "test_instruction_following_loose", None)
    if (
        detector_factory is None
        or input_example is None
        or test_strict is None
        or test_loose is None
    ):
        raise ImportError(
            "Installed `evalscope`/`langdetect` modules do not expose the expected "
            "IFEval grading symbols (`DetectorFactory`, `InputExample`, "
            "`test_instruction_following_strict`, `test_instruction_following_loose`)."
        )
    versions = {
        "evalscope": _pkg_version("evalscope"),
        "langdetect": _pkg_version("langdetect"),
    }
    return detector_factory, input_example, test_strict, test_loose, versions


def grade_ifeval(
    pack_path: Path,
    preds: Path | Mapping[str, Mapping[str, Any]],
    *,
    subject_id: str = "subject",
    default_max_tokens: int | None = None,
) -> ScoreSummary:
    """Grade IFEval predictions via optional `[ifeval]` extra with per-item seed reset.

    Resets `langdetect.DetectorFactory.seed = 0` before every item evaluation (both
    strict and loose) to guarantee order-independent deterministic scoring.
    """
    verify_pack(pack_path, task="ifeval")
    detector_factory, input_example_cls, test_strict, test_loose, versions = _load_ifeval_backend()
    items = load_jsonl(pack_path)
    pred_map = _load_pred_map(preds)

    prompt_strict: list[int] = []
    prompt_loose: list[int] = []
    inst_strict: list[int] = []
    inst_loose: list[int] = []
    item_ids: list[str] = []
    ordered_recs: list[dict[str, Any]] = []

    for item in items:
        item_id = str(item["id"])
        if item_id not in pred_map:
            raise ValueError(f"missing prediction for ifeval item {item_id!r}")
        rec = pred_map[item_id]
        ordered_recs.append(rec)
        item_ids.append(item_id)

        txt = rec.get("text")
        text_str = txt if isinstance(txt, str) else ""
        clean_kw = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in item["kwargs"]]
        inp = input_example_cls(
            key=item["key"],
            prompt=item["prompt"],
            instruction_id_list=item["instruction_id_list"],
            kwargs=clean_kw,
        )

        # Reset langdetect RNG seed per item so scoring never depends on item ordering.
        detector_factory.seed = 0
        res_strict = test_strict(inp, text_str)
        detector_factory.seed = 0
        res_loose = test_loose(inp, text_str)

        prompt_strict.append(int(bool(res_strict.follow_all_instructions)))
        prompt_loose.append(int(bool(res_loose.follow_all_instructions)))
        inst_strict.extend(int(bool(x)) for x in res_strict.follow_instruction_list)
        inst_loose.extend(int(bool(x)) for x in res_loose.follow_instruction_list)

    n = len(items)
    n_inst = len(inst_strict)
    diag = _build_common_diagnostics(ordered_recs, default_max_tokens=default_max_tokens)
    diag["total_instructions"] = n_inst

    return ScoreSummary(
        task="ifeval",
        subject_id=subject_id,
        n=n,
        metrics={
            "prompt_strict_pct": round(sum(prompt_strict) / n * 100.0, 2),
            "prompt_loose_pct": round(sum(prompt_loose) / n * 100.0, 2),
            "inst_strict_pct": round(sum(inst_strict) / n_inst * 100.0, 2) if n_inst else 0.0,
            "inst_loose_pct": round(sum(inst_loose) / n_inst * 100.0, 2) if n_inst else 0.0,
        },
        diagnostics=diag,
        per_item={
            "prompt_strict": prompt_strict,
            "prompt_loose": prompt_loose,
        },
        item_ids=item_ids,
        grader_versions=versions,
    )
