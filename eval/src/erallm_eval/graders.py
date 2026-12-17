"""Task graders (GSM8K, IFEval, MMLU) and response diagnostics for `erallm-eval`."""

from __future__ import annotations

import importlib
import importlib.metadata
import math
import random
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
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
_LATEX_TEXT_WRAP_RE = re.compile(r"^\\text\{\s*(.*?)\s*\}$")
_STRICT_NUM_RE = re.compile(
    r"^(?:(?P<s1>[+-])?\s*(?P<c1>[$€£])?|(?P<c2>[$€£])\s*(?P<s2>[+-]))"
    r"\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)$"
)
_FALLBACK_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.,/+-])"
    r"("
    r"(?:[+-]\s*[$€£]?|[$€£]\s*[+-]|[$€£])?\s*"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+(?!,\d))(?:\.\d+)?|\.\d+)"
    r")"
    r"(?![A-Za-z0-9_/,]|\.\d|\s+\d+\s*/)"
)

# MMLU extraction patterns (strictly uppercase choice letters A..J; cue words case-insensitive).
_MMLU_CHOICE_TOKEN = (
    r"(?:"
    r"(?:\*\*|\*)?\s*(?:\(([A-J])\)|\[([A-J])\])\s*(?:\*\*|\*)?"
    r"|(?:\*\*|\*)([A-J])(?:\*\*|\*)(?![A-Za-z0-9])"
    r"|`([A-J])`"
    r"|([A-J])\)(?![A-Za-z0-9])"
    r"|([B-HJ])(?=$|[\r\n.,;:!?)\]\s"
    "\u2014\u2013"
    r"])"
    r"|([AI])(?=$|[\r\n.,;:!?)\]"
    "\u2014\u2013"
    r"]|\s+(?i:because|since|as|which|that|is|was|matches|equals|corresponds)\b)"
    r")"
)
_MMLU_PAIRED_EMPH_RE = re.compile(
    r"(?<!\*)(\*\*|\*)(?![*\s])([^*\n\r]*?(?:####|(?i:\b(?:answer|option|choice)\b))[^*\n\r]*?)(?<![*\s])\1(?!\*)(?![A-Za-z0-9])"
)
_MMLU_EXPLICIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"####\s*" + _MMLU_CHOICE_TOKEN),
    re.compile(
        r"\\boxed\{\s*(?:\\text\{\s*(?:\(([A-J])\)|([A-J]))\s*\}|(?:\(([A-J])\)|([A-J])))\s*\}"
    ),
    re.compile(
        r"(?i:(?:final\s+|correct\s+)?answer\s*(?:is|:)\s*(?:option\s+|choice\s+)?)"
        + _MMLU_CHOICE_TOKEN
    ),
    re.compile(r"(?i:(?:best\s+)?(?:option|choice)\s*(?:is|:)\s*)" + _MMLU_CHOICE_TOKEN),
)
_MMLU_STANDALONE_RE = re.compile(
    r"^(?:\*\*|\*)?(?:\(([A-J])\)|\[([A-J])\]|([A-J])\)?)(?:\*\*|\*)?\.?$"
)
_MMLU_LEADING_RE = re.compile(r"^(?:\(([A-J])\)|([A-J])[.):])(?:\s|$)")
_MMLU_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![A-Za-z0-9])(?:\(([A-J])\)|\[([A-J])\]|\*\*([A-J])\*\*|`([A-J])`)(?![A-Za-z0-9])"
        r"|(?<![A-Za-z0-9.])([A-J])\)(?![A-Za-z0-9])"
        r"|(?i:\b(?:option|choice)\s+)([A-J])(?![A-Za-z0-9])"
    ),
    re.compile(r"(?:^|[\s,:;\->])([A-J])\.?\s*$"),
)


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


def _parse_strict_decimal(raw: str, *, unwrap_latex: bool = False) -> float | None:
    cleaned = raw.strip()
    if unwrap_latex:
        m_txt = _LATEX_TEXT_WRAP_RE.match(cleaned)
        if m_txt:
            cleaned = m_txt.group(1).strip()
    if cleaned.endswith(".") and len(cleaned) > 1 and cleaned[-2].isdigit():
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return None
    m = _STRICT_NUM_RE.match(cleaned)
    if m is None:
        return None
    sign = m.group("s1") or m.group("s2") or ""
    digits = m.group("num").replace(",", "")
    try:
        dec = Decimal(sign + digits)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    val = float(dec)
    if not math.isfinite(val):
        return None
    return 0.0 if val == 0.0 else val


def extract_gsm8k_answer(text: str) -> tuple[float | None, str]:
    """Extract a GSM8K numeric answer via strict `####` match or flexible fallback.

    Returns `(value, source)` where `source` is one of:
    `"hash"`, `"boxed"`, `"fallback_last_num"`, or `"parse_fail"`.
    """
    if not text:
        return None, "parse_fail"

    # 1. Strict #### marker (last occurrence); fail closed on malformed expressions.
    hash_matches = list(_HASH_LINE_RE.finditer(text))
    if hash_matches:
        val = _parse_strict_decimal(hash_matches[-1].group(1))
        return (val, "hash") if val is not None else (None, "parse_fail")

    # 2. Flexible fallback: last \boxed{...}; fail closed on malformed expressions.
    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        val = _parse_strict_decimal(boxed_matches[-1], unwrap_latex=True)
        return (val, "boxed") if val is not None else (None, "parse_fail")

    # 3. Flexible fallback: last standalone decimal literal in completion
    # (skip numbers embedded inside unresolved binary arithmetic expressions like `1 + 2`, `1+2`, `1/2`).
    for match in reversed(list(_FALLBACK_NUM_RE.finditer(text))):
        before = text[: match.start()].rstrip()
        after = text[match.end() :].lstrip()
        token_raw = match.group(1).lstrip()
        if before.endswith("/") or after.startswith("/"):
            continue
        if re.search(r"(?:\d|\))\s*[+\-*/^]\s*(?:[+\-(]\s*)*$", before):
            continue
        if token_raw[:1] in "+-" and re.search(r"(?:\d|\))$", before):
            continue
        if re.match(r"^(?:\)\s*)*[+\-*/^]\s*(?:[+\-(]\s*)*(?:[$€£]?\s*(?:\d|\.\d))", after):
            continue
        val = _parse_strict_decimal(match.group(1))
        if val is not None:
            return val, "fallback_last_num"

    return None, "parse_fail"


def _matched_letter(match: re.Match[str]) -> str:
    for grp in match.groups():
        if grp is not None:
            return grp
    raise AssertionError("MMLU choice pattern matched without capturing a letter")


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

    # 1. Explicit answer / boxed / hash patterns (strictly uppercase; take last valid match).
    # Unwrap paired Markdown emphasis (`*Final answer: B*`, `**Final answer: A**`) around explicit
    # cues without accepting unpaired `*` / `**` operators (`A* search`, `A*B`, `B**2`).
    explicit_text = _MMLU_PAIRED_EMPH_RE.sub(r"\2", text)
    for pattern in _MMLU_EXPLICIT_PATTERNS:
        matches = [
            letter
            for m in pattern.finditer(explicit_text)
            if (letter := _matched_letter(m)) in valid
        ]
        if matches:
            return matches[-1], "explicit"

    # 2. Standalone single-letter response, standalone final line, or leading `B) ...`.
    stripped = text.strip()
    m_single = _MMLU_STANDALONE_RE.match(stripped)
    if m_single:
        letter = _matched_letter(m_single)
        if letter in valid:
            return letter, "standalone"

    non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if non_empty_lines:
        m_last = _MMLU_STANDALONE_RE.match(non_empty_lines[-1])
        if m_last:
            letter = _matched_letter(m_last)
            if letter in valid:
                return letter, "standalone"

    m_lead = _MMLU_LEADING_RE.match(stripped)
    if m_lead:
        letter = _matched_letter(m_lead)
        if letter in valid:
            return letter, "standalone"

    # 3. Fallback: unambiguous choice-delimited token or end-of-answer choice letter.
    for pattern in _MMLU_FALLBACK_PATTERNS:
        fallback_matches = [
            letter for m in pattern.finditer(text) if (letter := _matched_letter(m)) in valid
        ]
        if fallback_matches:
            return fallback_matches[-1], "fallback_letter"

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
            "IFEval grading requires `evalscope>=1.15.1` and `langdetect>=1.0.9`. "
            "Install them in the active environment with "
            "`uv pip install 'evalscope>=1.15.1' 'langdetect>=1.0.9'`."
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


def _call_with_seed_zero(detector_factory: Any, fn: Any, *args: Any) -> Any:
    sentinel = object()
    prev_seed = getattr(detector_factory, "seed", sentinel)
    prev_random_state = random.getstate()
    try:
        detector_factory.seed = 0
        random.seed(0)
        return fn(*args)
    finally:
        random.setstate(prev_random_state)
        if prev_seed is sentinel:
            delattr(detector_factory, "seed")
        else:
            detector_factory.seed = prev_seed


def grade_ifeval(
    pack_path: Path,
    preds: Path | Mapping[str, Mapping[str, Any]],
    *,
    subject_id: str = "subject",
    default_max_tokens: int | None = None,
) -> ScoreSummary:
    """Grade IFEval predictions via runtime-imported `evalscope` with per-item seed isolation.

    Sets `langdetect.DetectorFactory.seed = 0` before every item evaluation (both
    strict and loose) and restores the previous seed in a `finally` block so global
    state never leaks to callers.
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

        # Isolate langdetect RNG seed per item and restore previous global seed afterwards.
        res_strict = _call_with_seed_zero(detector_factory, test_strict, inp, text_str)
        res_loose = _call_with_seed_zero(detector_factory, test_loose, inp, text_str)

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
