"""Shared native run-record validation, prediction loading, and diagnostic aggregation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from erallm_eval._io import select_nonblank_prompt_text
from erallm_eval.schema import (
    PROMPT_MODES,
    RUN_RECORD_SCHEMA_VERSION,
    SERVER_PROFILES,
    PackManifest,
    compute_run_fingerprint,
    load_jsonl,
)

NATIVE_RECORD_KEYS = frozenset(
    {
        "schema_version",
        "pack_sha256",
        "run_fingerprint",
        "prompt_mode",
        "server_profile",
        "model",
        "seed",
        "temperature",
        "top_p",
        "stop",
    }
)


def optional_nonneg_int(val: Any) -> int | None:
    """Return `val` if it is a non-negative non-bool `int`, else `None`."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None
    return val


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

    ct = optional_nonneg_int(rec.get("completion_tokens"))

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


def validate_run_record(row: Mapping[str, Any], ctx: str) -> str:
    """Validate an existing native runner record and verify its `run_fingerprint`."""
    sv = row.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != RUN_RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"{ctx}: requires schema_version == {RUN_RECORD_SCHEMA_VERSION}, got {sv!r}"
        )
    if "text" not in row or not isinstance(row["text"], str):
        raise ValueError(f"{ctx}: missing or non-string 'text'")
    if "finish_reason" not in row:
        raise ValueError(f"{ctx}: missing required key 'finish_reason'")
    fr = row["finish_reason"]
    if fr is not None and (not isinstance(fr, str) or not fr.strip()):
        raise ValueError(f"{ctx}: 'finish_reason' must be null or non-empty str")

    for tok_key in ("prompt_tokens", "completion_tokens"):
        if tok_key not in row:
            raise ValueError(f"{ctx}: missing required key {tok_key!r}")
        tval = row[tok_key]
        if tval is not None and (isinstance(tval, bool) or not isinstance(tval, int) or tval < 0):
            raise ValueError(f"{ctx}: {tok_key!r} must be null or non-negative int")

    max_tokens = row.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"{ctx}: 'max_tokens' must be a positive int")

    if "wall_s" not in row:
        raise ValueError(f"{ctx}: missing required key 'wall_s'")
    raw_wall = row["wall_s"]
    if raw_wall is not None and (
        isinstance(raw_wall, bool)
        or not isinstance(raw_wall, (int, float))
        or not math.isfinite(float(raw_wall))
        or float(raw_wall) < 0.0
    ):
        raise ValueError(f"{ctx}: 'wall_s' must be null or finite non-negative number")

    raw_idx = row.get("index")
    if raw_idx is not None and (isinstance(raw_idx, bool) or not isinstance(raw_idx, int)):
        raise ValueError(f"{ctx}: 'index' must be null or int")
    raw_req_id = row.get("request_id")
    if raw_req_id is not None and not isinstance(raw_req_id, str):
        raise ValueError(f"{ctx}: 'request_id' must be null or str")
    raw_timings = row.get("timings")
    if raw_timings is not None and not isinstance(raw_timings, Mapping):
        raise ValueError(f"{ctx}: 'timings' must be null or mapping")

    pack_sha = row.get("pack_sha256")
    if (
        not isinstance(pack_sha, str)
        or len(pack_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in pack_sha)
    ):
        raise ValueError(f"{ctx}: missing or invalid 64-char hex 'pack_sha256'")
    prompt_mode = row.get("prompt_mode")
    if not isinstance(prompt_mode, str) or prompt_mode not in PROMPT_MODES:
        raise ValueError(f"{ctx}: invalid 'prompt_mode' {prompt_mode!r}")
    server_profile = row.get("server_profile")
    if not isinstance(server_profile, str) or server_profile not in SERVER_PROFILES:
        raise ValueError(f"{ctx}: invalid 'server_profile' {server_profile!r}")
    model = row.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"{ctx}: missing or invalid 'model'")
    seed = row.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"{ctx}: missing or invalid integer 'seed'")
    raw_temp = row.get("temperature")
    if (
        isinstance(raw_temp, bool)
        or not isinstance(raw_temp, (int, float))
        or not math.isfinite(float(raw_temp))
        or float(raw_temp) < 0.0
    ):
        raise ValueError(f"{ctx}: missing or invalid 'temperature'")
    raw_top_p = row.get("top_p")
    if (
        isinstance(raw_top_p, bool)
        or not isinstance(raw_top_p, (int, float))
        or not math.isfinite(float(raw_top_p))
        or not (0.0 < float(raw_top_p) <= 1.0)
    ):
        raise ValueError(f"{ctx}: missing or invalid 'top_p'")
    raw_stop = row.get("stop")
    if not isinstance(raw_stop, list) or not all(isinstance(s, str) for s in raw_stop):
        raise ValueError(f"{ctx}: missing or invalid list[str] 'stop'")

    recorded_fp = row.get("run_fingerprint")
    if (
        not isinstance(recorded_fp, str)
        or len(recorded_fp) != 64
        or any(ch not in "0123456789abcdef" for ch in recorded_fp)
    ):
        raise ValueError(f"{ctx}: missing or invalid 'run_fingerprint'")
    computed_fp = compute_run_fingerprint(
        schema_version=sv,
        pack_sha256=pack_sha,
        model=model,
        server_profile=server_profile,
        prompt_mode=prompt_mode,
        max_tokens=max_tokens,
        temperature=float(raw_temp),
        top_p=float(raw_top_p),
        seed=seed,
        stop=raw_stop,
    )
    if recorded_fp != computed_fp:
        raise ValueError(
            f"{ctx}: run_fingerprint integrity mismatch "
            f"(recorded {recorded_fp}, computed {computed_fp})"
        )
    return recorded_fp


def load_and_validate_predictions(
    preds: Path | Mapping[str, Mapping[str, Any]],
    *,
    pack_manifest: PackManifest,
    pack_items: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Load predictions and enforce unique IDs, string text, 1:1 pack coverage, and run identity."""
    entries: list[tuple[str, str, dict[str, Any]]] = []
    if isinstance(preds, Path):
        rows = load_jsonl(preds)
        for idx, row in enumerate(rows, 1):
            ctx = f"{preds.name}:{idx}"
            item_id = row.get("id")
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(f"{ctx}: prediction missing non-empty string 'id'")
            entries.append((ctx, item_id, row))
    else:
        for key, raw_rec in preds.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"prediction mapping key must be a non-empty string, got {key!r}")
            ctx = f"preds[{key!r}]"
            if not isinstance(raw_rec, Mapping):
                raise ValueError(f"{ctx}: prediction must be a mapping")
            rec = dict(raw_rec)
            if "id" in rec:
                rec_id = rec["id"]
                if not isinstance(rec_id, str) or rec_id != key:
                    raise ValueError(f"{ctx}: prediction id {rec_id!r} does not match key {key!r}")
            entries.append((ctx, key, rec))

    pack_by_id = {str(item["id"]): item for item in pack_items}
    pred_map: dict[str, dict[str, Any]] = {}
    seen_native: bool | None = None
    file_fp: str | None = None

    for ctx, item_id, row in entries:
        if item_id in pred_map:
            raise ValueError(f"{ctx}: duplicate prediction id {item_id!r}")
        if "text" not in row or not isinstance(row["text"], str):
            raise ValueError(f"{ctx}: prediction requires string 'text'")
        if "task" in row:
            raw_task = row["task"]
            if not isinstance(raw_task, str) or raw_task.strip().lower() != pack_manifest.task:
                raise ValueError(
                    f"{ctx}: prediction task {raw_task!r} does not match pack task "
                    f"{pack_manifest.task!r}"
                )

        is_native = any(key in row for key in NATIVE_RECORD_KEYS)
        if seen_native is None:
            seen_native = is_native
        elif is_native != seen_native:
            raise ValueError(
                f"{ctx}: cannot mix native runner records and plain predictions in the same input"
            )

        if is_native:
            rec_pack_sha = row.get("pack_sha256")
            if rec_pack_sha != pack_manifest.sha256:
                raise ValueError(
                    f"{ctx}: prediction pack_sha256 {rec_pack_sha!r} does not match "
                    f"verified pack {pack_manifest.sha256!r}"
                )
            rec_fp = validate_run_record(row, ctx)
            pack_item = pack_by_id.get(item_id)
            if pack_item is not None:
                if row["prompt_mode"] == "ids":
                    p_ids = pack_item.get("prompt_ids")
                    if p_ids is None:
                        raise ValueError(
                            f"{ctx}: prediction prompt_mode='ids' but pack item {item_id!r} "
                            "has no prompt_ids"
                        )
                    expected_len = len(p_ids)
                    if row["prompt_tokens"] != expected_len:
                        raise ValueError(
                            f"{ctx}: prediction prompt_tokens={row['prompt_tokens']!r} "
                            f"does not match pack prompt_ids length {expected_len}"
                        )
                elif (
                    row["prompt_mode"] == "rendered"
                    and select_nonblank_prompt_text(pack_item)[0] is None
                ):
                    raise ValueError(
                        f"{ctx}: prediction prompt_mode='rendered' but pack item "
                        f"{item_id!r} has no nonblank prompt text"
                    )
            if file_fp is None:
                file_fp = rec_fp
            elif rec_fp != file_fp:
                raise ValueError(
                    f"{ctx}: inconsistent run_fingerprint across predictions "
                    f"({rec_fp} != {file_fp})"
                )

        pred_map[item_id] = row

    for item in pack_items:
        item_id = str(item["id"])
        if item_id not in pred_map:
            raise ValueError(f"missing prediction for {pack_manifest.task} item {item_id!r}")

    extra_ids = sorted(set(pred_map) - set(pack_by_id))
    if extra_ids:
        raise ValueError(f"unexpected extra prediction id(s) not in pack: {extra_ids[:5]!r}")

    return pred_map, file_fp


def accumulate_record_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    default_max_tokens: int | None,
) -> dict[str, int | float | None]:
    """Accumulate truncation, completion-token, wall-time, and paired throughput diagnostics."""
    trunc_true = 0
    trunc_known = 0
    trunc_unknown = 0
    ctoks: list[int] = []
    walls: list[float] = []
    paired_ctoks: list[int] = []
    paired_walls: list[float] = []

    for rec in records:
        tr = classify_truncation(rec, default_max_tokens=default_max_tokens)
        if tr is None:
            trunc_unknown += 1
        else:
            trunc_known += 1
            if tr:
                trunc_true += 1

        ct = optional_nonneg_int(rec.get("completion_tokens"))
        if ct is not None:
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
        "total_completion_tokens": sum(ctoks) if ctoks else None,
        "avg_completion_tokens": round(sum(ctoks) / len(ctoks), 2) if ctoks else None,
        "total_wall_s": total_wall,
        "effective_tok_s": eff_tok_s,
    }
