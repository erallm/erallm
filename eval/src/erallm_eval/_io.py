"""Strict JSON/JSONL I/O, prompt-text selection, and pack manifest parsing for `erallm-eval`."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SUPPORTED_TASKS = frozenset({"gsm8k", "ifeval", "mmlu"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def reject_nonfinite(token: str) -> Any:
    """Reject `NaN`/`Infinity` constants when parsing JSON inputs."""
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float not allowed: {token!r}")
    return val


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        out[key] = val
    return out


def loads_strict_json(raw_text: str) -> Any:
    """Decode JSON strictly: reject duplicate object keys, NaN/Infinity, and overflowing floats."""
    return json.loads(
        raw_text,
        parse_constant=reject_nonfinite,
        parse_float=_parse_finite_float,
        object_pairs_hook=_reject_duplicate_keys,
    )


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_json_object(path: Path, label: str = "JSON") -> dict[str, Any]:
    """Load a JSON file and require a top-level mapping with strict JSON decoding."""
    raw = loads_strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object, got {type(raw).__name__}")
    return raw


def parse_jsonl_text(raw_text: str, *, source_name: str) -> list[dict[str, Any]]:
    """Parse LF-framed JSONL text into strict JSON objects (preserving U+2028/U+2029 inside lines)."""
    rows: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(raw_text.split("\n"), 1):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not line.strip(" \t"):
            continue
        try:
            obj = loads_strict_json(line)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{source_name}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(
                f"{source_name}:{lineno}: expected JSON object, got {type(obj).__name__}"
            )
        rows.append(obj)
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty LF-framed JSONL lines as JSON objects with strict decoding."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    raw_text = path.read_bytes().decode("utf-8")
    return parse_jsonl_text(raw_text, source_name=path.name)


def select_nonblank_prompt_text(item: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Select the first nonblank string from `rendered` or `prompt`, preserving exact whitespace.

    Returns `(selected_text, from_rendered)`.
    """
    rendered = item.get("rendered")
    if isinstance(rendered, str) and rendered.strip() != "":
        return rendered, True
    prompt_text = item.get("prompt")
    if isinstance(prompt_text, str) and prompt_text.strip() != "":
        return prompt_text, False
    return None, False


def parse_hex_digest(raw: Any, *, field_name: str, context: str) -> str:
    """Validate and normalize a 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(raw, str):
        raise ValueError(f"{context}: {field_name!r} must be a 64-char hex string, got {raw!r}")
    norm = raw.lower()
    if not _SHA256_RE.fullmatch(norm):
        raise ValueError(f"{context}: {field_name!r} must be 64 hex chars, got {raw!r}")
    return norm


def _parse_manifest_entry(
    entry: Mapping[str, Any],
    *,
    context: str,
) -> tuple[str, int | None, str | None]:
    sha_vals: list[tuple[str, str]] = []
    for sha_key in ("sha256", "pack_sha256"):
        if sha_key in entry:
            sha_vals.append(
                (sha_key, parse_hex_digest(entry[sha_key], field_name=sha_key, context=context))
            )
    if not sha_vals:
        raise ValueError(f"{context}: missing required 'sha256'")
    exp_sha = sha_vals[0][1]
    for sha_key, val in sha_vals[1:]:
        if val != exp_sha:
            raise ValueError(
                f"{context}: conflicting digest aliases {sha_vals[0][0]!r} ({exp_sha}) "
                f"vs {sha_key!r} ({val})"
            )

    count_vals: list[tuple[str, int]] = []
    for cnt_key in ("count", "item_count", "n_items"):
        if cnt_key in entry:
            raw_cnt = entry[cnt_key]
            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt <= 0:
                raise ValueError(f"{context}: {cnt_key!r} must be a positive int, got {raw_cnt!r}")
            count_vals.append((cnt_key, raw_cnt))
    exp_cnt: int | None = None
    if count_vals:
        exp_cnt = count_vals[0][1]
        for cnt_key, val in count_vals[1:]:
            if val != exp_cnt:
                raise ValueError(
                    f"{context}: conflicting count aliases {count_vals[0][0]!r} ({exp_cnt}) "
                    f"vs {cnt_key!r} ({val})"
                )

    exp_task: str | None = None
    if "task" in entry:
        raw_task = entry["task"]
        if not isinstance(raw_task, str) or not raw_task.strip():
            raise ValueError(f"{context}: 'task' must be a non-empty string, got {raw_task!r}")
        norm_task = raw_task.strip().lower()
        if norm_task not in SUPPORTED_TASKS:
            raise ValueError(
                f"{context}: unsupported manifest task {raw_task!r}; "
                f"expected one of {sorted(SUPPORTED_TASKS)}"
            )
        exp_task = norm_task

    return exp_sha, exp_cnt, exp_task


def extract_manifest_expectation(
    manifest: Mapping[str, Any],
    pack_path: Path,
) -> tuple[str, int | None, str | None]:
    """Return `(expected_sha256, expected_count, expected_task)` from a pack manifest."""
    pack_name = pack_path.name
    has_section = False
    matches: list[tuple[str, int | None, str | None]] = []

    if "files" in manifest:
        has_section = True
        files = manifest["files"]
        if not isinstance(files, Mapping):
            raise ValueError("manifest 'files' must be a JSON object")
        if pack_name in files:
            entry = files[pack_name]
            ctx = f"manifest files[{pack_name!r}]"
            if isinstance(entry, str):
                matches.append(
                    (parse_hex_digest(entry, field_name="sha256", context=ctx), None, None)
                )
            elif isinstance(entry, Mapping):
                matches.append(_parse_manifest_entry(entry, context=ctx))
            else:
                raise ValueError(f"{ctx}: expected hex digest string or JSON object")

    if "packs" in manifest:
        has_section = True
        packs = manifest["packs"]
        if not isinstance(packs, list):
            raise ValueError("manifest 'packs' must be a JSON list")
        for idx, row in enumerate(packs):
            ctx = f"manifest packs[{idx}]"
            if not isinstance(row, Mapping):
                raise ValueError(f"{ctx}: expected JSON object, got {type(row).__name__}")
            if "file" in row:
                fname = row["file"]
                if not isinstance(fname, str) or not fname.strip():
                    raise ValueError(f"{ctx}: 'file' must be a non-empty string, got {fname!r}")
                if "name" in row and (not isinstance(row["name"], str) or not row["name"].strip()):
                    raise ValueError(
                        f"{ctx}: 'name' must be a non-empty string, got {row['name']!r}"
                    )
            elif "name" in row:
                fname = row["name"]
                if not isinstance(fname, str) or not fname.strip():
                    raise ValueError(f"{ctx}: 'name' must be a non-empty string, got {fname!r}")
            else:
                raise ValueError(f"{ctx}: missing required 'file' or 'name'")
            if fname == pack_name:
                matches.append(_parse_manifest_entry(row, context=f"{ctx} ({pack_name!r})"))

    if "sha256" in manifest or "pack_sha256" in manifest:
        has_section = True
        matches.append(_parse_manifest_entry(manifest, context="manifest"))

    if not has_section:
        raise ValueError("manifest JSON must contain 'files', 'packs', or top-level 'sha256'")
    if len(matches) > 1:
        raise ValueError(f"duplicate manifest entries matching pack {pack_name!r}")
    if not matches:
        raise ValueError(f"pack {pack_name!r} not found in manifest")
    return matches[0]
