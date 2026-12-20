"""Schema validation, SHA-256 pack verification, and structured records for `erallm-eval`."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from erallm_eval._io import (
    SUPPORTED_TASKS,
    extract_manifest_expectation,
    load_json_object,
    load_jsonl,
    loads_strict_json,
    parse_hex_digest,
    parse_jsonl_text,
    reject_nonfinite,
    select_nonblank_prompt_text,
    sha256_file,
)
from erallm_eval.protocol import Subject
from erallm_eval.stats import PairedDelta
from erallm_format import open_checkpoint

PROMPT_MODES = frozenset({"ids", "rendered"})
SERVER_PROFILES = ("erallm", "llama-server", "tabbyapi")
RUN_RECORD_SCHEMA_VERSION = 1
SCORE_SUMMARY_SCHEMA_VERSION = 1
U32_MAX = (1 << 32) - 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MMLU_LETTERS = tuple("ABCDEFGHIJ")
_GSM8K_GOLD_RE = re.compile(
    r"^(?:[+-]?\s*\$?|\$\s*[+-]?)\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$"
    r"|^(?:[+-]?\s*\$?|\$\s*[+-]?)\s*\.\d+$"
)

__all__ = [
    "PROMPT_MODES",
    "RUN_RECORD_SCHEMA_VERSION",
    "SCORE_SUMMARY_SCHEMA_VERSION",
    "SERVER_PROFILES",
    "SUPPORTED_TASKS",
    "U32_MAX",
    "ComparisonRecord",
    "EvidenceBundle",
    "PackManifest",
    "RunRecord",
    "ScoreSummary",
    "compute_run_fingerprint",
    "infer_pack_task",
    "inspect_checkpoint_manifest",
    "load_json_object",
    "load_jsonl",
    "load_verified_pack",
    "loads_strict_json",
    "mmlu_valid_choices",
    "normalize_mmlu_gold",
    "parse_gsm8k_gold",
    "reject_nonfinite",
    "select_nonblank_prompt_text",
    "sha256_file",
    "validate_prompt_ids",
    "verify_pack",
]


def validate_prompt_ids(raw: Any, *, context: str) -> list[int]:
    """Validate that `prompt_ids` is a non-empty list of non-negative u32 token IDs."""
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"{context}: prompt_ids must be a non-empty list of integers")
    out: list[int] = []
    for idx, tok in enumerate(raw):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"{context}: prompt_ids[{idx}] must be an integer, got {tok!r}")
        if tok < 0 or tok > U32_MAX:
            raise ValueError(
                f"{context}: prompt_ids[{idx}] out of u32 range [0, {U32_MAX}], got {tok}"
            )
        out.append(tok)
    return out


def parse_gsm8k_gold(raw: Any, *, context: str) -> float:
    """Validate and parse a finite numeric GSM8K gold target."""
    if isinstance(raw, bool):
        raise ValueError(f"{context}: gsm8k gold must be numeric, got {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        trimmed = raw.strip()
        if not trimmed:
            raise ValueError(f"{context}: gsm8k gold must be non-empty")
        if not _GSM8K_GOLD_RE.match(trimmed):
            raise ValueError(f"{context}: invalid gsm8k gold {raw!r}")
        cleaned = re.sub(r"\s+", "", trimmed.replace(",", "").replace("$", ""))
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"{context}: invalid gsm8k gold {raw!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"{context}: gsm8k gold must be finite, got {raw!r}")
        val = float(dec)
    else:
        raise ValueError(f"{context}: gsm8k gold must be str or number, got {type(raw).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{context}: gsm8k gold must be finite, got {raw!r}")
    return 0.0 if val == 0.0 else val


def mmlu_valid_choices(item: Mapping[str, Any], *, context: str) -> tuple[str, ...]:
    """Derive the gold-independent valid MMLU choice alphabet from item schema."""
    raw_num = item.get("num_choices")
    declared_n: int | None = None
    if "num_choices" in item and raw_num is not None:
        if (
            isinstance(raw_num, bool)
            or not isinstance(raw_num, int)
            or raw_num < 2
            or raw_num > len(_MMLU_LETTERS)
        ):
            raise ValueError(
                f"{context}: mmlu num_choices must be an int in 2..{len(_MMLU_LETTERS)}, "
                f"got {raw_num!r}"
            )
        declared_n = raw_num

    choices = item.get("choices")
    if choices is not None:
        if (
            not isinstance(choices, list)
            or len(choices) < 2
            or len(choices) > len(_MMLU_LETTERS)
            or not all(isinstance(c, str) for c in choices)
        ):
            raise ValueError(
                f"{context}: mmlu choices must be a list of 2..{len(_MMLU_LETTERS)} strings"
            )
        if declared_n is not None and len(choices) != declared_n:
            raise ValueError(
                f"{context}: mmlu num_choices ({declared_n}) conflicts with "
                f"len(choices) ({len(choices)})"
            )
        return _MMLU_LETTERS[: len(choices)]

    if declared_n is not None:
        return _MMLU_LETTERS[:declared_n]
    return ("A", "B", "C", "D")


def normalize_mmlu_gold(
    item: Mapping[str, Any],
    *,
    context: str,
) -> tuple[str, tuple[str, ...]]:
    """Validate and normalize an MMLU gold answer against the gold-independent alphabet."""
    valid = mmlu_valid_choices(item, context=context)

    raw_gold = item.get("gold") if "gold" in item else item.get("answer")
    if raw_gold is None or isinstance(raw_gold, bool):
        raise ValueError(f"{context}: mmlu item requires 'gold' or 'answer'")
    if isinstance(raw_gold, int):
        if raw_gold < 0 or raw_gold >= len(valid):
            raise ValueError(
                f"{context}: mmlu integer answer {raw_gold} out of range 0..{len(valid) - 1}"
            )
        return valid[raw_gold], valid
    if isinstance(raw_gold, str):
        letter = raw_gold.strip().upper()
        if len(letter) == 1 and letter in valid:
            return letter, valid
    raise ValueError(f"{context}: invalid mmlu answer {raw_gold!r} (valid={list(valid)})")


def _infer_row_task(sample: Mapping[str, Any]) -> str:
    if sample.get("instruction_id_list") is not None and sample.get("kwargs") is not None:
        return "ifeval"
    if (
        sample.get("choices") is not None
        or sample.get("num_choices") is not None
        or sample.get("answer") is not None
    ):
        return "mmlu"
    if sample.get("gold") is not None:
        gold = sample["gold"]
        if isinstance(gold, str) and gold.strip().upper() in _MMLU_LETTERS:
            return "mmlu"
        return "gsm8k"
    raise ValueError(
        "unable to infer pack task from schema; pass --task {gsm8k,ifeval,mmlu} explicitly"
    )


def infer_pack_task(items: list[dict[str, Any]]) -> str:
    """Infer task type (`gsm8k`, `ifeval`, `mmlu`) from pack row schema."""
    if not items:
        raise ValueError("cannot infer task from empty pack")
    inferred = {_infer_row_task(row) for row in items}
    if len(inferred) != 1:
        tasks = ", ".join(sorted(inferred))
        raise ValueError(
            f"ambiguous pack task across rows ({tasks}); pass --task {{gsm8k,ifeval,mmlu}} explicitly"
        )
    return next(iter(inferred))


def _validate_ifeval_item(item: Mapping[str, Any], *, context: str) -> None:
    key = item.get("key")
    if (
        isinstance(key, bool)
        or not isinstance(key, (int, str))
        or (isinstance(key, str) and not key.strip())
    ):
        raise ValueError(f"{context}: ifeval item requires int or non-empty str 'key'")
    prompt = item.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{context}: ifeval item requires non-empty str 'prompt'")
    inst_ids = item.get("instruction_id_list")
    if (
        not isinstance(inst_ids, list)
        or not inst_ids
        or not all(isinstance(x, str) and x.strip() for x in inst_ids)
    ):
        raise ValueError(
            f"{context}: ifeval item requires non-empty list[str] 'instruction_id_list'"
        )
    kwargs = item.get("kwargs")
    if not isinstance(kwargs, list) or len(kwargs) != len(inst_ids):
        raise ValueError(
            f"{context}: ifeval 'kwargs' must be a list matching len(instruction_id_list)"
        )
    for idx, kw in enumerate(kwargs):
        if kw is not None and not isinstance(kw, dict):
            raise ValueError(f"{context}: ifeval kwargs[{idx}] must be dict or null")


@dataclass(frozen=True)
class PackManifest:
    """Validated metadata and integrity digest for a benchmark JSONL pack."""

    pack_path: str
    task: str
    item_count: int
    sha256: str
    has_prompt_ids: bool
    has_rendered: bool
    min_prompt_tokens: int | None
    max_prompt_tokens: int | None
    manifest_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_path": self.pack_path,
            "task": self.task,
            "item_count": self.item_count,
            "sha256": self.sha256,
            "has_prompt_ids": self.has_prompt_ids,
            "has_rendered": self.has_rendered,
            "min_prompt_tokens": self.min_prompt_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "manifest_verified": self.manifest_verified,
        }


def _normalize_float(val: float) -> float:
    f = float(val)
    return 0.0 if f == 0.0 else f


def compute_run_fingerprint(
    *,
    schema_version: int,
    pack_sha256: str,
    model: str,
    server_profile: str,
    prompt_mode: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    stop: Sequence[str],
) -> str:
    """Compute canonical SHA-256 hex digest binding pack, model, profile, and decoding."""
    payload = {
        "schema_version": schema_version,
        "pack_sha256": pack_sha256.lower(),
        "model": model,
        "server_profile": server_profile,
        "prompt_mode": prompt_mode,
        "max_tokens": max_tokens,
        "temperature": _normalize_float(temperature),
        "top_p": _normalize_float(top_p),
        "seed": seed,
        "stop": list(stop),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RunRecord:
    """Single item completion record emitted to resume-safe JSONL."""

    id: str
    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    max_tokens: int | None
    wall_s: float | None
    index: int | None = None
    request_id: str | None = None
    timings: dict[str, Any] | None = None
    prompt_mode: str | None = None
    server_profile: str | None = None
    model: str | None = None
    seed: int | None = None
    temperature: float | None = None
    schema_version: int = RUN_RECORD_SCHEMA_VERSION
    pack_sha256: str | None = None
    top_p: float | None = None
    stop: tuple[str, ...] | None = None
    run_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "text": self.text,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "max_tokens": self.max_tokens,
            "wall_s": self.wall_s,
        }
        optional: tuple[tuple[str, Any], ...] = (
            ("index", self.index),
            ("request_id", self.request_id),
            ("timings", self.timings),
            ("pack_sha256", self.pack_sha256),
            ("prompt_mode", self.prompt_mode),
            ("server_profile", self.server_profile),
            ("model", self.model),
            ("seed", self.seed),
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("stop", list(self.stop) if self.stop is not None else None),
            ("run_fingerprint", self.run_fingerprint),
        )
        for key, val in optional:
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True)
class ScoreSummary:
    """Structured task grading summary and per-item binary vectors for paired comparison."""

    task: str
    subject_id: str
    n: int
    metrics: dict[str, float]
    diagnostics: dict[str, int | float | None]
    per_item: dict[str, list[int]]
    item_ids: list[str]
    grader_versions: dict[str, str] = field(default_factory=dict)
    pack_sha256: str | None = None
    pack_name: str | None = None
    run_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCORE_SUMMARY_SCHEMA_VERSION,
            "task": self.task,
            "subject_id": self.subject_id,
            "n": self.n,
            "metrics": self.metrics,
            "diagnostics": self.diagnostics,
            "per_item": self.per_item,
            "item_ids": self.item_ids,
            "grader_versions": self.grader_versions,
        }
        if self.pack_sha256 is not None:
            out["pack_sha256"] = self.pack_sha256
        if self.pack_name is not None:
            out["pack_name"] = self.pack_name
        if self.run_fingerprint is not None:
            out["run_fingerprint"] = self.run_fingerprint
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ScoreSummary:
        sv = raw.get("schema_version")
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCORE_SUMMARY_SCHEMA_VERSION:
            raise ValueError(
                f"ScoreSummary requires exact schema_version == {SCORE_SUMMARY_SCHEMA_VERSION}, "
                f"got {sv!r}"
            )
        task = raw.get("task")
        subject_id = raw.get("subject_id")
        n = raw.get("n")
        metrics = raw.get("metrics")
        diagnostics = raw.get("diagnostics")
        per_item = raw.get("per_item")
        item_ids = raw.get("item_ids")
        grader_versions = raw.get("grader_versions", {})
        if not isinstance(task, str) or task not in SUPPORTED_TASKS:
            raise ValueError(f"invalid ScoreSummary task: {task!r}")
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("ScoreSummary requires non-empty string 'subject_id'")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"ScoreSummary requires positive int 'n', got {n!r}")
        if not isinstance(metrics, Mapping) or not isinstance(diagnostics, Mapping):
            raise ValueError("ScoreSummary requires 'metrics' and 'diagnostics' mappings")
        if not isinstance(per_item, Mapping) or not isinstance(item_ids, list):
            raise ValueError("ScoreSummary requires 'per_item' mapping and 'item_ids' list")
        if not isinstance(grader_versions, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in grader_versions.items()
        ):
            raise ValueError("ScoreSummary 'grader_versions' must be a str->str mapping")
        if len(item_ids) != n or not all(isinstance(x, str) and x.strip() for x in item_ids):
            raise ValueError("ScoreSummary 'item_ids' must be a list of n non-empty strings")

        pack_sha256: str | None = None
        if "pack_sha256" in raw:
            pack_sha256 = parse_hex_digest(
                raw["pack_sha256"], field_name="pack_sha256", context="ScoreSummary"
            )
        pack_name: str | None = None
        if "pack_name" in raw:
            raw_pn = raw["pack_name"]
            if not isinstance(raw_pn, str) or not raw_pn.strip():
                raise ValueError(
                    f"ScoreSummary 'pack_name' must be a non-empty string, got {raw_pn!r}"
                )
            pack_name = raw_pn
        run_fingerprint: str | None = None
        if "run_fingerprint" in raw:
            run_fingerprint = parse_hex_digest(
                raw["run_fingerprint"], field_name="run_fingerprint", context="ScoreSummary"
            )

        parsed_metrics: dict[str, float] = {}
        for k, v in metrics.items():
            if (
                not isinstance(k, str)
                or not k.strip()
                or isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
            ):
                raise ValueError(f"ScoreSummary metrics[{k!r}] must be a finite number, got {v!r}")
            parsed_metrics[k] = float(v)

        parsed_per_item: dict[str, list[int]] = {}
        for k, v in per_item.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, list) or len(v) != n:
                raise ValueError(f"ScoreSummary per_item[{k!r}] must have length {n}")
            bin_vals: list[int] = []
            for idx, x in enumerate(v):
                if isinstance(x, bool):
                    bin_vals.append(int(x))
                elif isinstance(x, int) and x in (0, 1):
                    bin_vals.append(x)
                else:
                    raise ValueError(
                        f"ScoreSummary per_item[{k!r}][{idx}] must be binary "
                        f"(bool or exact int 0/1), got {x!r}"
                    )
            parsed_per_item[k] = bin_vals
        return cls(
            task=task,
            subject_id=subject_id,
            n=n,
            metrics=parsed_metrics,
            diagnostics=dict(diagnostics),
            per_item=parsed_per_item,
            item_ids=list(item_ids),
            grader_versions=dict(grader_versions),
            pack_sha256=pack_sha256,
            pack_name=pack_name,
            run_fingerprint=run_fingerprint,
        )


@dataclass(frozen=True)
class ComparisonRecord:
    """Paired statistical comparison between two scored subjects."""

    task: str
    candidate_id: str
    reference_id: str
    n_boot: int
    seed: int
    comparisons: list[PairedDelta]
    pack_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": 1,
            "task": self.task,
            "candidate_id": self.candidate_id,
            "reference_id": self.reference_id,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "comparisons": [c.to_dict() for c in self.comparisons],
        }
        if self.pack_sha256 is not None:
            out["pack_sha256"] = self.pack_sha256
        return out


@dataclass(frozen=True)
class EvidenceBundle:
    """Immutable protocol run record tying Subject, pack SHA-256, decoding, and scores."""

    schema_version: int
    protocol_id: str
    subject: Subject
    pack_sha256: str
    prompt_mode: str
    server_profile: str
    max_tokens: int
    seed: int
    temperature: float
    summary: ScoreSummary
    manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "subject": {
                "id": self.subject.id,
                "runtime": self.subject.runtime,
                "is_baseline": self.subject.is_baseline,
            },
            "pack_sha256": self.pack_sha256,
            "prompt_mode": self.prompt_mode,
            "server_profile": self.server_profile,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "temperature": self.temperature,
            "manifest_sha256": self.manifest_sha256,
            "summary": self.summary.to_dict(),
        }


def inspect_checkpoint_manifest(
    checkpoint_or_manifest: Path,
    *,
    include_shard_digests: bool = False,
) -> dict[str, Any]:
    """Read and fail-closed validate an EraLLM Checkpoint Manifest via `erallm_format`."""
    if checkpoint_or_manifest.is_symlink():
        raise ValueError(f"checkpoint path must not be a symlink: {checkpoint_or_manifest}")
    if checkpoint_or_manifest.is_dir():
        directory = checkpoint_or_manifest
        manifest_path = directory / "manifest.json"
    else:
        if checkpoint_or_manifest.name != "manifest.json":
            raise ValueError(
                "checkpoint manifest file must be named 'manifest.json', "
                f"got {checkpoint_or_manifest.name!r}"
            )
        manifest_path = checkpoint_or_manifest
        directory = manifest_path.parent
    manifest = open_checkpoint(directory)
    out: dict[str, Any] = {
        "manifest_sha256": sha256_file(manifest_path),
        "format": manifest.format,
        "format_version": manifest.format_version,
        "architecture": manifest.architecture.id,
        "tensor_count": len(manifest.tensors),
    }
    if include_shard_digests:
        shards: set[str] = set()
        for spec in manifest.tensors.values():
            if spec.shard is not None:
                shards.add(spec.shard)
            if spec.groups is not None:
                for grp in spec.groups:
                    shards.add(grp.shard)
        for aux in manifest.aux_containers.values():
            shards.add(aux.file)
        shard_digests = {rel: sha256_file(directory / rel) for rel in sorted(shards)}
        payload_lines = "".join(f"{rel}:{dig}\n" for rel, dig in shard_digests.items())
        out["shard_digests"] = shard_digests
        out["payload_sha256"] = hashlib.sha256(payload_lines.encode("utf-8")).hexdigest()
    return out


def load_verified_pack(
    pack_path: Path,
    *,
    task: str | None = None,
    manifest_path: Path | None = None,
    expected_sha256: str | None = None,
    require_prompt_ids: bool = False,
) -> tuple[PackManifest, list[dict[str, Any]]]:
    """Read, hash, and validate a task pack once; return `(PackManifest, items)`."""
    if not pack_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {pack_path}")
    raw_bytes = pack_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    items = parse_jsonl_text(raw_bytes.decode("utf-8"), source_name=pack_path.name)
    if not items:
        raise ValueError(f"{pack_path.name}: pack is empty")

    resolved_task = task.strip().lower() if task is not None else infer_pack_task(items)
    if resolved_task not in SUPPORTED_TASKS:
        raise ValueError(
            f"unsupported task {resolved_task!r}; expected one of {sorted(SUPPORTED_TASKS)}"
        )

    seen_ids: set[str] = set()
    prompt_lengths: list[int] = []
    all_have_ids = True
    all_have_rendered = True

    for idx, item in enumerate(items, 1):
        ctx = f"{pack_path.name}:{idx}"
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"{ctx}: item requires non-empty string 'id'")
        if item_id in seen_ids:
            raise ValueError(f"{ctx}: duplicate item id {item_id!r}")
        seen_ids.add(item_id)

        has_ids = "prompt_ids" in item and item["prompt_ids"] is not None
        if has_ids:
            pids = validate_prompt_ids(item["prompt_ids"], context=ctx)
            prompt_lengths.append(len(pids))
        else:
            all_have_ids = False
            if require_prompt_ids:
                raise ValueError(f"{ctx}: missing required 'prompt_ids'")

        chosen_text, from_rendered = select_nonblank_prompt_text(item)
        if not from_rendered:
            all_have_rendered = False
        if chosen_text is None and not has_ids:
            raise ValueError(
                f"{ctx}: item requires 'prompt_ids', non-empty 'rendered', or 'prompt'"
            )

        if resolved_task == "gsm8k":
            if "gold" not in item:
                raise ValueError(f"{ctx}: gsm8k item missing required field 'gold'")
            parse_gsm8k_gold(item["gold"], context=ctx)
        elif resolved_task == "ifeval":
            _validate_ifeval_item(item, context=ctx)
        elif resolved_task == "mmlu":
            normalize_mmlu_gold(item, context=ctx)

    manifest_verified = False

    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if not _SHA256_RE.match(exp):
            raise ValueError(
                f"expected_sha256 must be 64 lowercase hex chars, got {expected_sha256!r}"
            )
        if actual_sha != exp:
            raise ValueError(
                f"{pack_path.name}: SHA-256 mismatch (expected {exp}, got {actual_sha})"
            )
        manifest_verified = True

    if manifest_path is not None:
        man_obj = load_json_object(manifest_path, label="pack manifest")
        exp_sha, exp_count, exp_task = extract_manifest_expectation(man_obj, pack_path)
        if actual_sha != exp_sha:
            raise ValueError(
                f"{pack_path.name}: manifest SHA-256 mismatch "
                f"(expected {exp_sha}, got {actual_sha})"
            )
        if exp_count is not None and len(items) != exp_count:
            raise ValueError(
                f"{pack_path.name}: manifest item count mismatch "
                f"(expected {exp_count}, got {len(items)})"
            )
        if exp_task is not None and exp_task != resolved_task:
            raise ValueError(
                f"{pack_path.name}: manifest task mismatch "
                f"(expected {exp_task!r}, got {resolved_task!r})"
            )
        manifest_verified = True

    manifest = PackManifest(
        pack_path=str(pack_path),
        task=resolved_task,
        item_count=len(items),
        sha256=actual_sha,
        has_prompt_ids=all_have_ids,
        has_rendered=all_have_rendered,
        min_prompt_tokens=min(prompt_lengths) if prompt_lengths else None,
        max_prompt_tokens=max(prompt_lengths) if prompt_lengths else None,
        manifest_verified=manifest_verified,
    )
    return manifest, items


def verify_pack(
    pack_path: Path,
    *,
    task: str | None = None,
    manifest_path: Path | None = None,
    expected_sha256: str | None = None,
    require_prompt_ids: bool = False,
) -> PackManifest:
    """Validate task pack JSONL schema, required fields, unique IDs, and SHA-256 manifest."""
    manifest, _ = load_verified_pack(
        pack_path,
        task=task,
        manifest_path=manifest_path,
        expected_sha256=expected_sha256,
        require_prompt_ids=require_prompt_ids,
    )
    return manifest
