"""OpenAI-compatible `/v1/completions` benchmark runner for `erallm-eval`."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from erallm_eval._records import (
    accumulate_record_metrics,
    optional_nonneg_int,
    validate_run_record,
)
from erallm_eval.schema import (
    PROMPT_MODES,
    RUN_RECORD_SCHEMA_VERSION,
    SERVER_PROFILES,
    RunRecord,
    compute_run_fingerprint,
    load_jsonl,
    load_verified_pack,
    loads_strict_json,
    select_nonblank_prompt_text,
    validate_prompt_ids,
)

ServerProfile = Literal["erallm", "llama-server", "tabbyapi"]
PromptMode = Literal["ids", "rendered"]
DEFAULT_TOP_P = 1.0


@dataclass(frozen=True)
class RunConfig:
    """Configuration for executing a benchmark pack against `/v1/completions`."""

    base_url: str
    server_profile: ServerProfile = "erallm"
    prompt_mode: PromptMode = "ids"
    model: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 20261207
    timeout_s: float = 180.0
    stop: tuple[str, ...] = ()
    api_key: str | None = None
    replay_check: int = 0
    limit: int | None = None

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must be non-empty")
        if self.server_profile not in SERVER_PROFILES:
            raise ValueError(
                f"unsupported server_profile {self.server_profile!r}; "
                f"expected one of {list(SERVER_PROFILES)}"
            )
        if self.prompt_mode not in PROMPT_MODES:
            raise ValueError(
                f"unsupported prompt_mode {self.prompt_mode!r}; expected 'ids' or 'rendered'"
            )
        if isinstance(self.max_tokens, bool) or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens!r}")
        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature):
            raise ValueError(f"temperature must be finite, got {self.temperature!r}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if (
            isinstance(self.timeout_s, bool)
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s!r}")
        if isinstance(self.replay_check, bool) or self.replay_check < 0:
            raise ValueError(f"replay_check must be >= 0, got {self.replay_check!r}")
        if self.limit is not None and (isinstance(self.limit, bool) or self.limit < 1):
            raise ValueError(f"limit must be >= 1 when set, got {self.limit!r}")


@dataclass(frozen=True)
class ReplayMismatch:
    """Single item determinism mismatch detected during `--replay-check`."""

    item_id: str
    field: str
    expected: Any
    observed: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.item_id,
            "field": self.field,
            "expected": self.expected,
            "observed": self.observed,
        }


@dataclass(frozen=True)
class ReplayCheckSummary:
    """Aggregate result of `--replay-check N` determinism verification."""

    checked: int
    passed: bool
    mismatches: list[ReplayMismatch] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "passed": self.passed,
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


@dataclass(frozen=True)
class RunSummary:
    """Execution metadata and throughput/truncation report for a benchmark run."""

    pack_path: str
    pack_sha256: str
    task: str
    output_path: str
    base_url: str
    server_profile: str
    prompt_mode: str
    model: str
    max_tokens: int
    temperature: float
    seed: int
    total_items: int
    completed_items: int
    new_items: int
    resumed_items: int
    total_wall_s: float | None
    total_completion_tokens: int | None
    effective_tok_s: float | None
    trunc_cnt: int | None
    trunc_unknown_cnt: int
    replay_check: ReplayCheckSummary | None = None
    run_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "run_fingerprint": self.run_fingerprint,
            "pack_path": self.pack_path,
            "pack_sha256": self.pack_sha256,
            "task": self.task,
            "output_path": self.output_path,
            "base_url": self.base_url,
            "server_profile": self.server_profile,
            "prompt_mode": self.prompt_mode,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "new_items": self.new_items,
            "resumed_items": self.resumed_items,
            "total_wall_s": self.total_wall_s,
            "total_completion_tokens": self.total_completion_tokens,
            "effective_tok_s": self.effective_tok_s,
            "trunc_cnt": self.trunc_cnt,
            "trunc_unknown_cnt": self.trunc_unknown_cnt,
            "replay_check": self.replay_check.to_dict() if self.replay_check else None,
        }


def _http_json(
    base_url: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
    api_key: str | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    url = base_url.rstrip("/") + path
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, allow_nan=False).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_bytes = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code} on {path}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"network error on {url}: {exc.reason}") from exc

    parsed = loads_strict_json(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError(f"expected JSON object from {path}, got {type(parsed).__name__}")
    return parsed, resp_headers


def discover_model_id(base_url: str, *, timeout_s: float = 30.0, api_key: str | None = None) -> str:
    """Resolve default served model ID via `GET /v1/models`."""
    payload, _ = _http_json(base_url, "/v1/models", timeout_s=timeout_s, api_key=api_key)
    data = payload.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        model_id = data[0].get("id")
        if isinstance(model_id, str) and model_id.strip():
            return model_id.strip()
    raise RuntimeError("GET /v1/models did not return a non-empty data[0].id; pass --model")


def build_completion_payload(
    *,
    profile: ServerProfile,
    model: str,
    prompt: list[int] | str,
    max_tokens: int,
    temperature: float,
    seed: int,
    stop: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Construct a profile-appropriate deterministic `/v1/completions` request body."""
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": DEFAULT_TOP_P,
        "seed": seed,
        "stream": False,
    }
    if stop:
        payload["stop"] = list(stop)

    if profile == "erallm":
        payload["top_k"] = 0
        payload["min_p"] = 0.0
    elif profile == "llama-server":
        payload["top_k"] = 0
        payload["min_p"] = 0.0
        payload["cache_prompt"] = False
    elif profile == "tabbyapi":
        # Strict OpenAI field set to avoid version-dependent unknown-field HTTP 400s.
        pass
    else:
        raise ValueError(f"unsupported server_profile: {profile!r}")
    return payload


def _extract_prompt(item: Mapping[str, Any], prompt_mode: PromptMode, ctx: str) -> list[int] | str:
    if prompt_mode == "ids":
        if "prompt_ids" not in item or item["prompt_ids"] is None:
            raise ValueError(
                f"{ctx}: missing 'prompt_ids' while prompt_mode='ids' "
                "(pass --prompt-mode rendered explicitly if token IDs are unavailable)"
            )
        return validate_prompt_ids(item["prompt_ids"], context=ctx)
    chosen_text, _ = select_nonblank_prompt_text(item)
    if chosen_text is not None:
        return chosen_text
    raise ValueError(f"{ctx}: missing 'rendered' or 'prompt' text while prompt_mode='rendered'")


def _query_one_item(
    item: Mapping[str, Any],
    *,
    config: RunConfig,
    model: str,
    pack_sha256: str,
    run_fingerprint: str,
    ctx: str,
) -> RunRecord:
    prompt = _extract_prompt(item, config.prompt_mode, ctx)
    payload = build_completion_payload(
        profile=config.server_profile,
        model=model,
        prompt=prompt,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        seed=config.seed,
        stop=config.stop,
    )

    t0 = time.perf_counter()
    try:
        resp, headers = _http_json(
            config.base_url,
            "/v1/completions",
            body=payload,
            timeout_s=config.timeout_s,
            api_key=config.api_key,
        )
    except RuntimeError as exc:
        if config.prompt_mode == "ids":
            raise RuntimeError(
                f"{ctx}: /v1/completions failed with prompt_mode='ids' "
                f"(profile={config.server_profile}; failing closed without downgrading to text): "
                f"{exc}"
            ) from exc
        raise
    wall_s = round(time.perf_counter() - t0, 4)

    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"{ctx}: malformed /v1/completions response (missing choices[0])")
    choice = choices[0]
    text = choice.get("text")
    if not isinstance(text, str):
        raise RuntimeError(f"{ctx}: malformed choices[0].text (expected str)")
    raw_fr = choice.get("finish_reason")
    finish_reason = raw_fr if isinstance(raw_fr, str) and raw_fr.strip() else None

    usage = resp.get("usage")
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    if isinstance(usage, Mapping):
        prompt_tokens = optional_nonneg_int(usage.get("prompt_tokens"))
        completion_tokens = optional_nonneg_int(usage.get("completion_tokens"))

    if config.prompt_mode == "ids":
        expected_len = len(prompt)
        if prompt_tokens is None:
            raw_pt = usage.get("prompt_tokens") if isinstance(usage, Mapping) else None
            raise RuntimeError(
                f"{ctx}: missing or invalid usage.prompt_tokens={raw_pt!r} while "
                f"prompt_mode='ids' (expected exact integer {expected_len}, failing closed)"
            )
        if prompt_tokens != expected_len:
            raise RuntimeError(
                f"{ctx}: prompt_tokens parity mismatch "
                f"(sent {expected_len} prompt_ids, server reported prompt_tokens={prompt_tokens})"
            )

    raw_timings = resp.get("timings")
    timings = dict(raw_timings) if isinstance(raw_timings, Mapping) else None
    req_id = headers.get("x-request-id") or (
        resp.get("id") if isinstance(resp.get("id"), str) else None
    )
    raw_idx = item.get("index")
    item_index = raw_idx if not isinstance(raw_idx, bool) and isinstance(raw_idx, int) else None
    norm_temp = 0.0 if float(config.temperature) == 0.0 else float(config.temperature)

    return RunRecord(
        id=str(item["id"]),
        index=item_index,
        text=text,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_tokens=config.max_tokens,
        wall_s=wall_s,
        request_id=req_id,
        timings=timings,
        prompt_mode=config.prompt_mode,
        server_profile=config.server_profile,
        model=model,
        seed=config.seed,
        temperature=norm_temp,
        schema_version=RUN_RECORD_SCHEMA_VERSION,
        pack_sha256=pack_sha256,
        top_p=DEFAULT_TOP_P,
        stop=config.stop,
        run_fingerprint=run_fingerprint,
    )


def _load_existing_records(output_path: Path) -> tuple[dict[str, dict[str, Any]], str | None]:
    if not output_path.exists():
        return {}, None
    rows = load_jsonl(output_path)
    out: dict[str, dict[str, Any]] = {}
    file_fp: str | None = None
    for idx, row in enumerate(rows, 1):
        ctx = f"{output_path.name}:{idx}"
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"{ctx}: existing record missing 'id'")
        if item_id in out:
            raise ValueError(f"{ctx}: duplicate id {item_id!r} in output JSONL")
        rec_fp = validate_run_record(row, ctx)
        if file_fp is None:
            file_fp = rec_fp
        elif rec_fp != file_fp:
            raise ValueError(
                f"{ctx}: inconsistent run_fingerprint across existing JSONL records "
                f"({rec_fp} != {file_fp})"
            )
        out[item_id] = row
    return out, file_fp


def _check_resume_compatibility(
    existing: Mapping[str, Mapping[str, Any]],
    *,
    pack_sha256: str,
    config: RunConfig,
    all_items_by_id: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Fail closed if existing records belong to a different pack/profile/decoding config."""
    sample = next(iter(existing.values()))
    norm_temp = 0.0 if float(config.temperature) == 0.0 else float(config.temperature)
    sample_temp = 0.0 if float(sample["temperature"]) == 0.0 else float(sample["temperature"])
    sample_top_p = 0.0 if float(sample["top_p"]) == 0.0 else float(sample["top_p"])
    checks: tuple[tuple[str, Any, Any], ...] = (
        ("pack_sha256", sample["pack_sha256"], pack_sha256),
        ("server_profile", sample["server_profile"], config.server_profile),
        ("prompt_mode", sample["prompt_mode"], config.prompt_mode),
        ("max_tokens", sample["max_tokens"], config.max_tokens),
        ("temperature", sample_temp, norm_temp),
        ("top_p", sample_top_p, DEFAULT_TOP_P),
        ("seed", sample["seed"], config.seed),
        ("stop", sample["stop"], list(config.stop)),
    )
    mismatches = [
        f"{field} (existing={old!r}, requested={new!r})" for field, old, new in checks if old != new
    ]
    if mismatches:
        raise ValueError(
            f"{output_path.name}: cannot resume due to run fingerprint mismatch: "
            + "; ".join(mismatches)
        )
    for item_id, rec in existing.items():
        pack_item = all_items_by_id.get(item_id)
        if pack_item is None:
            raise ValueError(
                f"{output_path.name}: existing record id {item_id!r} not present in pack"
            )
        if config.prompt_mode == "ids":
            expected_len = len(pack_item["prompt_ids"])
            if rec["prompt_tokens"] != expected_len:
                raise ValueError(
                    f"{output_path.name}: existing record {item_id!r} prompt_tokens="
                    f"{rec['prompt_tokens']!r} does not match pack prompt_ids length {expected_len}"
                )


def _file_needs_leading_newline(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


def run_benchmark(
    pack_path: Path,
    output_path: Path,
    config: RunConfig,
    *,
    task: str | None = None,
    manifest_path: Path | None = None,
    expected_sha256: str | None = None,
) -> RunSummary:
    """Execute a benchmark pack over `/v1/completions` with resume and optional replay check."""
    config.validate()
    pack_manifest, all_items = load_verified_pack(
        pack_path,
        task=task,
        manifest_path=manifest_path,
        expected_sha256=expected_sha256,
        require_prompt_ids=(config.prompt_mode == "ids"),
    )
    all_items_by_id = {str(item["id"]): item for item in all_items}
    target_items = all_items[: config.limit] if config.limit is not None else all_items

    # Validate prompt payloads upfront before sending any network traffic.
    for idx, item in enumerate(target_items, 1):
        _extract_prompt(item, config.prompt_mode, f"{pack_path.name}:{idx}")

    existing, existing_fp = _load_existing_records(output_path)
    if existing:
        _check_resume_compatibility(
            existing,
            pack_sha256=pack_manifest.sha256,
            config=config,
            all_items_by_id=all_items_by_id,
            output_path=output_path,
        )

    pending = [
        (idx, item) for idx, item in enumerate(target_items, 1) if str(item["id"]) not in existing
    ]
    resumed_items = len(target_items) - len(pending)

    need_network = bool(pending) or config.replay_check > 0
    if config.model is not None and config.model.strip():
        resolved_model = config.model.strip()
    elif need_network:
        resolved_model = discover_model_id(
            config.base_url,
            timeout_s=min(config.timeout_s, 30.0),
            api_key=config.api_key,
        )
    else:
        first_existing = next(iter(existing.values()))
        resolved_model = str(first_existing["model"])

    run_fingerprint = compute_run_fingerprint(
        schema_version=RUN_RECORD_SCHEMA_VERSION,
        pack_sha256=pack_manifest.sha256,
        model=resolved_model,
        server_profile=config.server_profile,
        prompt_mode=config.prompt_mode,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=DEFAULT_TOP_P,
        seed=config.seed,
        stop=config.stop,
    )
    if existing and existing_fp != run_fingerprint:
        existing_model = next(iter(existing.values()))["model"]
        raise ValueError(
            f"{output_path.name}: cannot resume due to run fingerprint mismatch: "
            f"model (existing={existing_model!r}, requested={resolved_model!r})"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_items = 0
    if pending:
        needs_leading_nl = _file_needs_leading_newline(output_path)
        with output_path.open("a", encoding="utf-8") as fh:
            for idx, item in pending:
                rec = _query_one_item(
                    item,
                    config=config,
                    model=resolved_model,
                    pack_sha256=pack_manifest.sha256,
                    run_fingerprint=run_fingerprint,
                    ctx=f"{pack_path.name}:{idx}",
                )
                rec_dict = rec.to_dict()
                prefix = "\n" if needs_leading_nl else ""
                fh.write(prefix + json.dumps(rec_dict, ensure_ascii=False, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                needs_leading_nl = False
                existing[rec.id] = rec_dict
                new_items += 1

    replay_summary: ReplayCheckSummary | None = None
    if config.replay_check > 0:
        check_count = min(config.replay_check, len(target_items))
        mismatches: list[ReplayMismatch] = []
        for idx, item in enumerate(target_items[:check_count], 1):
            item_id = str(item["id"])
            baseline = existing[item_id]
            replay_rec = _query_one_item(
                item,
                config=config,
                model=resolved_model,
                pack_sha256=pack_manifest.sha256,
                run_fingerprint=run_fingerprint,
                ctx=f"replay:{pack_path.name}:{idx}",
            )
            for fld, obs in (
                ("text", replay_rec.text),
                ("finish_reason", replay_rec.finish_reason),
                ("completion_tokens", replay_rec.completion_tokens),
            ):
                exp = baseline.get(fld)
                if exp != obs:
                    mismatches.append(
                        ReplayMismatch(item_id=item_id, field=fld, expected=exp, observed=obs)
                    )
        replay_summary = ReplayCheckSummary(
            checked=check_count,
            passed=(len(mismatches) == 0),
            mismatches=mismatches,
        )

    ordered_records = [existing[str(item["id"])] for item in target_items]
    diag = accumulate_record_metrics(ordered_records, default_max_tokens=None)
    raw_total_wall = diag["total_wall_s"]
    raw_total_ctoks = diag["total_completion_tokens"]
    raw_eff_tok_s = diag["effective_tok_s"]
    raw_trunc_cnt = diag["trunc_cnt"]
    raw_trunc_unk = diag["trunc_unknown_cnt"]

    return RunSummary(
        pack_path=str(pack_path),
        pack_sha256=pack_manifest.sha256,
        task=pack_manifest.task,
        output_path=str(output_path),
        base_url=config.base_url,
        server_profile=config.server_profile,
        prompt_mode=config.prompt_mode,
        model=resolved_model,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        seed=config.seed,
        total_items=len(target_items),
        completed_items=len(ordered_records),
        new_items=new_items,
        resumed_items=resumed_items,
        total_wall_s=float(raw_total_wall) if raw_total_wall is not None else None,
        total_completion_tokens=int(raw_total_ctoks) if raw_total_ctoks is not None else None,
        effective_tok_s=float(raw_eff_tok_s) if raw_eff_tok_s is not None else None,
        trunc_cnt=int(raw_trunc_cnt) if raw_trunc_cnt is not None else None,
        trunc_unknown_cnt=int(raw_trunc_unk) if raw_trunc_unk is not None else 0,
        replay_check=replay_summary,
        run_fingerprint=run_fingerprint,
    )
