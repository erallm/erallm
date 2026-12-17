"""0-GPU CLI entry point for `erallm-eval`."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from erallm_eval import __version__ as PACKAGE_VERSION
from erallm_eval._io import parse_hex_digest
from erallm_eval.graders import grade_gsm8k, grade_ifeval, grade_mmlu
from erallm_eval.runner import RunConfig, run_benchmark
from erallm_eval.schema import (
    SERVER_PROFILES,
    SUPPORTED_TASKS,
    ComparisonRecord,
    ScoreSummary,
    load_json_object,
    load_verified_pack,
    loads_strict_json,
    verify_pack,
)
from erallm_eval.stats import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    compare_binary_metrics,
    paired_bootstrap_ratio,
)
from erallm_format import CHECKPOINT_FORMAT_ID


def _load_metric_series(path: Path, label: str) -> np.ndarray:
    raw = loads_strict_json(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "values" not in raw:
            raise ValueError(f"{label} JSON object must contain a 'values' list")
        seq = raw["values"]
    else:
        seq = raw
    if not isinstance(seq, list) or len(seq) == 0:
        raise ValueError(f"{label} must be a non-empty JSON list of finite numbers")
    vals: list[float] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label}[{idx}] must be a number, got {item!r}")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(f"{label}[{idx}] must be finite, got {item!r}")
        vals.append(f)
    return np.asarray(vals, dtype=np.float64)


def _emit_error(exc: Exception, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2, allow_nan=False))
    else:
        print(f"error: {exc}", file=sys.stderr)
    return 1


def _fmt_opt(val: int | float | None) -> str:
    return "N/A" if val is None else str(val)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="erallm-eval",
        description="EraLLM evaluation protocol, benchmark runner, graders, and statistics CLI",
    )
    ap.add_argument("--version", action="store_true", help="print package and format info")
    sub = ap.add_subparsers(dest="cmd", required=False)

    # 1. Existing backward-compatible paired-bootstrap-ratio subcommand.
    p_boot = sub.add_parser(
        "bootstrap",
        help="Compute paired block-bootstrap percentage delta and 95%% CI between two JSON series",
    )
    p_boot.add_argument(
        "--candidate",
        required=True,
        help="Path to JSON file containing a 1D list of numbers (or {'values': [...]})",
    )
    p_boot.add_argument(
        "--reference",
        required=True,
        help="Path to JSON file containing reference 1D list of numbers (or {'values': [...]})",
    )
    p_boot.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Number of bootstrap resamples (default: {DEFAULT_BOOTSTRAP_RESAMPLES})",
    )
    p_boot.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"RNG seed for deterministic bootstrap resampling (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    p_boot.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit bootstrap statistics as machine-readable JSON",
    )

    # 2. Pack schema and SHA-256 verification.
    p_verify = sub.add_parser(
        "verify-pack",
        help="Validate a JSONL task pack schema, unique IDs, and SHA-256 manifest",
    )
    p_verify.add_argument("--pack", required=True, help="Path to task pack JSONL file")
    p_verify.add_argument(
        "--task",
        choices=sorted(SUPPORTED_TASKS),
        default=None,
        help="Task schema to validate (auto-inferred if omitted)",
    )
    p_verify.add_argument(
        "--manifest",
        default=None,
        help="Optional JSON manifest file containing expected pack SHA-256",
    )
    p_verify.add_argument(
        "--sha256",
        default=None,
        help="Optional expected 64-char hex SHA-256 digest of the pack file",
    )
    p_verify.add_argument(
        "--require-prompt-ids",
        action="store_true",
        help="Fail if any item omits exact integer prompt_ids",
    )
    p_verify.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit verification report as JSON",
    )

    # 3. OpenAI-compatible /v1/completions runner.
    p_run = sub.add_parser(
        "run",
        help="Run a task pack against an OpenAI-compatible /v1/completions endpoint",
    )
    p_run.add_argument("--pack", required=True, help="Path to task pack JSONL file")
    p_run.add_argument("--output", required=True, help="Path to resume-safe output JSONL file")
    p_run.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of OpenAI-compatible server (default: http://127.0.0.1:8000)",
    )
    p_run.add_argument(
        "--server-profile",
        choices=list(SERVER_PROFILES),
        default="erallm",
        help="Server wire profile (default: erallm)",
    )
    p_run.add_argument(
        "--prompt-mode",
        choices=["ids", "rendered"],
        default="ids",
        help="Send exact token IDs (`ids`, fail-closed) or rendered prompt text (`rendered`)",
    )
    p_run.add_argument(
        "--task",
        choices=sorted(SUPPORTED_TASKS),
        default=None,
        help="Task schema to validate before running (auto-inferred if omitted)",
    )
    p_run.add_argument("--manifest", default=None, help="Optional SHA-256 pack manifest JSON")
    p_run.add_argument("--sha256", default=None, help="Optional expected pack SHA-256 hex digest")
    p_run.add_argument(
        "--model",
        default=None,
        help="Model identifier (auto-fetched from GET /v1/models when omitted)",
    )
    p_run.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum generated completion tokens per item (default: 1024)",
    )
    p_run.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for greedy determinism)",
    )
    p_run.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Explicit generation seed (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    p_run.add_argument(
        "--stop",
        action="append",
        default=[],
        help="Optional stop sequence (repeatable)",
    )
    p_run.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP timeout in seconds (default: 180.0)",
    )
    p_run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of pack items to execute",
    )
    p_run.add_argument(
        "--replay-check",
        type=int,
        default=0,
        help="Re-run first N items after completion and verify byte-identical determinism",
    )
    p_run.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer token (falls back to ERALLM_API_KEY environment variable)",
    )
    p_run.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit run summary as machine-readable JSON",
    )

    # 4. Task grader.
    p_score = sub.add_parser(
        "score",
        help="Grade task predictions (gsm8k, ifeval, mmlu) and report diagnostic counters",
    )
    p_score.add_argument("--pack", required=True, help="Path to reference task pack JSONL")
    p_score.add_argument("--preds", required=True, help="Path to predictions JSONL")
    p_score.add_argument(
        "--task",
        choices=sorted(SUPPORTED_TASKS),
        default=None,
        help="Task grader to run (auto-inferred from pack if omitted)",
    )
    p_score.add_argument(
        "--subject-id",
        default=None,
        help="Subject identifier recorded in output summary (defaults to predictions filename stem)",
    )
    p_score.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Fallback max_tokens for truncation detection if prediction records omit max_tokens",
    )
    p_score.add_argument(
        "--output",
        default=None,
        help="Optional path to write structured ScoreSummary JSON for `compare`",
    )
    p_score.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit score summary as machine-readable JSON",
    )

    # 5. Paired statistical comparison (bootstrap CI + exact log-space McNemar + Holm-Bonferroni).
    p_cmp = sub.add_parser(
        "compare",
        help="Compare two ScoreSummary JSON files with paired bootstrap, McNemar, and Holm-Bonferroni",
    )
    p_cmp.add_argument("--candidate", required=True, help="Path to candidate ScoreSummary JSON")
    p_cmp.add_argument("--reference", required=True, help="Path to reference ScoreSummary JSON")
    p_cmp.add_argument(
        "--metrics",
        default=None,
        help="Optional comma-separated metric keys from per_item (default: all shared metrics)",
    )
    p_cmp.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Number of paired bootstrap resamples (default: {DEFAULT_BOOTSTRAP_RESAMPLES})",
    )
    p_cmp.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"RNG seed for paired bootstrap (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    p_cmp.add_argument(
        "--output",
        default=None,
        help="Optional path to write ComparisonRecord JSON",
    )
    p_cmp.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit comparison report as machine-readable JSON",
    )
    return ap


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    try:
        if args.resamples < 1:
            raise ValueError(f"--resamples must be >= 1, got {args.resamples}")
        cand = _load_metric_series(Path(args.candidate), "candidate")
        ref = _load_metric_series(Path(args.reference), "reference")
        delta, ci_lo, ci_hi = paired_bootstrap_ratio(
            cand, ref, n_boot=args.resamples, seed=args.seed
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    payload = {
        "status": "ok",
        "n": int(cand.size),
        "resamples": int(args.resamples),
        "seed": int(args.seed),
        "candidate_mean": float(cand.mean()),
        "reference_mean": float(ref.mean()),
        "delta_pct": float(delta),
        "ci_lo_pct": float(ci_lo),
        "ci_hi_pct": float(ci_hi),
        "significant_95": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(
            f"paired bootstrap (n={payload['n']}, resamples={payload['resamples']}, "
            f"seed={payload['seed']}):\n"
            f"  candidate_mean = {payload['candidate_mean']:.6f}\n"
            f"  reference_mean = {payload['reference_mean']:.6f}\n"
            f"  delta_pct      = {payload['delta_pct']:+.4f}% "
            f"(95% CI [{payload['ci_lo_pct']:+.4f}%, {payload['ci_hi_pct']:+.4f}%])"
        )
    return 0


def _cmd_verify_pack(args: argparse.Namespace) -> int:
    try:
        manifest = verify_pack(
            Path(args.pack),
            task=args.task,
            manifest_path=Path(args.manifest) if args.manifest else None,
            expected_sha256=args.sha256,
            require_prompt_ids=bool(args.require_prompt_ids),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    payload = {"status": "ok", **manifest.to_dict()}
    if args.as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(
            f"pack ok: task={manifest.task} items={manifest.item_count} "
            f"sha256={manifest.sha256[:16]}... prompt_ids={manifest.has_prompt_ids} "
            f"manifest_verified={manifest.manifest_verified}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        api_key = args.api_key if args.api_key is not None else os.environ.get("ERALLM_API_KEY")
        cfg = RunConfig(
            base_url=args.base_url,
            server_profile=args.server_profile,
            prompt_mode=args.prompt_mode,
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout_s=args.timeout,
            stop=tuple(args.stop or ()),
            api_key=api_key,
            replay_check=args.replay_check,
            limit=args.limit,
        )
        summary = run_benchmark(
            Path(args.pack),
            Path(args.output),
            cfg,
            task=args.task,
            manifest_path=Path(args.manifest) if args.manifest else None,
            expected_sha256=args.sha256,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    replay_failed = summary.replay_check is not None and not summary.replay_check.passed
    status = "replay_mismatch" if replay_failed else "ok"
    payload = {"status": status, **summary.to_dict()}
    if args.as_json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(
            f"run {status}: task={summary.task} profile={summary.server_profile} "
            f"prompt_mode={summary.prompt_mode} completed={summary.completed_items}/{summary.total_items} "
            f"(new={summary.new_items}, resumed={summary.resumed_items}) "
            f"trunc={_fmt_opt(summary.trunc_cnt)} wall_s={_fmt_opt(summary.total_wall_s)} "
            f"tok_s={_fmt_opt(summary.effective_tok_s)}"
        )
        if summary.replay_check is not None:
            print(
                f"  replay_check: checked={summary.replay_check.checked} "
                f"passed={summary.replay_check.passed} "
                f"mismatches={len(summary.replay_check.mismatches)}"
            )
    return 1 if replay_failed else 0


def _cmd_score(args: argparse.Namespace) -> int:
    try:
        pack_path = Path(args.pack)
        preds_path = Path(args.preds)
        verified_pack = load_verified_pack(pack_path, task=args.task)
        pack_info = verified_pack[0]
        subject_id = args.subject_id or preds_path.stem
        if pack_info.task == "gsm8k":
            summary = grade_gsm8k(
                pack_path,
                preds_path,
                subject_id=subject_id,
                default_max_tokens=args.max_tokens,
                _verified_pack=verified_pack,
            )
        elif pack_info.task == "ifeval":
            summary = grade_ifeval(
                pack_path,
                preds_path,
                subject_id=subject_id,
                default_max_tokens=args.max_tokens,
                _verified_pack=verified_pack,
            )
        elif pack_info.task == "mmlu":
            summary = grade_mmlu(
                pack_path,
                preds_path,
                subject_id=subject_id,
                default_max_tokens=args.max_tokens,
                _verified_pack=verified_pack,
            )
        else:
            raise ValueError(f"unsupported task: {pack_info.task!r}")

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError, ImportError, json.JSONDecodeError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    payload = {"status": "ok", **summary.to_dict()}
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        metric_str = " ".join(f"{k}={v:.2f}%" for k, v in summary.metrics.items())
        d = summary.diagnostics
        print(
            f"score {summary.task} ({summary.subject_id}, n={summary.n}): {metric_str}\n"
            f"  trunc={_fmt_opt(d.get('trunc_cnt'))} loop={d.get('loop_cnt', 0)} "
            f"empty={d.get('empty_cnt', 0)} "
            f"parse_fail={_fmt_opt(d.get('parse_fail'))} "
            f"fallback={_fmt_opt(d.get('fallback_parse'))}"
        )
    return 0


def _align_summaries(
    cand: ScoreSummary,
    ref: ScoreSummary,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    if cand.task != ref.task:
        raise ValueError(f"task mismatch: candidate={cand.task!r}, reference={ref.task!r}")
    if cand.pack_sha256 is None or ref.pack_sha256 is None:
        missing_side = (
            "candidate and reference"
            if (cand.pack_sha256 is None and ref.pack_sha256 is None)
            else ("candidate" if cand.pack_sha256 is None else "reference")
        )
        raise ValueError(
            f"cannot compare legacy ScoreSummary without verified pack_sha256 ({missing_side}); "
            "re-score predictions with `erallm-eval score` to bind pack identity"
        )
    cand_sha = parse_hex_digest(
        cand.pack_sha256, field_name="pack_sha256", context="candidate ScoreSummary"
    )
    ref_sha = parse_hex_digest(
        ref.pack_sha256, field_name="pack_sha256", context="reference ScoreSummary"
    )
    if cand_sha != ref_sha:
        raise ValueError(f"pack_sha256 mismatch: candidate={cand_sha!r}, reference={ref_sha!r}")
    if len(set(cand.item_ids)) != len(cand.item_ids) or len(set(ref.item_ids)) != len(ref.item_ids):
        raise ValueError("item_ids must be unique in both candidate and reference summaries")
    if set(cand.item_ids) != set(ref.item_ids):
        raise ValueError("candidate and reference summaries must cover the exact same item_ids")

    cand_pos = {item_id: idx for idx, item_id in enumerate(cand.item_ids)}
    order = [cand_pos[item_id] for item_id in ref.item_ids]
    aligned_cand = {k: [vals[i] for i in order] for k, vals in cand.per_item.items()}
    return aligned_cand, ref.per_item


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        cand = ScoreSummary.from_dict(load_json_object(Path(args.candidate), label="candidate"))
        ref = ScoreSummary.from_dict(load_json_object(Path(args.reference), label="reference"))
        aligned_cand, aligned_ref = _align_summaries(cand, ref)
        metric_names: list[str] | None = None
        if args.metrics is not None:
            metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]
            if not metric_names:
                raise ValueError("--metrics must specify at least one metric name")
        deltas = compare_binary_metrics(
            aligned_cand,
            aligned_ref,
            metric_names=metric_names,
            n_boot=args.resamples,
            seed=args.seed,
        )
        record = ComparisonRecord(
            task=cand.task,
            candidate_id=cand.subject_id,
            reference_id=ref.subject_id,
            n_boot=args.resamples,
            seed=args.seed,
            comparisons=deltas,
            pack_sha256=cand.pack_sha256,
        )
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(record.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    payload = {"status": "ok", **record.to_dict()}
    if args.as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"compare {record.task}: {record.candidate_id} vs {record.reference_id} "
            f"(resamples={record.n_boot}, seed={record.seed})"
        )
        for row in record.comparisons:
            print(
                f"  {row.metric}: {row.candidate_pct:.2f}% vs {row.reference_pct:.2f}% "
                f"(delta={row.delta_pp:+.2f} pp, 95% CI [{row.ci_lo_pp:+.2f}, {row.ci_hi_pp:+.2f}], "
                f"n10={row.n10}, n01={row.n01}, mcnemar_p={row.mcnemar_p:.6g}, "
                f"holm_p={row.holm_p:.6g})"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run `erallm-eval` CLI subcommands."""
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.version:
        print(f"erallm-eval {PACKAGE_VERSION} (format={CHECKPOINT_FORMAT_ID})")
        return 0
    if not args.cmd:
        ap.print_help()
        return 0

    handlers = {
        "bootstrap": _cmd_bootstrap,
        "verify-pack": _cmd_verify_pack,
        "run": _cmd_run,
        "score": _cmd_score,
        "compare": _cmd_compare,
    }
    handler = handlers.get(args.cmd)
    if handler is None:
        ap.print_help()
        return 0
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
