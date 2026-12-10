"""0-GPU CLI entry point for `erallm-eval` (`--version`, `bootstrap`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from erallm_eval import __version__ as PACKAGE_VERSION
from erallm_eval import paired_bootstrap_ratio
from erallm_format import CHECKPOINT_FORMAT_ID


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def _load_metric_series(path: Path, label: str) -> np.ndarray:
    raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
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


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="erallm-eval",
        description="EraLLM evaluation protocol and paired-bootstrap CLI (0-GPU)",
    )
    ap.add_argument("--version", action="store_true", help="print package and format info")
    sub = ap.add_subparsers(dest="cmd", required=False)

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
        default=2000,
        help="Number of bootstrap resamples (default: 2000)",
    )
    p_boot.add_argument(
        "--seed",
        type=int,
        default=20261207,
        help="RNG seed for deterministic bootstrap resampling (default: 20261207)",
    )
    p_boot.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit bootstrap statistics as machine-readable JSON",
    )
    return ap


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

    if args.cmd == "bootstrap":
        try:
            if args.resamples < 1:
                raise ValueError(f"--resamples must be >= 1, got {args.resamples}")
            cand = _load_metric_series(Path(args.candidate), "candidate")
            ref = _load_metric_series(Path(args.reference), "reference")
            if float(ref.mean()) == 0.0:
                raise ValueError("reference mean must be non-zero")
            with np.errstate(divide="ignore", invalid="ignore"):
                delta, ci_lo, ci_hi = paired_bootstrap_ratio(
                    cand, ref, n_boot=args.resamples, seed=args.seed
                )
            if not (math.isfinite(delta) and math.isfinite(ci_lo) and math.isfinite(ci_hi)):
                raise ValueError(
                    "bootstrap ratio produced a non-finite value (zero reference mean)"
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

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
