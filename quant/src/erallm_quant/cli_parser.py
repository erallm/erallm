"""Argument parser builder for `erallm-quant` CLI subcommands."""

from __future__ import annotations

import argparse

from erallm_quant.config import SITE_ENV
from erallm_quant.planner import parse_target_bpw


def _parse_plan_model_bpw(raw: str) -> str:
    try:
        parse_target_bpw(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return raw.strip()


def _add_site_args(
    parser: argparse.ArgumentParser, *, site_dest: str = "site", set_dest: str = "set_vars"
) -> None:
    parser.add_argument(
        "--site",
        dest=site_dest,
        default=None,
        help=f"Path to site profile JSON (overrides {SITE_ENV})",
    )
    parser.add_argument(
        "--set",
        dest=set_dest,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a site template variable (repeatable; highest precedence)",
    )


def _add_calib_bundle_args(parser: argparse.ArgumentParser, *, usage_note: str) -> None:
    parser.add_argument(
        "--expert-calib-bundle",
        default=None,
        help=f"Optional expert calibration bundle JSON path ({usage_note})",
    )
    parser.add_argument(
        "--dense-calib-bundle",
        default=None,
        help=f"Optional dense calibration bundle JSON path ({usage_note})",
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="erallm-quant", description="EraLLM in-process quantization CLI"
    )
    ap.add_argument("--version", action="store_true", help="print package and format info")
    _add_site_args(ap, site_dest="top_site", set_dest="top_set_vars")
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_pre = sub.add_parser("presets", help="List available public bpw presets (CPU-only)")
    p_pre.add_argument(
        "--presets",
        default=None,
        help="Path to public bpw preset registry JSON (defaults to built-in registry)",
    )
    p_pre.add_argument(
        "--unified",
        action="store_true",
        help="List all unified policy operating points (3.3, 4.2, 5.1, 6.1 bpw)",
    )
    p_pre.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit preset listing as machine-readable JSON",
    )
    _add_site_args(p_pre)

    p_val = sub.add_parser("validate", help="Validate recipe config JSON and budget invariants")
    val_src = p_val.add_mutually_exclusive_group(required=True)
    val_src.add_argument("--config", default=None, help="Path to recipe config JSON")
    val_src.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Target average bits per weight (<X.Y>); resolves via the unified policy table",
    )
    _add_calib_bundle_args(p_val, usage_note="used with --bpw")
    _add_site_args(p_val)

    p_pl = sub.add_parser("plan", help="Emit canonical execution plan (CPU-only)")
    pl_src = p_pl.add_mutually_exclusive_group(required=True)
    pl_src.add_argument("--config", default=None, help="Path to recipe config JSON")
    pl_src.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Target average bits per weight (<X.Y>); resolves via the unified policy table",
    )
    _add_calib_bundle_args(p_pl, usage_note="used with --bpw")
    p_pl.add_argument("--out-dir", default=None)
    p_pl.add_argument("--layers", default=None)
    _add_site_args(p_pl)

    p_pb = sub.add_parser(
        "plan-bank",
        help="Solve unified joint allocation from a CurveBank JSON (CPU-only)",
    )
    p_pb.add_argument("--bank", required=True, help="Path to CurveBank JSON file")
    pb_bud = p_pb.add_mutually_exclusive_group(required=True)
    pb_bud.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Target average bits per parameter (sets disk budget from bank total_params)",
    )
    pb_bud.add_argument(
        "--disk-cap-gib",
        type=float,
        default=None,
        help="Target total disk cap in GiB",
    )
    p_pb.add_argument(
        "--resident-cap-gib",
        type=float,
        default=None,
        help="Optional GPU-resident memory cap in GiB",
    )
    p_pb.add_argument(
        "--read-cap-gib",
        type=float,
        default=None,
        help="Optional per-token read bandwidth cap in GiB/token",
    )
    p_pb.add_argument(
        "--rho",
        type=float,
        default=0.0,
        choices=(0.0, 0.5, 1.0),
        help="Layer Fisher-weight exponent (0.0, 0.5, or 1.0; forced to 0.0 if Fisher missing)",
    )
    p_pb.add_argument(
        "--kappa-json",
        default=None,
        help="Optional path to JSON file or inline JSON object of group weights",
    )
    p_pb.add_argument(
        "--cell-bytes",
        type=int,
        default=1_048_576,
        help="Conservative disk DP cell size in bytes (default: 1048576 = 1 MiB)",
    )
    p_pb.add_argument(
        "--out",
        default=None,
        help="Optional output path to write the AllocationPlan JSON",
    )
    p_pb.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit AllocationPlan as machine-readable JSON",
    )
    _add_site_args(p_pb)

    p_pm = sub.add_parser(
        "plan-model",
        help="Zero-profile streaming budget plan from model headers (CPU-only)",
    )
    p_pm.add_argument(
        "--model",
        required=True,
        help="Path to source model directory containing config.json and safetensors files",
    )
    p_pm.add_argument(
        "--bpw",
        default=None,
        type=_parse_plan_model_bpw,
        help="Target average bits per weight (<X.Y>); parsed as exact rational (required unless --candidate is set)",
    )
    p_pm.add_argument(
        "--candidate",
        default=None,
        help="Optional frozen v3 streaming candidate variant (e.g. 3.3bpw, 4.2bpw)",
    )
    p_pm.add_argument(
        "--probe",
        default=None,
        choices=("two-point", "grid"),
        help="Within-layer expert probe estimator (default: two-point; rejected with --candidate)",
    )
    p_pm.add_argument(
        "--pair-grid",
        default=None,
        help="Optional explicit expert pair grid override (e.g. grid_17pair_gu2to5_dn2to6, grid_9pair_gu4to6_dn4to6)",
    )
    p_pm.add_argument(
        "--units-by-layer-json",
        default=None,
        help="Optional JSON file containing an explicit per-layer expert unit budget list",
    )
    p_pm.add_argument(
        "--probe-tail-frac",
        type=float,
        default=None,
        help="Optional two-point tail probe fraction in [0, 1]",
    )
    p_pm.add_argument(
        "--cold-min-bits",
        type=int,
        default=None,
        help="Optional minimum bit-width guard for cold experts in [0, 6]",
    )
    p_pm.add_argument(
        "--fisher-dir",
        default=None,
        help="Optional Fisher statistics directory for Fisher-weighted expert quantization",
    )
    p_pm.add_argument(
        "--yaqa-fisher",
        action="store_true",
        help="Enable Fisher-weighted expert quantization (requires --fisher-dir)",
    )
    p_pm.add_argument(
        "--safe-yaqa",
        action="store_true",
        help="Enable SafeYAQA damping (requires --yaqa-fisher and --fisher-dir)",
    )
    p_pm.add_argument(
        "--sequential",
        action="store_true",
        help="Enable sequential quantized activation propagation across layers (requires --base-ckpt)",
    )
    p_pm.add_argument(
        "--base-ckpt",
        default=None,
        help="Base checkpoint path required when --sequential is enabled",
    )
    p_pm.add_argument(
        "--ple-bin-path",
        default=None,
        help="Optional prebuilt PLE binary path for dense export reuse",
    )
    p_pm.add_argument(
        "--public-kld-npz",
        default=None,
        help="Public KLD evaluation token NPZ (required when --expert-calib-bundle or --dense-calib-bundle is set)",
    )
    _add_calib_bundle_args(p_pm, usage_note="optional streaming calibration bundle")
    p_pm.add_argument(
        "--out",
        default=None,
        help="Optional output path to write the canonical schema_version=3 recipe JSON",
    )
    p_pm.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit streaming plan, recipe, and metadata as machine-readable JSON",
    )
    _add_site_args(p_pm)

    p_run = sub.add_parser("run", help="Run quantization stages in process under flock")
    src_grp = p_run.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--config", default=None, help="Path to recipe config JSON")
    src_grp.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Target average bits per weight (<X.Y>bpw); resolves to a measured checkpoint preset within registry tolerance (or the unified policy table with --unified)",
    )
    p_run.add_argument(
        "--unified",
        action="store_true",
        help="Resolve --bpw through the unified schema v2 policy table (3.3, 4.2, 5.1, 6.1 bpw)",
    )
    p_run.add_argument(
        "--presets",
        default=None,
        help="Path to public bpw preset registry JSON (used with --bpw; defaults to built-in registry)",
    )
    _add_calib_bundle_args(p_run, usage_note="used with --bpw --unified")
    p_run.add_argument("--out-dir", default=None)
    p_run.add_argument(
        "--layers", default=None, help='Subset of layers for experts/allocate, e.g. "0,1"'
    )
    p_run.add_argument(
        "--stage", default=None, choices=("experts", "allocate", "dense", "all", "export")
    )
    p_run.add_argument(
        "--costs-dir",
        default=None,
        help="Directory of mckp_costs_L*.npz for inline --stage allocate",
    )
    p_run.add_argument(
        "--fisher-summary-json",
        default=None,
        help="Override fisher_summary.json path for inline --stage allocate with allocation.cross_layer",
    )
    p_run.add_argument(
        "--experts-dir", default=None, help="Expert codes directory for --stage export"
    )
    p_run.add_argument(
        "--job-dir", default=None, help="Job staging directory for --stage dense, all, or export"
    )
    p_run.add_argument(
        "--packed-experts-dir",
        default=None,
        help="Override the packed experts directory (perm_L*.json, experts_L*.safetensors) "
        "for --stage dense or all",
    )
    p_run.add_argument(
        "--expert-variant", default=None, help="Override expert variant for --stage export"
    )
    p_run.add_argument(
        "--ple-variant", default=None, help="Override PLE variant for --stage export"
    )
    p_run.add_argument(
        "--reuse-ple-bin", default=None, help="Reuse verified PLE binary for --stage export"
    )
    p_run.add_argument(
        "--no-reuse-ple-bin",
        action="store_true",
        help="Recompress the PLE table on --stage export instead of reusing an existing file",
    )
    p_run.add_argument(
        "--dry-run", action="store_true", help="Print resolved execution spec and exit"
    )
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument(
        "--stop-after",
        default=None,
        choices=("pass1",),
        help="Stop in-process experts run after pass 1",
    )
    _add_site_args(p_run)
    return ap


__all__ = ["_build_cli_parser"]
