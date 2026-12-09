"""CLI entry point for `erallm-quant` (`--version`, `validate`, `plan`, and in-process `run`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from erallm_format import CODEBOOK_DIGEST_PREFIX, CODEC_ID, verify_builtin_trellis_w15
from erallm_quant import __version__, driver, mckp
from erallm_quant.cli_alloc import (
    _cli_arm_overrides,
    _merge_backends,
    _public_bpw_dry_run_spec,
    _reject_export_job_inside_out,
    _with_public_preset,
    run_inline_allocate,
)
from erallm_quant.config import (
    CACHE_ENV_KEYS,
    PRESETS_DIR,
    SITE_ENV,
    AllocationEnvelopeConfig,
    PublicPresetEntry,
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_dest,
    default_export_job_dir,
    load_config,
    resolve_bpw_preset,
    resolve_site_profile,
    validate_safe_component,
)

PACKAGE_VERSION = __version__


def build_launch_spec(
    cfg: RecipeConfig,
    stage: str,
    *,
    out_dir: str | Path,
    layers: str | None = None,
    force: bool = False,
    costs_dir: str | Path | None = None,
    fisher_summary_json: str | Path | None = None,
    experts_dir: str | Path | None = None,
    job_dir: str | Path | None = None,
    packed_experts_dir: str | Path | None = None,
    expert_variant: str | None = None,
    ple_variant: str | None = None,
    reuse_ple_bin: str | Path | None = None,
    no_reuse_ple_bin: bool = False,
    stop_after: str | None = None,
) -> dict[str, Any]:
    """Build deterministic in-process execution spec with strict path and budget validation."""
    if stage not in ("experts", "allocate", "dense", "all", "export"):
        raise ValueError(f"unknown stage {stage!r}")
    if stop_after is not None:
        if stop_after not in ("pass1",):
            raise ValueError(f"unknown stop_after {stop_after!r}; expected 'pass1'")
        if stage != "experts":
            raise ValueError("--stop-after is only supported with --stage experts")
    if layers is not None and stage not in ("experts", "allocate"):
        raise ValueError("--layers is only supported with --stage experts or --stage allocate")
    if stage == "experts" and cfg.allocation.mode == "repack":
        raise ValueError(
            "--stage experts is unsupported when allocation.mode='repack' "
            "(repack reads read-only allocation.source; use --stage allocate)"
        )
    if costs_dir is not None and not (stage == "allocate" and cfg.allocation.mode == "inline"):
        raise ValueError(
            "--costs-dir is only valid with --stage allocate when allocation.mode='inline'"
        )
    if fisher_summary_json is not None and not (
        stage == "allocate"
        and cfg.allocation.mode == "inline"
        and cfg.allocation.cross_layer is not None
    ):
        raise ValueError(
            "--fisher-summary-json is only valid with --stage allocate when allocation.cross_layer is set"
        )
    if stage != "export" and (
        experts_dir is not None
        or expert_variant is not None
        or ple_variant is not None
        or reuse_ple_bin is not None
        or no_reuse_ple_bin
    ):
        raise ValueError(
            "--experts-dir/--expert-variant/--ple-variant/--reuse-ple-bin require --stage export"
        )
    if stage == "export" and experts_dir is None:
        raise ValueError("--stage export requires --experts-dir")
    if reuse_ple_bin is not None and no_reuse_ple_bin:
        raise ValueError("cannot pass both --reuse-ple-bin and --no-reuse-ple-bin")
    if job_dir is not None and stage not in ("dense", "all", "export"):
        raise ValueError(
            "--job-dir is only supported with --stage dense, --stage all, or --stage export"
        )
    if packed_experts_dir is not None and stage not in ("dense", "all"):
        raise ValueError("--packed-experts-dir is only supported with --stage dense or --stage all")

    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    out_p = check_write_dest(
        out_dir, cfg.launch.candidate_root, forbidden_roots=forbidden, allowed_write_roots=allowed_w
    )
    env = cfg.launch.env_dict()

    spec: dict[str, Any] = {
        "dry_run": True,
        "name": cfg.name,
        "parity_scope": cfg.parity_scope,
        "fingerprint": cfg.fingerprint(),
        "allocation_mode": cfg.allocation.mode,
        "stage": stage,
        "out_dir": str(out_p),
        "lock_path": cfg.launch.lock_path,
        "setup_dirs": [env[k] for k in CACHE_ENV_KEYS],
        "env": env,
    }
    inproc_stages: list[str] = []

    if stage in ("experts", "all") and cfg.allocation.mode == "inline":
        sel_layers = mckp.parse_layers(layers, cfg.n_layers)
        if (
            cfg.allocation.cross_layer is not None
            and stop_after != "pass1"
            and sel_layers is not None
            and len(sel_layers) != cfg.n_layers
        ):
            raise ValueError(
                "allocation.cross_layer requires all layers (omit --layers or pass all)"
            )
        spec["inprocess_experts"] = {
            "name": cfg.name,
            "layers": (sel_layers if sel_layers is not None else list(range(cfg.n_layers))),
            "force": bool(force),
            "allocation": cfg.to_dict()["allocation"],
            **({"stop_after": stop_after} if stop_after is not None else {}),
        }
        inproc_stages.append("experts")

    if stage in ("allocate", "all") and cfg.allocation.mode == "repack":
        assert cfg.allocation.source is not None
        src_norm = os.path.normpath(cfg.allocation.source)
        check_read_path(check_not_tmp(src_norm), cfg.site_allowed_read_roots, "allocation.source")
        sel_layers = mckp.parse_layers(layers, cfg.n_layers)
        spec["inprocess_repack"] = {
            "name": cfg.name,
            "source": src_norm,
            "pool_dir": f"{src_norm}/pool",
            "costs_dir": f"{src_norm}/mckp_costs",
            "pair_grid": cfg.experts.pair_grid,
            "layers": (sel_layers if sel_layers is not None else list(range(cfg.n_layers))),
            "pool_mask": bool(cfg.allocation.pool_mask),
            "cost": cfg.to_dict()["allocation"]["cost"],
        }
        inproc_stages.append("allocate")

    if stage in ("dense", "all"):
        sb_job = check_write_dest(
            job_dir if job_dir is not None else (out_p / "stage_b_job"),
            cfg.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
        )
        sb_out = check_write_dest(
            out_p if job_dir is not None else (sb_job / "out"),
            cfg.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
        )
        d_cfg = cfg.dense
        eff_sa = str(
            check_not_tmp(
                packed_experts_dir if packed_experts_dir is not None else d_cfg.stage_a_dir
            )
        )
        spec["inprocess_dense"] = {
            "job_dir": str(sb_job),
            "out_dir": str(sb_out),
            "packed_experts_dir": eff_sa,
            "expert_variant": d_cfg.expert_arm,
            "ple_variant": d_cfg.ple_arm,
            "embed_bits": int(d_cfg.embed_bits),
            "mtp_expert_bpw": float(d_cfg.mtp_expert_bpw),
            "expert_max_k": int(d_cfg.expert_max_k),
            "calib_seqs": int(cfg.calib.dense_calib_seqs),
            "sequential_quant_path": bool(d_cfg.sequential_quant_path),
            "affine_gptq": bool(d_cfg.affine_gptq),
            "polish_scales": bool(d_cfg.polish_scales),
            "no_assemble": bool(d_cfg.no_assemble),
            "cs_mode": d_cfg.cs_mode,
            "cs_eps": float(d_cfg.cs_eps),
            "cs_max_block_rms": float(d_cfg.cs_max_block_rms),
            "dense_fisher_npz": d_cfg.dense_fisher_npz,
            "ple_bin_path": d_cfg.ple_bin_path,
        }
        inproc_stages.append("dense")

    if stage == "export":
        assert experts_dir is not None
        cfg.validate_export_budget()
        eff_exp_arm = validate_safe_component(
            expert_variant if expert_variant is not None else cfg.dense.expert_arm, "expert_variant"
        )
        eff_ple_arm = validate_safe_component(
            ple_variant if ple_variant is not None else cfg.dense.ple_arm, "ple_variant"
        )
        w3_p = check_read_path(
            check_not_tmp(experts_dir), cfg.site_allowed_read_roots, "experts_dir"
        )
        exp_job = check_write_dest(
            job_dir if job_dir is not None else default_export_job_dir(out_p),
            cfg.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
        )
        _reject_export_job_inside_out(exp_job, out_p)
        eff_reuse = (
            None
            if no_reuse_ple_bin
            else (reuse_ple_bin if reuse_ple_bin is not None else cfg.dense.ple_bin_path)
        )
        if eff_reuse is not None:
            eff_reuse = str(
                check_read_path(
                    check_not_tmp(eff_reuse), cfg.site_allowed_read_roots, "reuse_ple_bin"
                )
            )
        d_cfg = cfg.dense
        spec["inprocess_export"] = {
            "experts_dir": str(w3_p),
            "job_dir": str(exp_job),
            "out_dir": str(out_p),
            "expert_variant": eff_exp_arm,
            "ple_variant": eff_ple_arm,
            "embed_bits": int(d_cfg.embed_bits),
            "mtp_expert_bpw": float(d_cfg.mtp_expert_bpw),
            "expert_max_k": int(d_cfg.expert_max_k),
            "calib_seqs": int(cfg.calib.dense_calib_seqs),
            "sequential_quant_path": bool(d_cfg.sequential_quant_path),
            "affine_gptq": bool(d_cfg.affine_gptq),
            "polish_scales": bool(d_cfg.polish_scales),
            "reuse_ple_bin": eff_reuse,
        }
        inproc_stages.append("export")

    if stage == "allocate" and cfg.allocation.mode == "inline":
        eff_costs = costs_dir if costs_dir is not None else cfg.allocation.costs_dir
        if eff_costs is not None:
            costs_p = check_not_tmp(eff_costs)
            check_read_path(costs_p, cfg.site_allowed_read_roots, "costs_dir")
            plan_path = check_write_dest(
                out_p / "alloc_plan.json",
                cfg.launch.candidate_root,
                forbidden_roots=forbidden,
                allowed_write_roots=allowed_w,
            )
            sel_layers = mckp.parse_layers(layers, cfg.n_layers) or list(range(cfg.n_layers))
            env_cfg = cfg.allocation.envelope
            inl_info: dict[str, Any] = {
                "costs_dir": str(costs_p),
                "layers": sel_layers,
                "alloc_plan_path": str(plan_path),
                "cost": cfg.to_dict()["allocation"]["cost"],
                "envelope": (
                    env_cfg.to_dict() if isinstance(env_cfg, AllocationEnvelopeConfig) else env_cfg
                ),
            }
            if cfg.allocation.cross_layer is not None:
                if len(sel_layers) != cfg.n_layers:
                    raise ValueError(
                        "allocation.cross_layer requires all layers (omit --layers or pass all)"
                    )
                eff_fisher = (
                    fisher_summary_json
                    if fisher_summary_json is not None
                    else cfg.allocation.cross_layer.fisher_summary_json
                )
                fisher_p = check_not_tmp(eff_fisher)
                check_read_path(fisher_p, cfg.site_allowed_read_roots, "fisher_summary_json")
                cl_dict = cfg.allocation.cross_layer.to_dict()
                cl_dict["fisher_summary_json"] = str(fisher_p)
                inl_info["cross_layer"] = cl_dict
            spec["inprocess_allocate"] = inl_info
            inproc_stages.append("allocate")

    spec["inprocess_stages"] = inproc_stages
    return spec


def build_plan(
    cfg: RecipeConfig, *, out_dir: str | None = None, layers: str | None = None
) -> dict[str, Any]:
    """Build a deterministic JSON-serializable execution plan without touching GPU/torch."""
    pairs, rates_gu, rates_dn = mckp.pair_grid_def(cfg.experts.pair_grid)
    units_vec = mckp.resolve_units_by_layer(cfg)
    e = cfg.experts
    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    raw_out = (
        out_dir
        if out_dir is not None
        else (
            cfg.out_dir if cfg.out_dir is not None else Path(cfg.launch.candidate_root) / cfg.name
        )
    )
    qe_out = check_write_dest(
        raw_out, cfg.launch.candidate_root, forbidden_roots=forbidden, allowed_write_roots=allowed_w
    )
    stages = ["allocate", "dense"] if cfg.allocation.mode == "repack" else ["experts", "dense"]
    sel_layers = mckp.parse_layers(layers, cfg.n_layers)
    plan: dict[str, Any] = {
        "name": cfg.name,
        "parity_scope": cfg.parity_scope,
        "fingerprint": cfg.fingerprint(),
        "n_layers": cfg.n_layers,
        "selected_layers": sel_layers,
        "pair_grid": e.pair_grid,
        "pairs": [list(p) for p in pairs],
        "rates_gu": list(rates_gu),
        "rates_dn": list(rates_dn),
        "units_total": (sum(units_vec) if units_vec is not None else None),
        "units_source": e.units_by_layer_json
        or (f"uniform:{e.units_per_layer}" if e.units_per_layer else "inline"),
        "allocation": cfg.to_dict()["allocation"],
        "stages": stages,
        "out_dir": str(qe_out),
        "lock_path": cfg.launch.lock_path,
        "candidate_root": str(Path(cfg.launch.candidate_root).expanduser().resolve(strict=False)),
        "launch_env": cfg.launch.env_dict(),
    }
    if cfg.inline_needs_non_orig_pass():
        plan["inprocess_allocate"] = True
    return plan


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


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="erallm-quant", description="EraLLM in-process quantization CLI"
    )
    ap.add_argument("--version", action="store_true", help="print package and format info")
    _add_site_args(ap, site_dest="top_site", set_dest="top_set_vars")
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_val = sub.add_parser("validate", help="Validate recipe config JSON and budget invariants")
    p_val.add_argument("--config", required=True)
    _add_site_args(p_val)

    p_pl = sub.add_parser("plan", help="Emit canonical execution plan (CPU-only)")
    p_pl.add_argument("--config", required=True)
    p_pl.add_argument("--out-dir", default=None)
    p_pl.add_argument("--layers", default=None)
    _add_site_args(p_pl)

    p_run = sub.add_parser("run", help="Run quantization stages in process under flock")
    src_grp = p_run.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--config", default=None, help="Path to recipe config JSON")
    src_grp.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Target average bits per weight (<X.Y>bpw); resolves to a measured checkpoint preset within registry tolerance",
    )
    p_run.add_argument(
        "--presets",
        default=None,
        help="Path to public bpw preset registry JSON (used with --bpw; defaults to built-in registry)",
    )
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


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_cli_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run `erallm-quant` CLI subcommands."""
    ap = _build_cli_parser()
    args = ap.parse_args(argv)
    if args.version:
        verify_builtin_trellis_w15()
        print(f"erallm-quant {PACKAGE_VERSION} (codec={CODEC_ID} digest={CODEBOOK_DIGEST_PREFIX})")
        return 0
    if not args.cmd:
        ap.print_help()
        return 0

    eff_site = args.site if args.site is not None else args.top_site
    eff_sets = [*args.top_set_vars, *args.set_vars]
    if args.cmd == "run" and args.presets is not None and args.bpw is None:
        ap.error("--presets requires --bpw")

    resolved_preset: PublicPresetEntry | None = None
    if args.cmd == "run" and args.bpw is not None:
        preset_roots: list[str | Path] = [PRESETS_DIR]
        if eff_site is not None or os.environ.get(SITE_ENV):
            sp = resolve_site_profile(site=eff_site, overrides=(eff_sets or None))
            preset_roots.extend(sp.allowed_read_roots)
        resolved_preset, cfg_source = resolve_bpw_preset(
            args.bpw,
            registry=args.presets,
            allowed_read_roots=tuple(preset_roots),
        )
    else:
        cfg_source = args.config

    cfg = load_config(cfg_source, site=eff_site, overrides=(eff_sets or None))

    if args.cmd == "validate":
        cfg.validate_export_budget()
        print(
            json.dumps(
                {
                    "ok": True,
                    "name": cfg.name,
                    "parity_scope": cfg.parity_scope,
                    "allocation_mode": cfg.allocation.mode,
                    "fingerprint": cfg.fingerprint(),
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    if args.cmd == "plan":
        print(
            json.dumps(
                build_plan(cfg, out_dir=args.out_dir, layers=args.layers),
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    eff_out_dir: str | Path = (
        args.out_dir
        if args.out_dir is not None
        else (
            cfg.out_dir if cfg.out_dir is not None else Path(cfg.launch.candidate_root) / cfg.name
        )
    )
    default_layer_stage = "allocate" if cfg.allocation.mode == "repack" else "experts"
    if args.stage is not None:
        stage = args.stage
    elif args.stop_after is not None:
        stage = "experts"
    elif args.layers is not None:
        stage = default_layer_stage
    else:
        stage = "all"

    spec = build_launch_spec(
        cfg,
        stage,
        out_dir=eff_out_dir,
        layers=args.layers,
        force=args.force,
        costs_dir=args.costs_dir,
        fisher_summary_json=args.fisher_summary_json,
        experts_dir=args.experts_dir,
        job_dir=args.job_dir,
        packed_experts_dir=args.packed_experts_dir,
        expert_variant=args.expert_variant,
        ple_variant=args.ple_variant,
        reuse_ple_bin=args.reuse_ple_bin,
        no_reuse_ple_bin=args.no_reuse_ple_bin,
        stop_after=args.stop_after,
    )
    if args.dry_run:
        out_spec = (
            _public_bpw_dry_run_spec(spec, resolved_preset, cfg, _cli_arm_overrides(args))
            if resolved_preset is not None
            else spec
        )
        print(json.dumps(out_spec, indent=2, allow_nan=False))
        return 0

    if stage == "allocate" and cfg.allocation.mode == "inline":
        eff_costs = args.costs_dir if args.costs_dir is not None else cfg.allocation.costs_dir
        if eff_costs is not None:
            res = run_inline_allocate(
                cfg,
                out_dir=eff_out_dir,
                costs_dir=eff_costs,
                layers=args.layers,
                fisher_summary_json=args.fisher_summary_json,
            )
            print(
                json.dumps(
                    _with_public_preset(res, resolved_preset, cfg, _cli_arm_overrides(args)),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0
        raise ValueError("inline --stage allocate requires --costs-dir or allocation.costs_dir")

    try:
        if stage == "experts":
            run_kw: dict[str, Any] = {}
            if args.stop_after is not None:
                run_kw["stop_after"] = args.stop_after
            res = driver.run_experts(
                cfg,
                out_dir=eff_out_dir,
                layers=args.layers,
                force=args.force,
                acquire_lock=True,
                **run_kw,
            )
            print(
                json.dumps(
                    _with_public_preset(
                        {
                            "ok": True,
                            "fingerprint": cfg.fingerprint(),
                            "allocation_mode": cfg.allocation.mode,
                            "stages": ["experts"],
                            "out_dir": spec["out_dir"],
                            "total_units": res["total_units"],
                            "backends": res["backends"],
                            **(
                                {"stop_after": args.stop_after}
                                if args.stop_after is not None
                                else {}
                            ),
                        },
                        resolved_preset,
                        cfg,
                        _cli_arm_overrides(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        if stage == "allocate" and cfg.allocation.mode == "repack":
            res = driver.run_repack(
                cfg,
                out_dir=eff_out_dir,
                layers=args.layers,
                acquire_lock=True,
            )
            print(
                json.dumps(
                    _with_public_preset(
                        {
                            "ok": True,
                            "fingerprint": cfg.fingerprint(),
                            "allocation_mode": cfg.allocation.mode,
                            "stages": ["allocate"],
                            "out_dir": spec["out_dir"],
                            "total_units": res["total_units"],
                            "backends": res["backends"],
                        },
                        resolved_preset,
                        cfg,
                        _cli_arm_overrides(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        if stage == "dense":
            sb_info = spec["inprocess_dense"]
            raw_out_p = Path(eff_out_dir).expanduser()
            raw_sb_job = (
                Path(args.job_dir).expanduser()
                if args.job_dir is not None
                else (raw_out_p / "stage_b_job")
            )
            raw_sb_out = raw_out_p if args.job_dir is not None else (raw_sb_job / "out")
            res = driver.run_stage_b(
                cfg,
                out_dir=raw_sb_out,
                job_dir=raw_sb_job,
                stage_a_dir=args.packed_experts_dir,
                acquire_lock=True,
            )
            print(
                json.dumps(
                    _with_public_preset(
                        {
                            "ok": True,
                            "fingerprint": cfg.fingerprint(),
                            "allocation_mode": cfg.allocation.mode,
                            "stages": ["dense"],
                            "out_dir": spec["out_dir"],
                            "dense_job_dir": sb_info["job_dir"],
                            "backends": res["backends"],
                        },
                        resolved_preset,
                        cfg,
                        _cli_arm_overrides(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        if stage == "all":
            sb_info = spec["inprocess_dense"]
            raw_out_p = Path(eff_out_dir).expanduser()
            raw_sb_job = (
                Path(args.job_dir).expanduser()
                if args.job_dir is not None
                else (raw_out_p / "stage_b_job")
            )
            raw_sb_out = raw_out_p if args.job_dir is not None else (raw_sb_job / "out")
            ran_inproc: list[str] = []
            backends_all: dict[str, int] = {}
            with driver.acquire_site_lock(cfg):
                if cfg.allocation.mode == "inline":
                    res_e = driver.run_experts(
                        cfg,
                        out_dir=eff_out_dir,
                        layers=args.layers,
                        force=args.force,
                        acquire_lock=False,
                    )
                    ran_inproc.append("experts")
                    backends_all = _merge_backends(backends_all, res_e["backends"])
                else:
                    res_r = driver.run_repack(
                        cfg,
                        out_dir=eff_out_dir,
                        layers=args.layers,
                        acquire_lock=False,
                    )
                    ran_inproc.append("allocate")
                    backends_all = _merge_backends(backends_all, res_r["backends"])
                res_sb = driver.run_stage_b(
                    cfg,
                    out_dir=raw_sb_out,
                    job_dir=raw_sb_job,
                    stage_a_dir=args.packed_experts_dir,
                    acquire_lock=False,
                )
                ran_inproc.append("dense")
                backends_all = _merge_backends(backends_all, res_sb["backends"])
            print(
                json.dumps(
                    _with_public_preset(
                        {
                            "ok": True,
                            "fingerprint": cfg.fingerprint(),
                            "allocation_mode": cfg.allocation.mode,
                            "stages": ran_inproc,
                            "out_dir": spec["out_dir"],
                            "dense_job_dir": sb_info["job_dir"],
                            "backends": backends_all,
                        },
                        resolved_preset,
                        cfg,
                        _cli_arm_overrides(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0

        if stage == "export":
            ex_info = spec["inprocess_export"]
            reuse_arg = (
                None
                if args.no_reuse_ple_bin
                else (args.reuse_ple_bin if args.reuse_ple_bin is not None else driver._UNSET)
            )
            res = driver.run_export(
                cfg,
                wave3_experts_dir=ex_info["experts_dir"],
                out_dir=eff_out_dir,
                job_dir=args.job_dir,
                expert_arm=args.expert_variant,
                ple_arm=args.ple_variant,
                reuse_ple_bin=reuse_arg,
                acquire_lock=True,
                force=args.force,
            )
            print(
                json.dumps(
                    _with_public_preset(
                        {
                            "ok": True,
                            "fingerprint": cfg.fingerprint(),
                            "allocation_mode": cfg.allocation.mode,
                            "stages": ["export"],
                            "out_dir": ex_info["out_dir"],
                            "verdict": res["stage_d"]["verdict"],
                            "backends": res["backends"],
                        },
                        resolved_preset,
                        cfg,
                        _cli_arm_overrides(args),
                    ),
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0
    except (driver.LockBusyError, driver.VramBusyError) as exc:
        print(f"{exc}", file=sys.stderr)
        return driver.EXIT_LOCK_BUSY

    raise ValueError(f"unsupported stage {stage!r}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
