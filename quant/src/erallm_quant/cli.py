"""CLI entry point for `erallm-quant` (`--version`, `presets`, `validate`, `plan`, and in-process `run`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from erallm_format import CODEBOOK_DIGEST_PREFIX, CODEC_ID, verify_builtin_trellis_w15
from erallm_quant import __version__, driver
from erallm_quant.cli_alloc import (
    _build_stage_success_payload,
    _cli_arm_overrides,
    _default_out_dir,
    _merge_backends,
    _public_bpw_dry_run_spec,
    _raw_dense_paths,
    _require_cross_layer_all_layers,
    _resolve_inline_costs_dir,
    _resolve_inline_fisher_path,
    _run_all_first_stage,
    _select_layers,
    _uses_atomic_export,
    _with_public_preset,
    build_export_stage_spec,
    build_plan,
    run_inline_allocate,
    run_v2_atomic_all,
)
from erallm_quant.cli_parser import _build_cli_parser
from erallm_quant.cli_planner import run_plan_bank_cmd, run_plan_model_cmd
from erallm_quant.cli_presets import run_presets_cmd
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
    load_config,
    resolve_bpw_preset,
    resolve_site_profile,
)
from erallm_quant.policy import ResolvedRecipe, resolve_unified_config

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
    v2_atomic_all = _uses_atomic_export(cfg, stage)
    if packed_experts_dir is not None and v2_atomic_all:
        raise ValueError(
            "--packed-experts-dir is unsupported with unified atomic --stage all "
            "(use --stage dense or --stage export --experts-dir)"
        )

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
        sel_layers = _select_layers(layers, cfg.n_layers)
        if cfg.allocation.cross_layer is not None and stop_after != "pass1":
            _require_cross_layer_all_layers(sel_layers, cfg.n_layers)
        spec["inprocess_experts"] = {
            "name": cfg.name,
            "layers": sel_layers,
            "force": bool(force),
            "allocation": cfg.to_dict()["allocation"],
            **({"stop_after": stop_after} if stop_after is not None else {}),
        }
        inproc_stages.append("experts")

    if stage in ("allocate", "all") and cfg.allocation.mode == "repack":
        assert cfg.allocation.source is not None
        src_norm = os.path.normpath(cfg.allocation.source)
        check_read_path(check_not_tmp(src_norm), cfg.site_allowed_read_roots, "allocation.source")
        spec["inprocess_repack"] = {
            "name": cfg.name,
            "source": src_norm,
            "pool_dir": f"{src_norm}/pool",
            "costs_dir": f"{src_norm}/mckp_costs",
            "pair_grid": cfg.experts.pair_grid,
            "layers": _select_layers(layers, cfg.n_layers),
            "pool_mask": bool(cfg.allocation.pool_mask),
            "cost": cfg.to_dict()["allocation"]["cost"],
        }
        inproc_stages.append("allocate")

    if stage in ("dense", "all") and not v2_atomic_all:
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
            "policy": cfg.policy_summary(),
        }
        inproc_stages.append("dense")

    if stage == "export" or v2_atomic_all:
        spec["inprocess_export"] = build_export_stage_spec(
            cfg,
            out_p=out_p,
            v2_atomic_all=v2_atomic_all,
            experts_dir=experts_dir,
            job_dir=job_dir,
            expert_variant=expert_variant,
            ple_variant=ple_variant,
            reuse_ple_bin=reuse_ple_bin,
            no_reuse_ple_bin=no_reuse_ple_bin,
            forbidden=forbidden,
            allowed_w=allowed_w,
        )
        inproc_stages.append("export")

    if stage == "allocate" and cfg.allocation.mode == "inline":
        costs_p = _resolve_inline_costs_dir(cfg, costs_dir)
        plan_path = check_write_dest(
            out_p / "alloc_plan.json",
            cfg.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
        )
        sel_layers = _select_layers(layers, cfg.n_layers)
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
        fisher_p = _resolve_inline_fisher_path(cfg, sel_layers, fisher_summary_json)
        if fisher_p is not None:
            assert cfg.allocation.cross_layer is not None
            cl_dict = cfg.allocation.cross_layer.to_dict()
            cl_dict["fisher_summary_json"] = str(fisher_p)
            inl_info["cross_layer"] = cl_dict
        spec["inprocess_allocate"] = inl_info
        inproc_stages.append("allocate")

    spec["inprocess_stages"] = inproc_stages
    return spec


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
    if args.cmd == "presets":
        if args.unified and args.presets is not None:
            ap.error("--presets cannot be combined with --unified")
        return run_presets_cmd(
            args.presets,
            as_json=args.as_json,
            unified=args.unified,
            site=eff_site,
            set_vars=eff_sets,
        )
    if args.cmd == "plan-bank":
        return run_plan_bank_cmd(
            bank_path=args.bank,
            bpw=args.bpw,
            disk_cap_gib=args.disk_cap_gib,
            resident_cap_gib=args.resident_cap_gib,
            read_cap_gib=args.read_cap_gib,
            rho=args.rho,
            kappa_json=args.kappa_json,
            cell_bytes=args.cell_bytes,
            out_path=args.out,
            as_json=args.as_json,
            site=eff_site,
            set_vars=eff_sets,
        )
    if args.cmd == "plan-model":
        return run_plan_model_cmd(
            model_dir=args.model,
            bpw=args.bpw,
            probe=args.probe,
            out_path=args.out,
            as_json=args.as_json,
            site=eff_site,
            set_vars=eff_sets,
            candidate=args.candidate,
            pair_grid=args.pair_grid,
            units_by_layer_json=args.units_by_layer_json,
            probe_tail_frac=args.probe_tail_frac,
            cold_min_bits=args.cold_min_bits,
            fisher_dir=args.fisher_dir,
            yaqa_fisher=args.yaqa_fisher,
            safe_yaqa=args.safe_yaqa,
            sequential=args.sequential,
            base_ckpt=args.base_ckpt,
            ple_bin_path=args.ple_bin_path,
            public_kld_npz=args.public_kld_npz,
            expert_calib_bundle=args.expert_calib_bundle,
            dense_calib_bundle=args.dense_calib_bundle,
        )
    if args.cmd == "run" and args.presets is not None and args.bpw is None:
        ap.error("--presets requires --bpw")
    if args.cmd == "run" and args.unified and args.bpw is None:
        ap.error("--unified requires --bpw")
    if args.cmd == "run" and args.unified and args.presets is not None:
        ap.error("--presets cannot be combined with --unified")

    uses_unified_bpw = (args.cmd in ("validate", "plan") and args.bpw is not None) or (
        args.cmd == "run" and args.bpw is not None and args.unified
    )
    if not uses_unified_bpw and (
        getattr(args, "expert_calib_bundle", None) is not None
        or getattr(args, "dense_calib_bundle", None) is not None
    ):
        ap.error("--expert-calib-bundle/--dense-calib-bundle require unified --bpw resolution")

    resolved_preset: PublicPresetEntry | None = None
    resolved_unified: ResolvedRecipe | None = None
    if uses_unified_bpw:
        assert args.bpw is not None
        resolved_unified, cfg = resolve_unified_config(
            args.bpw,
            site=eff_site,
            overrides=(eff_sets or None),
            expert_calib_bundle=getattr(args, "expert_calib_bundle", None),
            dense_calib_bundle=getattr(args, "dense_calib_bundle", None),
        )
    elif args.cmd == "run" and args.bpw is not None:
        preset_roots: list[str | Path] = [PRESETS_DIR]
        if eff_site is not None or os.environ.get(SITE_ENV):
            sp = resolve_site_profile(site=eff_site, overrides=(eff_sets or None))
            preset_roots.extend(sp.allowed_read_roots)
        resolved_preset, cfg_source = resolve_bpw_preset(
            args.bpw,
            registry=args.presets,
            allowed_read_roots=tuple(preset_roots),
        )
        cfg = load_config(cfg_source, site=eff_site, overrides=(eff_sets or None))
    else:
        cfg = load_config(args.config, site=eff_site, overrides=(eff_sets or None))

    if args.cmd == "validate":
        cfg.validate_export_budget()
        val_payload: dict[str, Any] = {
            "ok": True,
            "name": cfg.name,
            "parity_scope": cfg.parity_scope,
            "allocation_mode": cfg.allocation.mode,
            "fingerprint": cfg.fingerprint(),
            "policy": cfg.policy_summary(),
        }
        if resolved_unified is not None:
            val_payload["unified_policy"] = resolved_unified.to_dict()
            val_payload["policy_fingerprint"] = resolved_unified.fingerprint()
        print(json.dumps(val_payload, indent=2, allow_nan=False))
        return 0

    if args.cmd == "plan":
        plan_payload = build_plan(cfg, out_dir=args.out_dir, layers=args.layers)
        if resolved_unified is not None:
            plan_payload["unified_policy"] = resolved_unified.to_dict()
            plan_payload["policy_fingerprint"] = resolved_unified.fingerprint()
        print(json.dumps(plan_payload, indent=2, allow_nan=False))
        return 0

    eff_out_dir = _default_out_dir(cfg, args.out_dir)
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
            _public_bpw_dry_run_spec(
                spec,
                resolved_preset,
                cfg,
                _cli_arm_overrides(args),
                resolved_unified=resolved_unified,
            )
            if (resolved_preset is not None or resolved_unified is not None)
            else spec
        )
        print(json.dumps(out_spec, indent=2, allow_nan=False))
        return 0

    def _emit_json(payload: dict[str, Any]) -> int:
        pub = _with_public_preset(
            payload,
            resolved_preset,
            cfg,
            _cli_arm_overrides(args),
            resolved_unified=resolved_unified,
        )
        print(json.dumps(pub, indent=2, allow_nan=False))
        return 0

    def _emit_stage_ok(stages: list[str], out_dir: str, **extras: Any) -> int:
        return _emit_json(_build_stage_success_payload(cfg, stages, out_dir, **extras))

    if stage == "allocate" and cfg.allocation.mode == "inline":
        return _emit_json(
            run_inline_allocate(
                cfg,
                out_dir=eff_out_dir,
                costs_dir=args.costs_dir,
                layers=args.layers,
                fisher_summary_json=args.fisher_summary_json,
            )
        )

    try:
        if stage == "experts":
            run_kw: dict[str, Any] = (
                {"stop_after": args.stop_after} if args.stop_after is not None else {}
            )
            res = driver.run_experts(
                cfg,
                out_dir=eff_out_dir,
                layers=args.layers,
                force=args.force,
                acquire_lock=True,
                **run_kw,
            )
            return _emit_stage_ok(
                ["experts"],
                spec["out_dir"],
                total_units=res["total_units"],
                backends=res["backends"],
                **run_kw,
            )

        if stage == "allocate" and cfg.allocation.mode == "repack":
            res = driver.run_repack(
                cfg,
                out_dir=eff_out_dir,
                layers=args.layers,
                acquire_lock=True,
            )
            return _emit_stage_ok(
                ["allocate"],
                spec["out_dir"],
                total_units=res["total_units"],
                backends=res["backends"],
            )

        if stage == "dense":
            sb_info = spec["inprocess_dense"]
            raw_sb_job, raw_sb_out = _raw_dense_paths(eff_out_dir, args.job_dir)
            res = driver.run_stage_b(
                cfg,
                out_dir=raw_sb_out,
                job_dir=raw_sb_job,
                stage_a_dir=args.packed_experts_dir,
                acquire_lock=True,
            )
            return _emit_stage_ok(
                ["dense"],
                spec["out_dir"],
                dense_job_dir=sb_info["job_dir"],
                backends=res["backends"],
            )

        if stage == "all":
            if _uses_atomic_export(cfg):
                return _emit_json(
                    run_v2_atomic_all(
                        cfg,
                        spec,
                        eff_out_dir=eff_out_dir,
                        layers=args.layers,
                        force=args.force,
                        driver_mod=driver,
                    )
                )
            sb_info = spec["inprocess_dense"]
            raw_sb_job, raw_sb_out = _raw_dense_paths(eff_out_dir, args.job_dir)
            with driver.acquire_site_lock(cfg):
                first_stage, backends_all = _run_all_first_stage(
                    cfg,
                    out_dir=eff_out_dir,
                    layers=args.layers,
                    force=args.force,
                    driver_mod=driver,
                )
                res_sb = driver.run_stage_b(
                    cfg,
                    out_dir=raw_sb_out,
                    job_dir=raw_sb_job,
                    stage_a_dir=args.packed_experts_dir,
                    acquire_lock=False,
                )
            return _emit_stage_ok(
                [first_stage, "dense"],
                spec["out_dir"],
                dense_job_dir=sb_info["job_dir"],
                backends=_merge_backends(backends_all, res_sb["backends"]),
            )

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
            return _emit_stage_ok(
                ["export"],
                ex_info["out_dir"],
                verdict=res["stage_d"]["verdict"],
                backends=res["backends"],
            )
    except (driver.LockBusyError, driver.VramBusyError) as exc:
        print(f"{exc}", file=sys.stderr)
        return driver.EXIT_LOCK_BUSY

    raise ValueError(f"unsupported stage {stage!r}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
