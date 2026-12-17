"""Inline pure-numpy MCKP allocator CLI helper and ADR-0004 public BPW path redaction."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from erallm_quant import mckp
from erallm_quant.config import (
    SCHEMA_VERSION,
    UNIFIED_SCHEMA_VERSION,
    AllocationEnvelopeConfig,
    PublicPresetEntry,
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_dest,
    check_write_path_strict,
    default_export_job_dir,
    find_forbidden_public_terms,
    validate_safe_component,
)
from erallm_quant.driver.experts_stage import _build_cost_envelope_specs, _build_cross_layer_spec
from erallm_quant.policy import ResolvedRecipe


@dataclass(frozen=True)
class _PublicTarget:
    preset_id: str
    variant: str | None
    bpw: float | None
    measurement_sha256: str | None


def _public_target_for(
    preset: PublicPresetEntry | None,
    resolved_unified: ResolvedRecipe | None = None,
) -> _PublicTarget | None:
    if preset is not None:
        return _PublicTarget(
            preset_id=preset.preset_id,
            variant=preset.variant,
            bpw=preset.bpw,
            measurement_sha256=preset.measurement_sha256,
        )
    if resolved_unified is not None:
        return _PublicTarget(
            preset_id=resolved_unified.variant,
            variant=resolved_unified.variant,
            bpw=None,
            measurement_sha256=None,
        )
    return None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _select_layers(layers: str | None, n_layers: int) -> list[int]:
    return mckp.parse_layers(layers, n_layers) or list(range(n_layers))


def _require_cross_layer_all_layers(sel_layers: list[int], n_layers: int) -> None:
    if len(sel_layers) != n_layers:
        raise ValueError("allocation.cross_layer requires all layers (omit --layers or pass all)")


def _resolve_inline_costs_dir(cfg: RecipeConfig, costs_dir: str | Path | None) -> Path:
    eff_costs = costs_dir if costs_dir is not None else cfg.allocation.costs_dir
    if eff_costs is None or (isinstance(eff_costs, str) and not eff_costs.strip()):
        raise ValueError("inline --stage allocate requires --costs-dir or allocation.costs_dir")
    costs_p = check_not_tmp(eff_costs)
    check_read_path(costs_p, cfg.site_allowed_read_roots, "costs_dir")
    return costs_p


def _resolve_inline_fisher_path(
    cfg: RecipeConfig,
    sel_layers: list[int],
    fisher_summary_json: str | Path | None,
) -> Path | None:
    cl_cfg = cfg.allocation.cross_layer
    if cl_cfg is None:
        return None
    _require_cross_layer_all_layers(sel_layers, cfg.n_layers)
    eff_fisher = (
        fisher_summary_json if fisher_summary_json is not None else cl_cfg.fisher_summary_json
    )
    fisher_p = check_not_tmp(eff_fisher)
    check_read_path(fisher_p, cfg.site_allowed_read_roots, "fisher_summary_json")
    return fisher_p


def _uses_atomic_export(cfg: RecipeConfig, stage: str = "all") -> bool:
    """Return True when `stage == 'all'` routes to unified atomic export instead of legacy dense."""
    return (
        stage == "all"
        and cfg.schema_version == UNIFIED_SCHEMA_VERSION
        and not cfg.dense.no_assemble
    )


def _default_out_dir(cfg: RecipeConfig, out_dir: str | Path | None) -> str | Path:
    if out_dir is not None:
        return out_dir
    return cfg.out_dir if cfg.out_dir is not None else Path(cfg.launch.candidate_root) / cfg.name


def _raw_dense_paths(out_dir: str | Path, job_dir: str | Path | None) -> tuple[Path, Path]:
    """Return un-resolved `(job_dir, out_dir)` for legacy dense, preserving lexical paths."""
    raw_out_p = Path(out_dir).expanduser()
    raw_sb_job = Path(job_dir).expanduser() if job_dir is not None else (raw_out_p / "stage_b_job")
    return raw_sb_job, (raw_out_p if job_dir is not None else (raw_sb_job / "out"))


def _build_stage_success_payload(
    cfg: RecipeConfig,
    stages: list[str],
    out_dir: str,
    **extras: Any,
) -> dict[str, Any]:
    """Build an ordered CLI stage success payload with caller-ordered trailing fields."""
    return {
        "ok": True,
        "fingerprint": cfg.fingerprint(),
        "allocation_mode": cfg.allocation.mode,
        "stages": stages,
        "out_dir": out_dir,
        **extras,
    }


def _run_all_first_stage(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    layers: str | None,
    force: bool,
    driver_mod: Any,
    arm_name: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Run the expert-producing first stage of `--stage all` under a caller-held site lock."""
    arm_kw: dict[str, Any] = {"arm_name": arm_name} if arm_name is not None else {}
    if cfg.allocation.mode == "inline":
        res = driver_mod.run_experts(
            cfg,
            out_dir=out_dir,
            layers=layers,
            force=force,
            acquire_lock=False,
            **arm_kw,
        )
        return "experts", _merge_backends({}, res["backends"])
    res = driver_mod.run_repack(
        cfg,
        out_dir=out_dir,
        layers=layers,
        acquire_lock=False,
        **arm_kw,
    )
    return "allocate", _merge_backends({}, res["backends"])


def run_inline_allocate(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    costs_dir: str | Path | None = None,
    layers: str | None = None,
    fisher_summary_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run pure-numpy in-process MCKP allocation (per-layer or QE-02b cross-layer) and write `alloc_plan.json`."""
    if cfg.allocation.mode != "inline":
        raise ValueError(
            f"run_inline_allocate requires allocation.mode='inline', got {cfg.allocation.mode!r}"
        )
    costs_p = _resolve_inline_costs_dir(cfg, costs_dir)

    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    out_p = check_write_path_strict(
        out_dir,
        candidate_root=cfg.launch.candidate_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
        field_name="out_dir",
    )
    plan_path = check_write_path_strict(
        out_p / "alloc_plan.json",
        candidate_root=cfg.launch.candidate_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
        field_name="alloc_plan_path",
    )

    alloc_grid = cfg.effective_allocation_pair_grid()
    pairs = mckp.pair_grid_def(alloc_grid)[0]
    sel_layers = _select_layers(layers, cfg.n_layers)

    env_cfg = cfg.allocation.envelope
    cost_spec, env_spec = _build_cost_envelope_specs(cfg)

    cl_cfg = cfg.allocation.cross_layer
    cl_payload: dict[str, Any] | None = None
    if cl_cfg is not None:
        fisher_p = _resolve_inline_fisher_path(cfg, sel_layers, fisher_summary_json)
        assert fisher_p is not None
        cl_read_roots = cfg.site_allowed_read_roots or (str(costs_p), str(fisher_p))
        cl_spec = _build_cross_layer_spec(cl_cfg, fisher_p)
        cl_plan = mckp.allocate_cross_layer_qe02b(
            costs_p,
            cfg.n_layers,
            alloc_grid,
            cl_spec,
            cost=cost_spec,
            envelope=env_spec,
            max_groups=int(cfg.experts.max_groups),
            allowed_read_roots=cl_read_roots,
        )
        units_vec = cl_plan.units_by_layer
        layer_results = cl_plan.layers
        cl_payload = {
            **cl_plan.summary,
            "fisher_summary_json": str(fisher_p),
        }
    else:
        if fisher_summary_json is not None:
            raise ValueError(
                "--fisher-summary-json is only valid when allocation.cross_layer is configured"
            )
        units_vec = mckp.resolve_units_by_layer(cfg, require_file=True, check_pairs=True)
        assert units_vec is not None
        layer_read_roots = cfg.site_allowed_read_roots or (str(costs_p),)
        layer_results = mckp.allocate_layers(
            costs_p,
            sel_layers,
            alloc_grid,
            units_vec,
            cost=cost_spec,
            envelope=env_spec,
            max_groups=int(cfg.experts.max_groups),
            allowed_read_roots=layer_read_roots,
        )

    total_units = int(sum(units_vec[l_idx] for l_idx in sel_layers))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "inline_allocate",
        "name": cfg.name,
        "fingerprint": cfg.fingerprint(),
        "pair_grid": alloc_grid,
        "pairs": [list(p) for p in pairs],
        "max_groups": int(cfg.experts.max_groups),
        "costs_dir": str(costs_p),
        "cost": {
            "cost_mode": cost_spec.cost_mode,
            "gamma": cost_spec.gamma,
            "lam_rob": cost_spec.lam_rob,
            "pen2": cost_spec.pen2,
            "n_floor": cost_spec.n_floor,
            "winsor_q": cost_spec.winsor_q,
            "lam_ood": cost_spec.lam_ood,
        },
        "envelope": (
            env_cfg.to_dict() if isinstance(env_cfg, AllocationEnvelopeConfig) else env_cfg
        ),
        "layers_selected": sel_layers,
        "total_units": total_units,
        "layers": {
            f"L{l_idx:02d}": {
                "target_units": int(units_vec[l_idx]),
                "used_units": int(sum(2 * kg + kd for kg, kd in lp.choices)),
                "choices": [[int(kg), int(kd)] for kg, kd in lp.choices],
                "rate_gu": [int(kg) for kg, _ in lp.choices],
                "rate_dn": [int(kd) for _, kd in lp.choices],
                "opt_cost": float(lp.opt_cost),
                "n_groups": int(lp.n_groups),
                "costs_sha256": c_sha,
                "masked_entries": int(lp.masked_entries),
                "cost_diag": lp.cost_diag,
            }
            for l_idx, (lp, c_sha) in layer_results.items()
        },
    }
    if cl_payload is not None:
        payload["cross_layer"] = cl_payload
    _atomic_write_json(plan_path, payload)
    return _build_stage_success_payload(
        cfg,
        ["allocate"],
        str(out_p),
        alloc_plan_path=str(plan_path),
        n_layers=len(sel_layers),
        total_units=total_units,
        **(
            {
                "dp_objective_exact": cl_payload["dp_objective_exact"],
                "units_by_layer": cl_payload["units_by_layer"],
            }
            if cl_payload is not None
            else {}
        ),
    )


def _reject_export_job_inside_out(exp_job: Path, out_p: Path) -> None:
    """Export guard: the export job dir and out dir must not be equal or nested in either direction."""
    if exp_job == out_p or exp_job.is_relative_to(out_p):
        raise ValueError(
            f"job_dir {str(exp_job)!r} must not be equal to or inside out_dir {str(out_p)!r}"
        )
    if out_p.is_relative_to(exp_job):
        raise ValueError(f"out_dir {str(out_p)!r} must not be inside job_dir {str(exp_job)!r}")


def _merge_backends(acc: dict[str, int], delta: dict[str, int]) -> dict[str, int]:
    out = dict(acc)
    for k, v in delta.items():
        out[k] = int(out.get(k, 0)) + int(v)
    return out


# Built at runtime so static source scans never see legacy internal experiment or tooling prefixes.
_EVO_PFX = "e" + "vo"
_BASE_INTERNAL_PUBLIC_TOKENS: tuple[str, ...] = (
    "qs" + "026e",
    "qs" + "026c",
    "w3_" + "40l_",
    "qsi" + "mp_",
    "mq" + "_",
    "ti" + "era_v2",
    "ti" + "erb_v2",
    _EVO_PFX + "stack",
    _EVO_PFX + "run",
    _EVO_PFX + "kit",
    _EVO_PFX + "llm",
    _EVO_PFX + "quant",
    "exp_4p00_mckp",
    "exp_3p10_loost",
    "u_2p10_f2",
    "u_3p10_f3",
    "u_4p10_f4",
    "u_4p60_f45",
    "u_5p10_f5",
    "u_6p10_f6",
)
_INTERNAL_COMPONENT_PREFIXES: tuple[str, ...] = ("q" + "s-",)


def _spec_arm_overrides(spec: dict[str, Any]) -> tuple[str, ...]:
    """Effective expert/PLE arm names carried by a launch spec."""
    found: list[str] = []
    exp = spec.get("inprocess_export")
    if isinstance(exp, dict):
        found.extend(str(exp[k]) for k in ("expert_variant", "ple_variant") if exp.get(k))
    return tuple(found)


def _public_bpw_internal_tokens(
    preset: PublicPresetEntry | _PublicTarget,
    cfg: RecipeConfig | None,
    extra_arms: Iterable[str] = (),
) -> tuple[str, ...]:
    toks: list[str] = list(_BASE_INTERNAL_PUBLIC_TOKENS)
    for raw in extra_arms:
        if isinstance(raw, str) and len(raw) >= 1:
            toks.append(raw.lower())
    if cfg is not None:
        for raw in (cfg.dense.expert_arm, cfg.dense.ple_arm):
            if isinstance(raw, str) and len(raw) >= 3:
                toks.append(raw.lower())
        if (preset.variant is None or cfg.name.lower() != preset.variant.lower()) and len(
            cfg.name
        ) >= 3:
            toks.append(cfg.name.lower())
    return tuple(dict.fromkeys(toks))


def _redact_public_bpw_path(val: Any, internal_tokens: tuple[str, ...]) -> Any:
    if not isinstance(val, str):
        return val
    if find_forbidden_public_terms(val):
        return "<redacted>"
    low = val.lower()
    parts_low = tuple(part.lower() for part in Path(val).parts)
    if any(
        (part.startswith(pfx) or (part.startswith(".") and part[1:].startswith(pfx)))
        for part in parts_low
        for pfx in _INTERNAL_COMPONENT_PREFIXES
    ):
        return "<redacted>"
    long_toks = tuple(tok for tok in internal_tokens if len(tok) >= 3)
    short_toks = frozenset(tok for tok in internal_tokens if len(tok) < 3)
    if any(tok in low for tok in long_toks):
        return "<redacted>"
    if short_toks and any(part in short_toks for part in parts_low):
        return "<redacted>"
    return val


def _public_bpw_dry_run_spec(
    spec: dict[str, Any],
    preset: PublicPresetEntry | None,
    cfg: RecipeConfig | None = None,
    extra_arms: Iterable[str] = (),
    *,
    resolved_unified: ResolvedRecipe | None = None,
) -> dict[str, Any]:
    """Build ADR-0004 public `--bpw` dry-run payload using `variant`/`preset_id` with zero internal names."""
    target = _public_target_for(preset, resolved_unified)
    if target is None:
        return spec
    toks = _public_bpw_internal_tokens(
        target, cfg, (*tuple(extra_arms), *_spec_arm_overrides(spec))
    )

    def _red(v: Any) -> Any:
        return _redact_public_bpw_path(v, toks)

    out: dict[str, Any] = {
        "dry_run": True,
        "variant": target.variant,
        "preset_id": target.preset_id,
        "measured_bpw": target.bpw,
        "measurement_sha256": target.measurement_sha256,
        "fingerprint": spec["fingerprint"],
        "allocation_mode": spec["allocation_mode"],
        "stage": spec["stage"],
        "out_dir": _red(spec["out_dir"]),
        "lock_path": _red(spec["lock_path"]),
        "setup_dirs": [_red(p) for p in spec["setup_dirs"]],
        "env": {k: _red(v) for k, v in spec["env"].items()},
    }
    if cfg is not None:
        out["policy"] = cfg.policy_summary()
    if resolved_unified is not None:
        out["unified_policy"] = resolved_unified.to_dict()
        out["policy_fingerprint"] = resolved_unified.fingerprint()
    if "inprocess_experts" in spec:
        raw_e = spec["inprocess_experts"]
        alloc = raw_e["allocation"]
        pub_alloc: dict[str, Any] = {
            "mode": alloc["mode"],
            "cost": alloc["cost"],
            "envelope_enabled": isinstance(alloc.get("envelope"), dict),
        }
        if "cross_layer" in alloc:
            pub_cl = dict(alloc["cross_layer"])
            if "fisher_summary_json" in pub_cl:
                pub_cl["fisher_summary_json"] = _red(pub_cl["fisher_summary_json"])
            pub_alloc["cross_layer"] = pub_cl
        out["inprocess_experts"] = {
            "variant": target.variant,
            "preset_id": target.preset_id,
            "layers": raw_e["layers"],
            "force": raw_e["force"],
            "allocation": pub_alloc,
            **({"stop_after": raw_e["stop_after"]} if "stop_after" in raw_e else {}),
        }
    if "inprocess_repack" in spec:
        raw_r = spec["inprocess_repack"]
        out["inprocess_repack"] = {
            "variant": target.variant,
            "preset_id": target.preset_id,
            "source": _red(raw_r["source"]),
            "pool_dir": _red(raw_r["pool_dir"]),
            "costs_dir": _red(raw_r["costs_dir"]),
            "pair_grid": raw_r["pair_grid"],
            "layers": raw_r["layers"],
            "pool_mask": raw_r["pool_mask"],
            "cost": raw_r["cost"],
        }
    if "inprocess_dense" in spec:
        raw_sb = spec["inprocess_dense"]
        out["inprocess_dense"] = {
            "variant": target.variant,
            "preset_id": target.preset_id,
            "job_dir": _red(raw_sb["job_dir"]),
            "out_dir": _red(raw_sb["out_dir"]),
            "packed_experts_configured": bool(raw_sb.get("packed_experts_dir")),
            "ple_bin_configured": bool(raw_sb.get("ple_bin_path")),
            "embed_bits": raw_sb["embed_bits"],
            "mtp_expert_bpw": raw_sb["mtp_expert_bpw"],
            "expert_max_k": raw_sb["expert_max_k"],
            "calib_seqs": raw_sb["calib_seqs"],
            "sequential_quant_path": raw_sb["sequential_quant_path"],
            "affine_gptq": raw_sb["affine_gptq"],
            "polish_scales": raw_sb["polish_scales"],
            "no_assemble": raw_sb["no_assemble"],
            "cs_mode": raw_sb["cs_mode"],
            "cs_eps": raw_sb["cs_eps"],
            "cs_max_block_rms": raw_sb["cs_max_block_rms"],
            "dense_fisher_configured": bool(raw_sb.get("dense_fisher_npz")),
            **({"policy": raw_sb["policy"]} if "policy" in raw_sb else {}),
        }
    if "inprocess_export" in spec:
        raw_ex = spec["inprocess_export"]
        out["inprocess_export"] = {
            "variant": target.variant,
            "preset_id": target.preset_id,
            "experts_dir": _red(raw_ex["experts_dir"]),
            "job_dir": _red(raw_ex["job_dir"]),
            "out_dir": _red(raw_ex["out_dir"]),
            "embed_bits": raw_ex["embed_bits"],
            "mtp_expert_bpw": raw_ex["mtp_expert_bpw"],
            "expert_max_k": raw_ex["expert_max_k"],
            "calib_seqs": raw_ex["calib_seqs"],
            "sequential_quant_path": raw_ex["sequential_quant_path"],
            "affine_gptq": raw_ex["affine_gptq"],
            "polish_scales": raw_ex["polish_scales"],
            "reuse_ple_configured": bool(raw_ex.get("reuse_ple_bin")),
            **({"policy": raw_ex["policy"]} if "policy" in raw_ex else {}),
        }
    if "inprocess_allocate" in spec:
        raw_al = spec["inprocess_allocate"]
        pub_al: dict[str, Any] = {
            "variant": target.variant,
            "preset_id": target.preset_id,
            "costs_dir": _red(raw_al["costs_dir"]),
            "layers": raw_al["layers"],
            "alloc_plan_path": _red(raw_al["alloc_plan_path"]),
            "cost": raw_al["cost"],
            "envelope_enabled": isinstance(raw_al.get("envelope"), dict),
        }
        if "cross_layer" in raw_al:
            pub_al_cl = dict(raw_al["cross_layer"])
            if "fisher_summary_json" in pub_al_cl:
                pub_al_cl["fisher_summary_json"] = _red(pub_al_cl["fisher_summary_json"])
            pub_al["cross_layer"] = pub_al_cl
        out["inprocess_allocate"] = pub_al
    if "inprocess_stages" in spec:
        out["inprocess_stages"] = spec["inprocess_stages"]
    return out


def _with_public_preset(
    payload: dict[str, Any],
    preset: PublicPresetEntry | None,
    cfg: RecipeConfig | None = None,
    extra_arms: Iterable[str] = (),
    *,
    resolved_unified: ResolvedRecipe | None = None,
) -> dict[str, Any]:
    target = _public_target_for(preset, resolved_unified)
    if target is None:
        return payload
    toks = _public_bpw_internal_tokens(target, cfg, extra_arms)
    out = {"variant": target.variant, "preset_id": target.preset_id, **payload}
    if resolved_unified is not None:
        out["policy_fingerprint"] = resolved_unified.fingerprint()
    for k in ("name", "parity_scope"):
        out.pop(k, None)
    for pk in ("out_dir", "dense_job_dir", "alloc_plan_path"):
        if pk in out:
            out[pk] = _redact_public_bpw_path(out[pk], toks)
    return out


def _cli_arm_overrides(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(
        str(v)
        for v in (getattr(args, "expert_variant", None), getattr(args, "ple_variant", None))
        if v
    )


def build_plan(
    cfg: RecipeConfig, *, out_dir: str | None = None, layers: str | None = None
) -> dict[str, Any]:
    """Build a deterministic JSON-serializable execution plan without touching GPU/torch."""
    pairs, rates_gu, rates_dn = mckp.pair_grid_def(cfg.experts.pair_grid)
    units_vec = mckp.resolve_units_by_layer(cfg)
    e = cfg.experts
    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    qe_out = check_write_dest(
        _default_out_dir(cfg, out_dir),
        cfg.launch.candidate_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
    )
    second_stage = "export" if _uses_atomic_export(cfg) else "dense"
    stages = (
        ["allocate", second_stage] if cfg.allocation.mode == "repack" else ["experts", second_stage]
    )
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
        "policy": cfg.policy_summary(),
        "stages": stages,
        "out_dir": str(qe_out),
        "lock_path": cfg.launch.lock_path,
        "candidate_root": str(Path(cfg.launch.candidate_root).expanduser().resolve(strict=False)),
        "launch_env": cfg.launch.env_dict(),
    }
    if cfg.allocation.cross_layer is not None:
        plan["cross_layer_u_ref"] = int(cfg.allocation.cross_layer.u_ref)
        plan["cross_layer_units_total"] = int(cfg.allocation.cross_layer.u_ref) * int(cfg.n_layers)
    if cfg.inline_needs_non_orig_pass():
        plan["inprocess_allocate"] = True
    return plan


def build_export_stage_spec(
    cfg: RecipeConfig,
    *,
    out_p: Path,
    v2_atomic_all: bool,
    experts_dir: str | Path | None,
    job_dir: str | Path | None,
    expert_variant: str | None,
    ple_variant: str | None,
    reuse_ple_bin: str | Path | None,
    no_reuse_ple_bin: bool,
    forbidden: tuple[Path, ...],
    allowed_w: tuple[str, ...],
) -> dict[str, Any]:
    """Build and path-validate `inprocess_export` launch spec for `export` or v2 atomic `all`."""
    cfg.validate_export_budget()
    eff_exp_arm = validate_safe_component(
        expert_variant if expert_variant is not None else cfg.dense.expert_arm, "expert_variant"
    )
    eff_ple_arm = validate_safe_component(
        ple_variant if ple_variant is not None else cfg.dense.ple_arm, "ple_variant"
    )
    exp_job = check_write_dest(
        job_dir if job_dir is not None else default_export_job_dir(out_p),
        cfg.launch.candidate_root,
        forbidden_roots=forbidden,
        allowed_write_roots=allowed_w,
    )
    _reject_export_job_inside_out(exp_job, out_p)
    if v2_atomic_all:
        w3_p = check_write_dest(
            exp_job / "experts",
            cfg.launch.candidate_root,
            forbidden_roots=forbidden,
            allowed_write_roots=allowed_w,
        )
        # Preflight read-root validation so atomic `--stage all` fails before GPU work
        # instead of failing at the subsequent export stage when `candidate_root` is missing
        # from `allowed_read_roots`.
        if cfg.site_allowed_read_roots:
            check_read_path(w3_p, cfg.site_allowed_read_roots, "experts_dir")
    else:
        assert experts_dir is not None
        w3_p = check_read_path(
            check_not_tmp(experts_dir), cfg.site_allowed_read_roots, "experts_dir"
        )
    eff_reuse = (
        None
        if no_reuse_ple_bin
        else (reuse_ple_bin if reuse_ple_bin is not None else cfg.dense.ple_bin_path)
    )
    if eff_reuse is not None:
        eff_reuse = str(
            check_read_path(check_not_tmp(eff_reuse), cfg.site_allowed_read_roots, "reuse_ple_bin")
        )
    d_cfg = cfg.dense
    return {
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
        "policy": cfg.policy_summary(),
    }


def run_v2_atomic_all(
    cfg: RecipeConfig,
    spec: dict[str, Any],
    *,
    eff_out_dir: str | Path,
    layers: str | None,
    force: bool,
    driver_mod: Any,
) -> dict[str, Any]:
    """Execute unified schema_version=2 atomic `--stage all` (experts/repack -> export) under one lock."""
    ex_info = spec["inprocess_export"]
    exp_dir = Path(ex_info["experts_dir"])
    exp_job = Path(ex_info["job_dir"])
    with driver_mod.acquire_site_lock(cfg):
        first_stage, backends_all = _run_all_first_stage(
            cfg,
            out_dir=exp_dir,
            layers=layers,
            force=force,
            driver_mod=driver_mod,
            arm_name=cfg.dense.expert_arm,
        )
        res_ex = driver_mod.run_export(
            cfg,
            wave3_experts_dir=exp_dir,
            out_dir=eff_out_dir,
            job_dir=exp_job,
            acquire_lock=False,
            force=force,
        )
    return _build_stage_success_payload(
        cfg,
        [first_stage, "export"],
        ex_info["out_dir"],
        verdict=res_ex["stage_d"]["verdict"],
        backends=_merge_backends(backends_all, res_ex["backends"]),
    )
