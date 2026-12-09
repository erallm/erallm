"""Pool preflight/load helpers and in-process repack driver (`run_repack`)."""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant import hessian, kernels, mckp, trellis
from erallm_quant._deps import require_torch
from erallm_quant.config import (
    RecipeConfig,
    check_not_tmp,
    check_read_path,
    check_write_path_strict,
    validate_safe_component,
)

from .env_lock import (
    _atomic_write_json,
    _scoped_inproc_env,
    _sha256_file,
    acquire_site_lock,
)
from .experts_stage import (
    _normalize_layers_arg,
    _pack_verify_save_wave3_layer,
)

POOL_FORMAT = "wave3_env_pool_v1"
_UNSET: Any = object()


def _npz_member_shape(z: Any, key: str) -> tuple[int, ...]:
    with z.zip.open(key + ".npy") as f:
        ver = np.lib.format.read_magic(f)
        hdr = (
            np.lib.format.read_array_header_1_0(f)
            if ver == (1, 0)
            else np.lib.format.read_array_header_2_0(f)
        )
    return tuple(int(x) for x in hdr[0])


def _pool_npz_path(pool_dir: Path, l_idx: int, pool_rec: dict[str, Any]) -> Path | None:
    canon = f"pool_L{l_idx:02d}.npz"
    return (pool_dir / canon) if str(pool_rec.get("pool_file", "")) == canon else None


def pool_missing_for_choices(
    pool_rec: dict[str, Any], l_idx: int, choices: Sequence[tuple[int, int]]
) -> list[dict[str, Any]]:
    comps = {
        name: {mckp._require_strict_int(e, f"pool.components[{name!r}]", min_val=0) for e in exs}
        for name, exs in pool_rec.get("components", {}).items()
    }
    miss: list[dict[str, Any]] = []
    for e, (kg, kd) in enumerate(choices):
        lack = [nm for nm in (f"gu{int(kg)}", f"d{int(kd)}") if e not in comps.get(nm, ())]
        if lack:
            miss.append(
                {"layer": int(l_idx), "expert": int(e), "pair": [int(kg), int(kd)], "missing": lack}
            )
    return miss


def pool_npz_preflight(
    pool_dir: Path,
    l_idx: int,
    pool_rec: dict[str, Any],
    choices: Sequence[tuple[int, int]],
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> list[dict[str, Any]]:
    pp = _pool_npz_path(pool_dir, l_idx, pool_rec)
    if pp is None:
        return [{"layer": int(l_idx), "expert": None, "pair": None, "missing": ["pool_npz_sha256"]}]
    pp_real = check_read_path(pp, allowed_read_roots, f"pool_L{l_idx:02d}.npz")
    if not pp_real.is_file() or _sha256_file(pp_real) != pool_rec.get("pool_sha256"):
        return [{"layer": int(l_idx), "expert": None, "pair": None, "missing": ["pool_npz_sha256"]}]
    n_exp = len(choices)
    miss: list[dict[str, Any]] = []
    with np.load(pp_real, allow_pickle=False) as z:
        files = set(z.files)
        if "format" not in files or str(z["format"]) != POOL_FORMAT:
            return [{"layer": int(l_idx), "expert": None, "pair": None, "missing": ["pool_format"]}]
        comp_ok: dict[str, set[int] | None] = {}

        def _comp(name: str, k: int, nms: tuple[str, ...]) -> set[int] | None:
            if name in comp_ok:
                return comp_ok[name]
            keys = [f"{name}__experts", f"{name}__ck"] + [
                f"{nm}{k}__{part}" for nm in nms for part in ("words", "suh", "svh")
            ]
            res: set[int] | None = None
            if all(kk in files for kk in keys):
                exs = np.asarray(z[f"{name}__experts"])
                n = int(exs.shape[0]) if exs.ndim == 1 else -1
                ok = (
                    n > 0
                    and bool(np.all(np.diff(exs) > 0))
                    and int(exs[0]) >= 0
                    and int(exs[-1]) < n_exp
                )
                if ok:
                    shp = {kk: _npz_member_shape(z, kk) for kk in keys[1:]}
                    ok = shp[f"{name}__ck"] == (n, 2) and all(
                        len(v) >= 1 and v[0] == n for v in shp.values()
                    )
                    if ok and nms == ("g", "u"):
                        ok = all(
                            shp[f"g{k}__{pt}"] == shp[f"u{k}__{pt}"]
                            for pt in ("words", "suh", "svh")
                        )
                if ok:
                    res = {int(x) for x in exs}
            comp_ok[name] = res
            return res

        for e, (kg, kd) in enumerate(choices):
            lack: list[str] = []
            for name, k, nms in (
                (f"gu{int(kg)}", int(kg), ("g", "u")),
                (f"d{int(kd)}", int(kd), ("d",)),
            ):
                rows = _comp(name, k, nms)
                if rows is None:
                    lack.append(f"{name}:arrays")
                elif e not in rows:
                    lack.append(f"{name}:row")
            if lack:
                miss.append(
                    {
                        "layer": int(l_idx),
                        "expert": int(e),
                        "pair": [int(kg), int(kd)],
                        "missing": lack,
                    }
                )
    return miss


def load_pool_layer_for_choices(
    pool_dir: Path,
    l_idx: int,
    choices: Sequence[tuple[int, int]],
    *,
    allowed_read_roots: Iterable[str | Path] = (),
) -> tuple[
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    pp_real = check_read_path(
        pool_dir / f"pool_L{l_idx:02d}.npz", allowed_read_roots, f"pool_L{l_idx:02d}.npz"
    )
    n_exp = len(choices)
    words: dict[tuple[str, int], np.ndarray] = {}
    suh: dict[tuple[str, int], np.ndarray] = {}
    svh: dict[tuple[str, int], np.ndarray] = {}
    ck_gu = np.zeros((n_exp, 2), dtype=np.int64)
    ck_dn = np.zeros((n_exp, 2), dtype=np.int64)
    with np.load(pp_real, allow_pickle=False) as z:
        if str(z["format"]) != POOL_FORMAT:
            raise RuntimeError(f"pool L{l_idx:02d}: format {str(z['format'])!r} != {POOL_FORMAT}")
        need: dict[str, list[int]] = {}
        for e, (kg, kd) in enumerate(choices):
            need.setdefault(f"gu{int(kg)}", []).append(e)
            need.setdefault(f"d{int(kd)}", []).append(e)
        for name, es in need.items():
            key = f"{name}__experts"
            if key not in z.files:
                raise RuntimeError(
                    f"pool L{l_idx:02d}: component {name} absent (experts {es[:8]}...)"
                )
            exs = np.asarray(z[key], dtype=np.int64)
            es_a = np.asarray(es, dtype=np.int64)
            pos = np.searchsorted(exs, es_a)
            ok = (pos < exs.size) & (exs[np.minimum(pos, exs.size - 1)] == es_a)
            if not ok.all():
                raise RuntimeError(
                    f"pool L{l_idx:02d}: component {name} lacks experts {es_a[~ok][:8].tolist()}"
                )
            kind, k = ("gu", int(name[2:])) if name.startswith("gu") else ("d", int(name[1:]))
            (ck_gu if kind == "gu" else ck_dn)[es_a] = np.asarray(z[f"{name}__ck"])[pos]
            for nm in ("g", "u") if kind == "gu" else ("d",):
                for part, st in (("words", words), ("suh", suh), ("svh", svh)):
                    src = z[f"{nm}{k}__{part}"]
                    dst = np.zeros((n_exp, *src.shape[1:]), dtype=src.dtype)
                    dst[es_a] = src[pos]
                    st[(nm, k)] = dst
    return words, suh, svh, ck_gu, ck_dn


def run_repack(
    cfg: RecipeConfig,
    *,
    out_dir: str | Path,
    layers: Sequence[int] | str | None = None,
    arm_name: str | None = None,
    acquire_lock: bool = False,
    dry_run: bool = False,
    run_cuda_gate0: bool = True,
) -> dict[str, Any]:
    """Run fail-closed QE-01 robust MCKP repack from an envelope pool fully in process (in-process)."""
    if cfg.allocation.mode != "repack" or cfg.allocation.source is None:
        raise ValueError(
            f"driver.run_repack requires allocation.mode='repack' with source, got {cfg.allocation.mode!r}"
        )

    eff_arm = validate_safe_component(arm_name if arm_name is not None else cfg.name, "name")
    forbidden = cfg.forbidden_write_roots()
    allowed_w = cfg.site_allowed_write_roots
    allowed_r = cfg.site_allowed_read_roots
    cand_root = cfg.launch.candidate_root
    out_p = check_write_path_strict(
        out_dir,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name="out_dir",
    )
    arm_dir = check_write_path_strict(
        out_p / "arms" / eff_arm,
        candidate_root=cand_root,
        allowed_write_roots=allowed_w,
        forbidden_roots=forbidden,
        field_name="arm_dir",
    )
    # Fail closed before opening/creating any subdir if codes/, marks/, or mckp_costs/ is a symlink or escapes roots.
    for sub_nm in ("codes", "marks", "mckp_costs"):
        check_write_path_strict(
            arm_dir / sub_nm,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            field_name=f"arm_dir/{sub_nm}",
        )
    src_p = check_read_path(check_not_tmp(cfg.allocation.source), allowed_r, "allocation.source")
    pool_dir = check_read_path(src_p / "pool", allowed_r, "allocation.source/pool")
    costs_dir = check_read_path(src_p / "mckp_costs", allowed_r, "allocation.source/mckp_costs")

    with contextlib.ExitStack() as _run_stack:
        if acquire_lock and not dry_run:
            _run_stack.enter_context(acquire_site_lock(cfg))

        t0 = time.perf_counter()
        n_layers = int(cfg.n_layers)
        sel_layers = _normalize_layers_arg(layers, n_layers) or list(range(n_layers))
        grid: tuple[tuple[int, int], ...] = tuple(
            (int(p[0]), int(p[1])) for p in mckp.pair_grid_def(cfg.experts.pair_grid)[0]
        )
        units_by_layer = mckp.resolve_units_by_layer(cfg, require_file=True, check_pairs=True)
        assert units_by_layer is not None
        cost_spec = cfg.allocation.cost
        arm_dir.mkdir(parents=True, exist_ok=True)

        plan: dict[int, dict[str, Any]] = {}
        missing: list[dict[str, Any]] = []
        tot_changed = 0
        b2_param_list: list[float] = []
        b2_exp_list: list[float] = []

        for l_idx in sel_layers:
            cp = check_read_path(
                costs_dir / f"mckp_costs_L{l_idx:02d}.npz",
                allowed_r,
                f"mckp_costs_L{l_idx:02d}.npz",
            )
            if not cp.is_file():
                raise FileNotFoundError(f"missing costs file: {cp}")
            c_sha = _sha256_file(cp)
            jp = check_read_path(
                pool_dir / f"pool_L{l_idx:02d}.json", allowed_r, f"pool_L{l_idx:02d}.json"
            )
            if not jp.is_file() or (
                (not dry_run) and not (pool_dir / f"pool_L{l_idx:02d}.npz").is_file()
            ):
                missing.append(
                    {"layer": int(l_idx), "expert": None, "pair": None, "missing": ["pool_file"]}
                )
                continue
            prec = json.loads(jp.read_text(encoding="utf-8"))
            if c_sha != prec.get("costs_sha256"):
                raise RuntimeError(
                    f"L{l_idx:02d}: costs sha256 {c_sha[:12]} != pool costs_sha256 {str(prec.get('costs_sha256'))[:12]}"
                )
            comps_map = {
                k: {mckp._require_strict_int(e, f"pool.components[{k!r}]", min_val=0) for e in v}
                for k, v in prec.get("components", {}).items()
            }

            with np.load(cp, allow_pickle=False) as z:
                fpairs = tuple((int(r[0]), int(r[1])) for r in np.asarray(z["pairs"]))
                c_orig, _ = mckp.compute_robust_layer_costs(
                    z["e_in"],
                    z["e_ood"],
                    float(z["sig_in"]),
                    float(z["sig_ood"]),
                    z["expert_tok_counts"],
                    fpairs,
                    grid,
                    mode="orig",
                )
                c_new, c_diag = mckp.compute_robust_layer_costs(
                    z["e_in"],
                    z["e_ood"],
                    float(z["sig_in"]),
                    float(z["sig_ood"]),
                    z["expert_tok_counts"],
                    fpairs,
                    grid,
                    mode=str(cost_spec.cost_mode),
                    gamma=float(cost_spec.gamma),
                    lam_rob=float(cost_spec.lam_rob),
                    pen2=float(cost_spec.pen2),
                    n_floor=float(cost_spec.n_floor),
                    winsor_q=(
                        float(cost_spec.winsor_q) if cost_spec.winsor_q is not None else None
                    ),
                )
            ch_orig, _, _ = mckp.enforce_max_groups_mckp(
                c_orig, grid, int(units_by_layer[l_idx]), max_groups=int(cfg.experts.max_groups)
            )
            masked_cnt = 0
            if cfg.allocation.pool_mask:
                c_solve, masked_cnt = mckp.apply_pool_mask(c_new, grid, comps_map)
            else:
                c_solve = c_new
            choices, opt_cost, ng = mckp.enforce_max_groups_mckp(
                c_solve, grid, int(units_by_layer[l_idx]), max_groups=int(cfg.experts.max_groups)
            )
            if opt_cost >= mckp.INFEASIBLE_COST * 0.5:
                raise RuntimeError(
                    f"L{l_idx:02d}: pool-masked MCKP hit infeasible entry (opt_cost={opt_cost})"
                )

            l_miss = pool_missing_for_choices(prec, l_idx, choices)
            if (not l_miss) and (not dry_run):
                l_miss = pool_npz_preflight(
                    pool_dir, l_idx, prec, choices, allowed_read_roots=allowed_r
                )
            missing.extend(l_miss)

            n_chg = sum(1 for a, b in zip(ch_orig, choices, strict=True) if a != b)
            tot_changed += n_chg
            b2_p = mckp.layer_2bit_param_share(choices)
            b2_e = mckp.layer_2bit_expert_share(choices)
            b2_param_list.append(b2_p)
            b2_exp_list.append(b2_e)
            plan[l_idx] = {
                "choices": [tuple(int(x) for x in p) for p in choices],
                "opt_cost": float(opt_cost),
                "n_groups": int(ng),
                "n_changed_vs_orig": int(n_chg),
                "masked_entries": int(masked_cnt),
                "b2_param_share": round(b2_p, 6),
                "b2_expert_share": round(b2_e, 6),
                "cost_diag": c_diag,
                "pool_rec": prec,
                "costs_sha256": c_sha,
            }

        if missing:
            mp = arm_dir / "repack_missing.json"
            _atomic_write_json(
                mp,
                {"n_missing": len(missing), "missing": missing},
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
            )
            raise RuntimeError(
                f"repack_robust fail-closed: {len(missing)} missing components; see {mp}"
            )

        if dry_run:
            summary = {
                "mode": "repack-robust-dry-run",
                "prototype": "QE-01_robust_mckp",
                "arm_name": eff_arm,
                "pair_grid": str(cfg.experts.pair_grid),
                "cost_mode": str(cost_spec.cost_mode),
                "gamma": float(cost_spec.gamma),
                "lam_rob": float(cost_spec.lam_rob),
                "pen2": float(cost_spec.pen2),
                "winsor_q": (float(cost_spec.winsor_q) if cost_spec.winsor_q is not None else None),
                "n_layers": len(sel_layers),
                "total_units": int(sum(units_by_layer[l_idx] for l_idx in sel_layers)),
                "total_changed_experts": int(tot_changed),
                "mean_2b_param_share": round(float(np.mean(b2_param_list)), 6),
                "max_2b_param_share": round(float(max(b2_param_list)), 6),
                "mean_2b_expert_share": round(float(np.mean(b2_exp_list)), 6),
                "max_groups_actual": int(max(plan[l_idx]["n_groups"] for l_idx in sel_layers)),
                "pool_misses": 0,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "backends": kernels.backend_usage_delta(kernels.get_backend_usage()),
            }
            _atomic_write_json(
                arm_dir / "repack_dryrun_summary.json",
                summary,
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
            )
            return summary

        torch = require_torch()

        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "cfg.device='cuda' requested for in-process repack, but CUDA is unavailable"
            )
        dev = torch.device(cfg.device)
        hessian.enforce_tf32_off(torch)
        _run_stack.enter_context(_scoped_inproc_env(cfg, is_cuda=(dev.type == "cuda")))

        if dev.type == "cuda" and run_cuda_gate0:
            trellis.verify_fastvit_and_pack_gate(
                dev, n_tiles=256, backend="cuda", allowed_cache_roots=cfg.site_allowed_cache_roots
            )
        be_before = kernels.get_backend_usage()

        check_write_path_strict(
            arm_dir / "quant_experts_summary.json",
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
            field_name="quant_experts_summary.json",
        ).unlink(missing_ok=True)
        layer_summaries: dict[str, Any] = {}
        for l_idx in sel_layers:
            pl = plan[l_idx]
            prec = pl["pool_rec"]
            words, suh, svh, ck_gu, ck_dn = load_pool_layer_for_choices(
                pool_dir, l_idx, pl["choices"], allowed_read_roots=allowed_r
            )
            sample_g = next(v for (nm, _), v in suh.items() if nm == "g")
            sample_sv = next(v for (nm, _), v in svh.items() if nm == "g")
            d_hid = int(sample_g.shape[-1])
            d_inter = int(sample_sv.shape[-1])
            rec = _pack_verify_save_wave3_layer(
                out_p,
                eff_arm,
                l_idx,
                pl["choices"],
                int(units_by_layer[l_idx]),
                words,
                suh,
                svh,
                None,
                None,
                dev,
                extra_meta={
                    "repack_from_pool": str(pool_dir),
                    "repack_prototype": "QE-01_robust_mckp",
                    "pool_resume_fingerprint": prec.get("resume_fingerprint"),
                    "opt_mckp_cost": round(pl["opt_cost"], 6),
                    "cost_mode": str(cost_spec.cost_mode),
                    "gamma": float(cost_spec.gamma),
                    "lam_rob": float(cost_spec.lam_rob),
                    "pen2": float(cost_spec.pen2),
                    "winsor_q": (
                        float(cost_spec.winsor_q) if cost_spec.winsor_q is not None else None
                    ),
                    "n_changed_vs_orig": pl["n_changed_vs_orig"],
                    "b2_param_share": pl["b2_param_share"],
                    "pair_grid": str(cfg.experts.pair_grid),
                },
                d_hid=d_hid,
                d_inter=d_inter,
                max_groups=int(cfg.experts.max_groups),
                ref_checksums=(ck_gu, ck_dn),
                candidate_root=cand_root,
                allowed_write_roots=allowed_w,
                forbidden_roots=forbidden,
            )
            del words, suh, svh
            cp_out = arm_dir / "codes" / f"codes_L{l_idx:02d}.npz"
            layer_summaries[f"L{l_idx:02d}"] = {
                "used_units": rec["used_units"],
                "n_groups": pl["n_groups"],
                "opt_mckp_cost": round(pl["opt_cost"], 6),
                "n_changed_vs_orig": pl["n_changed_vs_orig"],
                "b2_param_share": pl["b2_param_share"],
                "codes_sha256": str(rec.get("codes_sha256") or _sha256_file(cp_out)),
                "resume_fingerprint": prec.get("resume_fingerprint"),
                "costs_sha256": prec.get("costs_sha256"),
            }

        wrote_provenance_summary = False
        src_qs_p = pool_dir.parent / "quant_experts_summary.json"
        if (
            len(sel_layers) == n_layers
            and set(sel_layers) == set(range(n_layers))
            and src_qs_p.is_file()
        ):
            src_qs = json.loads(
                check_read_path(src_qs_p, allowed_r, "quant_experts_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            src_layers = src_qs.get("layers") if isinstance(src_qs, dict) else None
            if (
                isinstance(src_qs, dict)
                and src_qs.get("mode") == "quant-experts"
                and src_qs.get("selected_layers") is None
                and isinstance(src_layers, dict)
            ):
                all_bound = all(
                    isinstance(src_layers.get(f"L{l_idx:02d}"), dict)
                    and not src_layers[f"L{l_idx:02d}"].get("skipped")
                    and src_layers[f"L{l_idx:02d}"].get("resume_fingerprint")
                    == plan[l_idx]["pool_rec"].get("resume_fingerprint")
                    and src_layers[f"L{l_idx:02d}"].get("costs_sha256")
                    == plan[l_idx]["pool_rec"].get("costs_sha256")
                    for l_idx in range(n_layers)
                )
                if all_bound:
                    qs_out = {
                        "mode": "repack-experts-robust",
                        "prototype": "QE-01_robust_mckp",
                        "arm_name": eff_arm,
                        "pair_grid": str(cfg.experts.pair_grid),
                        "calib_seqs_total": src_qs.get("calib_seqs_total"),
                        "calib_digest": src_qs.get("calib_digest"),
                        "bf16_source_sig": src_qs.get("bf16_source_sig"),
                        "h_in_mode": src_qs.get("h_in_mode"),
                        "yaqa_fisher": bool(src_qs.get("yaqa_fisher", False)),
                        "safe_yaqa": bool(src_qs.get("safe_yaqa", True)),
                        "cs_svh": bool(src_qs.get("cs_svh", False)),
                        "cs_mode": src_qs.get("cs_mode"),
                        "polish_scales": bool(src_qs.get("polish_scales", True)),
                        "chain_quant_gu_to_dn": bool(src_qs.get("chain_quant_gu_to_dn", True)),
                        "sequential_quant_path": bool(src_qs.get("sequential_quant_path", False)),
                        "seq_base_sig": src_qs.get("seq_base_sig"),
                        "seq_stage_b_sig": src_qs.get("seq_stage_b_sig"),
                        "comp_alpha_max": float(src_qs.get("comp_alpha_max", 0.0)),
                        "impl": src_qs.get("impl"),
                        "selected_layers": None,
                        "repacked_from_pool": str(pool_dir),
                        "repacked_from_arm": src_qs.get("arm_name"),
                        "repacked_from_sequential_pool": bool(
                            src_qs.get("sequential_quant_path", False)
                        ),
                        "cost_mode": str(cost_spec.cost_mode),
                        "gamma": float(cost_spec.gamma),
                        "lam_rob": float(cost_spec.lam_rob),
                        "pen2": float(cost_spec.pen2),
                        "total_units": int(sum(units_by_layer[l_idx] for l_idx in sel_layers)),
                        "total_changed_experts": int(tot_changed),
                        "mean_2b_param_share": round(float(np.mean(b2_param_list)), 6),
                        "layers": layer_summaries,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "tf32": False,
                    }
                    _atomic_write_json(
                        arm_dir / "quant_experts_summary.json",
                        qs_out,
                        candidate_root=cand_root,
                        allowed_write_roots=allowed_w,
                        forbidden_roots=forbidden,
                    )
                    wrote_provenance_summary = True

        summary = {
            "mode": "repack-experts-robust",
            "prototype": "QE-01_robust_mckp",
            "arm_name": eff_arm,
            "pool_dir": str(pool_dir),
            "costs_dir": str(costs_dir),
            "pair_grid": str(cfg.experts.pair_grid),
            "cost_mode": str(cost_spec.cost_mode),
            "gamma": float(cost_spec.gamma),
            "lam_rob": float(cost_spec.lam_rob),
            "pen2": float(cost_spec.pen2),
            "total_units": int(sum(units_by_layer[l_idx] for l_idx in sel_layers)),
            "total_changed_experts": int(tot_changed),
            "mean_2b_param_share": round(float(np.mean(b2_param_list)), 6),
            "max_2b_param_share": round(float(max(b2_param_list)), 6),
            "provenance_summary_written": bool(wrote_provenance_summary),
            "layers": layer_summaries,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "tf32": False,
        }
        _atomic_write_json(
            arm_dir / "repack_summary.json",
            summary,
            candidate_root=cand_root,
            allowed_write_roots=allowed_w,
            forbidden_roots=forbidden,
        )
        backends = kernels.backend_usage_delta(be_before)
        return {**summary, "backends": backends}
