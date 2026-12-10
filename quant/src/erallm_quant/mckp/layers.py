"""Per-layer unit resolution, NPZ validation, and `allocate_layer` / `allocate_layers`."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from erallm_quant.config import check_not_tmp, check_read_path

from .costs import (
    INFEASIBLE_COST,
    MAX_GROUPS_PER_LAYER,
    CostSpec,
    EnvelopeSpec,
    LayerPlan,
    _require_finite_array,
    _require_finite_scalar,
    _require_strict_int,
    _resolve_and_check_read_file,
    _resolve_envelope_arg,
    apply_pool_mask,
    combine_costs,
    compute_robust_layer_costs,
    pair_grid_def,
)
from .solver import (
    enforce_max_groups_mckp,
    envelope_mask,
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def resolve_units_vector(
    *,
    n_layers: int,
    units_per_layer: int | None = None,
    units_by_layer: Sequence[int] | None = None,
    units_by_layer_json: str | Path | None = None,
    pairs: tuple[tuple[int, int], ...] | None = None,
    require_file: bool = True,
    allowed_read_roots: Iterable[str | Path] = (),
    allow_prefix: bool = False,
) -> list[int] | None:
    """Resolve per-layer unit budgets from uniform int, explicit list, or plan JSON with optional pairs check."""
    n_l = _require_strict_int(n_layers, "n_layers", min_val=1)
    if units_per_layer is not None:
        return [_require_strict_int(units_per_layer, "units_per_layer", min_val=0)] * n_l
    if units_by_layer is not None:
        ubl = [
            _require_strict_int(u, f"units_by_layer[{i}]", min_val=0)
            for i, u in enumerate(units_by_layer)
        ]
        if allow_prefix:
            if len(ubl) < n_l:
                raise ValueError(f"units_by_layer len {len(ubl)} < n_layers={n_l}")
            return ubl[:n_l]
        if len(ubl) != n_l:
            raise ValueError(f"units_by_layer len {len(ubl)} != n_layers={n_l}")
        return ubl
    if units_by_layer_json is not None:
        p = check_read_path(
            check_not_tmp(units_by_layer_json), allowed_read_roots, "units_by_layer_json"
        )
        if not p.is_file():
            if require_file:
                raise FileNotFoundError(f"missing units_by_layer_json: {p}")
            return None
        obj = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or not isinstance(obj.get("units_by_layer"), list):
            raise ValueError(
                f"units_by_layer_json {p} must be a JSON object with a 'units_by_layer' list"
            )
        ubl = [
            _require_strict_int(u, f"units_by_layer[{i}]", min_val=0)
            for i, u in enumerate(obj["units_by_layer"])
        ]
        if pairs is not None and "pairs" in obj:
            raw_pairs = obj["pairs"]
            if not isinstance(raw_pairs, list):
                raise ValueError(f"units_by_layer_json {p}: 'pairs' must be a list")
            plan_pairs: set[tuple[int, int]] = set()
            for i, r in enumerate(raw_pairs):
                if not isinstance(r, (list, tuple)) or len(r) != 2:
                    raise ValueError(
                        f"units_by_layer_json {p}: pairs[{i}] must be a 2-element list, got {r!r}"
                    )
                plan_pairs.add(
                    (
                        _require_strict_int(r[0], f"units_by_layer_json.pairs[{i}][0]", min_val=0),
                        _require_strict_int(r[1], f"units_by_layer_json.pairs[{i}][1]", min_val=0),
                    )
                )
            if plan_pairs != {tuple(int(x) for x in r) for r in pairs}:
                raise ValueError(
                    f"units_by_layer_json pairs {sorted(plan_pairs)} mismatch grid {list(pairs)}"
                )
        if allow_prefix:
            if len(ubl) < n_l:
                raise ValueError(f"units_by_layer len {len(ubl)} < n_layers={n_l}")
            return ubl[:n_l]
        if len(ubl) != n_l:
            raise ValueError(f"units_by_layer len {len(ubl)} != n_layers={n_l}")
        return ubl
    if require_file:
        raise ValueError("specify units_per_layer, units_by_layer, or units_by_layer_json")
    return None


def resolve_units_by_layer(
    cfg: Any,
    *,
    require_file: bool = False,
    check_pairs: bool = False,
    allowed_read_roots: Iterable[str | Path] | None = None,
    allow_prefix: bool = False,
) -> list[int] | None:
    """Resolve per-layer unit vector from a RecipeConfig-like object."""
    e = cfg.experts
    pairs = pair_grid_def(e.pair_grid)[0] if check_pairs else None
    roots = (
        getattr(cfg, "site_allowed_read_roots", ())
        if allowed_read_roots is None
        else allowed_read_roots
    )
    return resolve_units_vector(
        n_layers=cfg.n_layers,
        units_per_layer=e.units_per_layer,
        units_by_layer=e.units_by_layer,
        units_by_layer_json=e.units_by_layer_json,
        pairs=pairs,
        require_file=require_file,
        allowed_read_roots=roots,
        allow_prefix=allow_prefix,
    )


def _extract_costs_arrays(
    npz_or_arrays: str | Path | Mapping[str, Any],
    *,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, tuple[tuple[int, int], ...]]:
    if isinstance(npz_or_arrays, (str, Path)):
        real = _resolve_and_check_read_file(npz_or_arrays, allowed_read_roots, label="costs file")
        with np.load(real, allow_pickle=False) as z:
            return _extract_costs_arrays(z)
    e_in = _require_finite_array(np.asarray(npz_or_arrays["e_in"]), "e_in")
    e_ood = _require_finite_array(np.asarray(npz_or_arrays["e_ood"]), "e_ood")
    sig_in = _require_finite_scalar(float(npz_or_arrays["sig_in"]), "sig_in")
    sig_ood = _require_finite_scalar(float(npz_or_arrays["sig_ood"]), "sig_ood")
    counts = _require_finite_array(
        np.asarray(npz_or_arrays["expert_tok_counts"]), "expert_tok_counts"
    )
    pairs_arr = np.asarray(npz_or_arrays["pairs"])
    if (
        pairs_arr.ndim != 2
        or pairs_arr.shape[1] != 2
        or not np.issubdtype(pairs_arr.dtype, np.integer)
    ):
        raise ValueError(
            f"costs pairs array must be integer [P, 2], got shape={pairs_arr.shape}, dtype={pairs_arr.dtype}"
        )
    full_pairs = tuple((int(r[0]), int(r[1])) for r in pairs_arr)
    return e_in, e_ood, sig_in, sig_ood, counts, full_pairs


def _read_checked_npz_and_sha(
    path: str | Path,
    allowed_read_roots: Sequence[str | Path] | None = None,
    *,
    label: str = "costs file",
) -> tuple[
    tuple[np.ndarray, np.ndarray, float, float, np.ndarray, tuple[tuple[int, int], ...]], str
]:
    real = _resolve_and_check_read_file(path, allowed_read_roots, label=label)
    raw_bytes = real.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
        arrays = _extract_costs_arrays(z)
    return arrays, digest


def _allocate_layer_from_arrays(
    arrays: tuple[np.ndarray, np.ndarray, float, float, np.ndarray, tuple[tuple[int, int], ...]],
    grid_name: str,
    target_units: int,
    *,
    spec: CostSpec,
    eff_env: EnvelopeSpec | None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    layer_idx: int | None = None,
) -> LayerPlan:
    e_in, e_ood, sig_in, sig_ood, counts, full_pairs = arrays
    active_pairs = pair_grid_def(grid_name)[0]
    c_new, c_diag = compute_robust_layer_costs(
        e_in,
        e_ood,
        sig_in,
        sig_ood,
        counts,
        full_pairs,
        active_pairs,
        mode=spec.cost_mode,
        gamma=spec.gamma,
        lam_rob=spec.lam_rob,
        pen2=spec.pen2,
        n_floor=spec.n_floor,
        trim_lo=spec.trim_lo,
        trim_hi=spec.trim_hi,
        winsor_q=spec.winsor_q,
        lam_ood_orig=spec.lam_ood,
    )

    masked_entries = 0
    env_comps: dict[str, list[int]] | None = None
    if eff_env is not None:
        orig_full = combine_costs(e_in, e_ood, sig_in, sig_ood, lam_ood=eff_env.lam_ood)
        u_run: int | None
        if isinstance(eff_env.units_run, (tuple, list)):
            if layer_idx is None:
                raise ValueError("layer_idx is required when envelope.units_run is per-layer")
            u_run = _require_strict_int(
                eff_env.units_run[layer_idx], f"envelope.units_run[{layer_idx}]", min_val=0
            )
        else:
            u_run = (
                _require_strict_int(eff_env.units_run, "envelope.units_run", min_val=0)
                if eff_env.units_run is not None
                else None
            )
        env_max_g = _require_strict_int(eff_env.max_groups, "envelope.max_groups", min_val=1)
        env_comps = envelope_mask(
            orig_full,
            full_pairs,
            eff_env.pool_u_range,
            units_run=u_run,
            max_groups=env_max_g,
        )
        c_solve, masked_entries = apply_pool_mask(c_new, active_pairs, env_comps)
    else:
        c_solve = c_new

    target_i = _require_strict_int(target_units, "target_units", min_val=0)
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    choices, opt_cost, ng = enforce_max_groups_mckp(
        c_solve,
        active_pairs,
        target_i,
        max_groups=max_g,
    )
    if eff_env is not None and opt_cost >= INFEASIBLE_COST * 0.5:
        raise RuntimeError(f"pool-masked MCKP hit infeasible entry (opt_cost={opt_cost})")

    return LayerPlan(
        choices=[(int(p[0]), int(p[1])) for p in choices],
        opt_cost=float(opt_cost),
        n_groups=int(ng),
        cost_matrix=c_solve,
        cost_diag=c_diag,
        masked_entries=int(masked_entries),
        envelope_components=env_comps,
    )


def allocate_layer(
    npz_or_arrays: str | Path | Mapping[str, Any],
    grid_name: str,
    target_units: int,
    *,
    cost: CostSpec | None = None,
    envelope: EnvelopeSpec | str | None = None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    layer_idx: int | None = None,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> LayerPlan:
    """Solve single-layer MCKP allocation in-process from mckp_costs npz or array mapping."""
    target_i = _require_strict_int(target_units, "target_units", min_val=0)
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    spec = cost if cost is not None else CostSpec()
    eff_env = _resolve_envelope_arg(spec, envelope)
    arrays = _extract_costs_arrays(npz_or_arrays, allowed_read_roots=allowed_read_roots)
    return _allocate_layer_from_arrays(
        arrays,
        grid_name,
        target_i,
        spec=spec,
        eff_env=eff_env,
        max_groups=max_g,
        layer_idx=layer_idx,
    )


def allocate_layers(
    costs_dir: str | Path,
    layers: Sequence[int],
    grid_name: str,
    units_by_layer: Sequence[int] | int,
    *,
    cost: CostSpec | None = None,
    envelope: EnvelopeSpec | str | None = None,
    max_groups: int = MAX_GROUPS_PER_LAYER,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> dict[int, tuple[LayerPlan, str]]:
    """Solve per-layer MCKP across selected layers from `<costs_dir>/mckp_costs_L{l:02d}.npz`."""
    max_g = _require_strict_int(max_groups, "max_groups", min_val=1)
    if isinstance(units_by_layer, (bool, np.bool_, float, np.floating)):
        _require_strict_int(units_by_layer, "units_by_layer", min_val=0)
    spec = cost if cost is not None else CostSpec()
    eff_env = _resolve_envelope_arg(spec, envelope)
    cdir = Path(costs_dir).expanduser()
    eff_roots: Sequence[str | Path] = (
        allowed_read_roots if allowed_read_roots is not None else (cdir.resolve(strict=False),)
    )
    out: dict[int, tuple[LayerPlan, str]] = {}
    for l_idx in layers:
        l_i = _require_strict_int(l_idx, "layers", min_val=0)
        cp = cdir / f"mckp_costs_L{l_i:02d}.npz"
        arrays, digest = _read_checked_npz_and_sha(cp, eff_roots, label=f"costs file L{l_i:02d}")
        raw_u = (
            units_by_layer if isinstance(units_by_layer, (int, np.integer)) else units_by_layer[l_i]
        )
        target_u = _require_strict_int(raw_u, f"units_by_layer[{l_i}]", min_val=0)
        plan = _allocate_layer_from_arrays(
            arrays,
            grid_name,
            target_u,
            spec=spec,
            eff_env=eff_env,
            max_groups=max_g,
            layer_idx=l_i,
        )
        out[l_i] = (plan, digest)
    return out
