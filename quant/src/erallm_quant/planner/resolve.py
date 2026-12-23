"""Exact integer/Fraction zero-profile budget resolver across MoE+PLE, MoE, and dense models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from erallm_quant.config.guards import GRID_9PAIR_GU4TO6_DN4TO6, GRID_17PAIR_GU2TO5_DN2TO6

from .inventory import ExpertGroupSpec, ModelInventory, TensorEntry
from .payload import (
    TRELLIS_DIVISOR,
    dense_matrix_bytes,
    expert_scale_bytes,
    expert_unit_bytes,
    header_reserve_bytes,
    ple_bytes,
    raw_bytes,
)
from .sites import allowed_dense_codecs
from .solve import BudgetInfeasibleError

RESOLVER_VERSION: str = "gate2_v1"
MAX_UNDERSHOOT_BPW: Fraction = Fraction(1, 20)  # 0.05 bpw
MIN_EXPERT_K: Fraction = Fraction(5, 2)  # 2.5 bits
RICH_TIER_K: Fraction = Fraction(9, 2)  # 4.5 bits
PLE_HEADROOM_K: Fraction = Fraction(1, 2)  # 0.5 bits
PLE_CANDIDATE_BITS: tuple[int, ...] = (6, 5, 4, 3)
_NON_FINITE_STRS: frozenset[str] = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


@dataclass(frozen=True)
class ResolvedBudget:
    """Exact rational/integer budget resolution output for a `ModelInventory`."""

    target_bpw: Fraction
    disk_budget_bytes: int
    achieved_bytes: int
    achieved_bpw: Fraction
    min_bpw: Fraction
    max_bpw: Fraction
    max_achieved_bpw: Fraction
    tier: str
    ple_bits: int | None
    lm_head_codec: str | None
    embed_codec: str
    embed_bits: int | None
    embed_group_size: int | None
    trunk_codecs: tuple[str, ...]
    aux_codecs: tuple[str, ...] | None
    root_aux_codec: str | None
    mtp_expert_k: int | None
    units_by_layer: tuple[int, ...] | None
    expert_avg_bits: Fraction | None
    pair_grid: str
    byte_breakdown: dict[str, int]
    codec_demotions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _ScalarSite:
    lean_codec: str | None = None
    rich_codec: str | None = None
    lean_b: int = 0
    rich_b: int = 0

    def bytes_for(self, codec: str | None) -> int:
        if codec is None:
            return 0
        return self.rich_b if codec == self.rich_codec else self.lean_b


@dataclass(frozen=True)
class _LayeredSite:
    present: bool
    lean_codecs: tuple[str, ...]
    rich_codecs: tuple[str, ...]
    lean_bytes: tuple[int, ...]
    rich_bytes: tuple[int, ...]

    def bytes_for(self, chosen: tuple[str, ...]) -> int:
        return sum(
            self.rich_bytes[i] if chosen[i] == self.rich_codecs[i] else self.lean_bytes[i]
            for i in range(len(chosen))
        )


@dataclass(frozen=True)
class _SiteBytes:
    fixed_raw_b: int
    embed_codec: str
    embed_bits: int | None
    embed_gs: int | None
    embed_b: int
    mtp_dense_b: int
    hdr_reserve_b: int
    fixed_total: int
    lm_head: _ScalarSite
    root_aux: _ScalarSite
    trunk: _LayeredSite
    aux: _LayeredSite
    demotions: tuple[dict[str, Any], ...]


def parse_target_bpw(bpw: float | int | str | Fraction) -> Fraction:
    """Convert `bpw` into an exact positive `Fraction` without float drift."""
    if isinstance(bpw, bool):
        raise ValueError(f"target bpw must be a positive finite number, got bool {bpw!r}")
    if isinstance(bpw, Fraction):
        val = bpw
    elif isinstance(bpw, int):
        val = Fraction(bpw)
    elif isinstance(bpw, float):
        if not math.isfinite(bpw):
            raise ValueError(f"target bpw must be finite, got {bpw!r}")
        val = Fraction(str(bpw))
    elif isinstance(bpw, str):
        s = bpw.strip()
        if not s or len(s) > 128 or s.lower() in _NON_FINITE_STRS:
            raise ValueError(f"target bpw must be a finite number, got {bpw!r}")
        if ("e" in s or "E" in s) and "/" not in s:
            try:
                f_sci = float(s)
            except ValueError as exc:
                raise ValueError(f"invalid target bpw {bpw!r}") from exc
            if not math.isfinite(f_sci) or f_sci <= 0.0:
                raise ValueError(f"target bpw must be a positive finite number, got {bpw!r}")
        try:
            val = Fraction(s)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"invalid target bpw {bpw!r}") from exc
    else:
        raise ValueError(f"unsupported target bpw type {type(bpw).__name__}: {bpw!r}")
    if val <= 0:
        raise ValueError(f"target bpw must be > 0, got {bpw!r}")
    try:
        f_val = float(val)
    except OverflowError as exc:
        raise ValueError(f"target bpw must be a finite number, got {bpw!r}") from exc
    if not math.isfinite(f_val) or f_val <= 0.0:
        raise ValueError(f"target bpw must be a positive finite number, got {bpw!r}")
    return val


def _fmt(val: Fraction) -> str:
    try:
        f_val = float(val)
    except OverflowError:
        return f"{val.numerator}/{val.denominator}"
    return f"{f_val:.4f}" if math.isfinite(f_val) else f"{val.numerator}/{val.denominator}"


def _outermost_inward_order(n_layers: int) -> list[int]:
    order: list[int] = []
    lo, hi = 0, n_layers - 1
    while lo <= hi:
        order.append(lo)
        if hi != lo:
            order.append(hi)
        lo += 1
        hi -= 1
    return order


def _record_demotion(
    demotions: list[dict[str, Any]],
    site: str,
    requested: str,
    actual: str,
    shapes: list[tuple[int, int]],
) -> None:
    reason = (
        f"matrix dimensions not divisible by {TRELLIS_DIVISOR}"
        if requested == "trellis-w15"
        else "matrix in_dim not divisible by 64"
    )
    demotions.append(
        {
            "site": site,
            "requested": requested,
            "actual": actual,
            "shapes": [list(s) for s in shapes],
            "reason": reason,
        }
    )


def _site_codecs_and_bytes(
    entries: tuple[TensorEntry, ...],
    *,
    site_label: str,
    allow_trellis: bool,
    demotions: list[dict[str, Any]],
) -> tuple[str, str, int, int]:
    shapes = [e.shape_2d for e in entries]
    eligible = allowed_dense_codecs(shapes, affine_group_size=64, allow_trellis=allow_trellis)
    lean = eligible[0]
    rich = ("affine" if "affine" in eligible else "raw") if allow_trellis else "raw"
    expected_lean = "trellis-w15" if allow_trellis else "affine"
    if lean != expected_lean:
        _record_demotion(demotions, site_label, expected_lean, lean, shapes)
    lean_b = sum(
        dense_matrix_bytes(e.shape_2d[0], e.shape_2d[1], lean, dtype=e.dtype) for e in entries
    )
    rich_b = sum(
        dense_matrix_bytes(e.shape_2d[0], e.shape_2d[1], rich, dtype=e.dtype) for e in entries
    )
    return lean, rich, lean_b, rich_b


def _prepare_layered_site(
    layers: tuple[tuple[TensorEntry, ...], ...],
    *,
    prefix: str,
    allow_trellis: bool,
    demotions: list[dict[str, Any]],
) -> _LayeredSite:
    def_l = "trellis-w15" if allow_trellis else "affine"
    def_r = "affine" if allow_trellis else "raw"
    lc_list, rc_list, lb_list, rb_list = [], [], [], []
    for l_idx, entries in enumerate(layers):
        if entries:
            lc, rc, lb, rb = _site_codecs_and_bytes(
                entries,
                site_label=f"{prefix}.{l_idx}",
                allow_trellis=allow_trellis,
                demotions=demotions,
            )
            lc_list.append(lc)
            rc_list.append(rc)
            lb_list.append(lb)
            rb_list.append(rb)
        else:
            lc_list.append(def_l)
            rc_list.append(def_r)
            lb_list.append(0)
            rb_list.append(0)
    return _LayeredSite(
        present=any(bool(xs) for xs in layers),
        lean_codecs=tuple(lc_list),
        rich_codecs=tuple(rc_list),
        lean_bytes=tuple(lb_list),
        rich_bytes=tuple(rb_list),
    )


def _mtp_dense_bytes(entries: tuple[TensorEntry, ...], demotions: list[dict[str, Any]]) -> int:
    total = 0
    for e in entries:
        role = e.subrole or "raw"
        if role == "raw" or len(e.shape) != 2:
            total += raw_bytes(e.shape, e.dtype)
            continue
        actual = allowed_dense_codecs(
            [e.shape_2d], affine_group_size=64, allow_trellis=(role == "trellis-w15")
        )[0]
        if actual != role:
            _record_demotion(demotions, f"mtp_dense:{e.name}", role, actual, [e.shape_2d])
        total += dense_matrix_bytes(e.shape_2d[0], e.shape_2d[1], actual, dtype=e.dtype)
    return total


def _validate_experts_divisible(inventory: ModelInventory) -> None:
    if inventory.has_experts and any(e is None for e in inventory.experts_by_layer):
        dense_layers = [l_idx for l_idx, e in enumerate(inventory.experts_by_layer) if e is None]
        raise ValueError(
            f"hybrid dense/MoE model with non-MoE layer(s) {dense_layers[:8]} is unsupported "
            "by schema_version=3 planner.units_by_layer (requires MoE experts on every layer)"
        )
    if not inventory.has_experts and inventory.has_mtp_experts:
        raise ValueError(
            "dense model with MTP experts is unsupported by zero-profile streaming budget resolution"
        )
    for spec in (*[e for e in inventory.experts_by_layer if e is not None], *inventory.mtp_experts):
        if not spec.trellis_divisible:
            kind = "mtp_experts" if spec.is_mtp else "experts"
            raise ValueError(
                f"{kind} layer {spec.layer_idx} matrix dimensions "
                f"(hidden_size={spec.hidden_size}, intermediate_size={spec.intermediate_size}) "
                f"are not divisible by {TRELLIS_DIVISOR}; unsupported by trellis-w15 expert codec"
            )


def _prepare_site_bytes(inventory: ModelInventory) -> _SiteBytes:
    demotions: list[dict[str, Any]] = []
    embed_shape = inventory.embed.shape_2d
    embed_codec = allowed_dense_codecs([embed_shape], affine_group_size=64, allow_trellis=False)[0]
    if embed_codec != "affine":
        raise ValueError(
            f"embed tensor {inventory.embed.name!r} shape {embed_shape} has input dim "
            f"{embed_shape[1]} not divisible by 64; schema_version=3 requires affine-64 embeddings"
        )
    embed_b = dense_matrix_bytes(
        embed_shape[0],
        embed_shape[1],
        embed_codec,
        dtype=inventory.embed.dtype,
    )
    fixed_raw_b = sum(raw_bytes(e.shape, e.dtype) for e in inventory.fixed)
    mtp_dense_b = _mtp_dense_bytes(inventory.mtp_dense, demotions)
    hdr_reserve_b = header_reserve_bytes(inventory.n_exported_tensors)
    fixed_total = fixed_raw_b + embed_b + mtp_dense_b + inventory.asset_bytes + hdr_reserve_b

    lm_head = (
        _ScalarSite(
            *_site_codecs_and_bytes(
                (inventory.lm_head,),
                site_label="lm_head",
                allow_trellis=True,
                demotions=demotions,
            )
        )
        if inventory.lm_head is not None
        else _ScalarSite()
    )
    root_aux = (
        _ScalarSite(
            *_site_codecs_and_bytes(
                inventory.root_aux,
                site_label="root_aux",
                allow_trellis=False,
                demotions=demotions,
            )
        )
        if inventory.root_aux
        else _ScalarSite()
    )
    trunk = _prepare_layered_site(
        inventory.trunk_by_layer, prefix="trunk_l", allow_trellis=True, demotions=demotions
    )
    aux = _prepare_layered_site(
        inventory.aux_by_layer, prefix="aux_l", allow_trellis=False, demotions=demotions
    )
    return _SiteBytes(
        fixed_raw_b=fixed_raw_b,
        embed_codec=embed_codec,
        embed_bits=8 if embed_codec == "affine" else None,
        embed_gs=64 if embed_codec == "affine" else None,
        embed_b=embed_b,
        mtp_dense_b=mtp_dense_b,
        hdr_reserve_b=hdr_reserve_b,
        fixed_total=fixed_total,
        lm_head=lm_head,
        root_aux=root_aux,
        trunk=trunk,
        aux=aux,
        demotions=tuple(demotions),
    )


def _split_expert_units(
    expert_specs: list[tuple[int, ExpertGroupSpec]],
    rem_exp_bytes: int,
    n_layers: int,
) -> tuple[tuple[int, ...], int] | None:
    """Split remaining expert payload bytes across MoE layers cleanly in exact integers."""
    if rem_exp_bytes < 0:
        return None
    specs_only = [s for _, s in expert_specs]
    unit_b_list = [expert_unit_bytes(s.hidden_size, s.intermediate_size) for s in specs_only]
    if rem_exp_bytes < sum(
        6 * s.num_experts * ub for s, ub in zip(specs_only, unit_b_list, strict=True)
    ):
        return None

    all_same_hi = all(
        (s.hidden_size, s.intermediate_size)
        == (specs_only[0].hidden_size, specs_only[0].intermediate_size)
        for s in specs_only
    )
    units_map: dict[int, int] = {}
    if all_same_hi:
        ub = unit_b_list[0]
        total_e = sum(s.num_experts for s in specs_only)
        u_total = min(rem_exp_bytes // ub, 18 * total_e)
        if u_total < 6 * total_e:
            return None
        cum = 0
        for l_idx, spec in expert_specs:
            nxt = cum + spec.num_experts
            units_map[l_idx] = (nxt * u_total) // total_e - (cum * u_total) // total_e
            cum = nxt
        used_bytes = u_total * ub
    else:
        weights = [s.num_experts * s.hidden_size * s.intermediate_size for s in specs_only]
        w_total = sum(weights)
        cum_w = used_bytes = 0
        for (l_idx, spec), w, ub in zip(expert_specs, weights, unit_b_list, strict=True):
            nxt_w = cum_w + w
            share = (nxt_w * rem_exp_bytes) // w_total - (cum_w * rem_exp_bytes) // w_total
            u_l = min(share // ub, 18 * spec.num_experts)
            units_map[l_idx] = u_l
            used_bytes += u_l * ub
            cum_w = nxt_w
        leftover = rem_exp_bytes - used_bytes
        while True:
            cands = [
                (Fraction(units_map[l_idx], 3 * spec.num_experts), l_idx, ub)
                for (l_idx, spec), ub in zip(expert_specs, unit_b_list, strict=True)
                if units_map[l_idx] < 18 * spec.num_experts and ub <= leftover
            ]
            if not cands:
                break
            cands.sort()
            _, best_l, best_ub = cands[0]
            units_map[best_l] += 1
            used_bytes += best_ub
            leftover -= best_ub

    for l_idx, spec in expert_specs:
        if not (6 * spec.num_experts <= units_map[l_idx] <= 18 * spec.num_experts):
            return None
    if len(units_map) != n_layers:
        raise ValueError("expert units must cover every decoder layer")
    return tuple(units_map[l_idx] for l_idx in range(n_layers)), used_bytes


def _ple_b_for(inventory: ModelInventory, bits: int | None) -> int:
    if inventory.ple is None or bits is None:
        return 0
    return ple_bytes(inventory.ple.total_rows, bits, head_dim=inventory.ple.head_dim)


def _check_achieved(
    inventory: ModelInventory,
    target_bpw: Fraction,
    budget_b: int,
    achieved_bytes: int,
    min_bpw: Fraction,
    max_bpw: Fraction,
) -> Fraction:
    if achieved_bytes > budget_b:
        raise AssertionError(f"internal budget overflow: {achieved_bytes} > {budget_b}")
    achieved_bpw = Fraction(8 * achieved_bytes, inventory.total_params)
    if target_bpw - achieved_bpw > MAX_UNDERSHOOT_BPW:
        raise BudgetInfeasibleError(
            f"target bpw={_fmt(target_bpw)} undershoots by "
            f"{_fmt(target_bpw - achieved_bpw)} bpw (> 0.05; achieved={_fmt(achieved_bpw)}); "
            f"feasible bpw range for {inventory.model_id!r} is [{_fmt(min_bpw)}, {_fmt(max_bpw)}]"
        )
    return achieved_bpw


def _select_recipe_pair_grid(
    inventory: ModelInventory, units_by_layer: tuple[int, ...] | None
) -> str:
    if units_by_layer is None:
        return GRID_17PAIR_GU2TO5_DN2TO6
    b_vals = [
        units_by_layer[l_idx] // (3 * spec.num_experts)
        for l_idx, spec in enumerate(inventory.experts_by_layer)
        if spec is not None
    ]
    return GRID_9PAIR_GU4TO6_DN4TO6 if (b_vals and min(b_vals) >= 5) else GRID_17PAIR_GU2TO5_DN2TO6


def resolve_budget(
    inventory: ModelInventory,
    bpw: float | int | str | Fraction,
) -> ResolvedBudget:
    """Resolve `target bpw` against `inventory` using exact `Fraction` and `int` arithmetic only."""
    target_bpw = parse_target_bpw(bpw)
    _validate_experts_divisible(inventory)
    budget_b = int((target_bpw * inventory.total_params) // 8)
    sb = _prepare_site_bytes(inventory)
    if inventory.has_experts:
        return _resolve_moe(inventory, target_bpw, budget_b, sb)
    return _resolve_dense(inventory, target_bpw, budget_b, sb)


def _resolve_moe(
    inventory: ModelInventory,
    target_bpw: Fraction,
    budget_b: int,
    sb: _SiteBytes,
) -> ResolvedBudget:
    n_params = inventory.total_params
    trunk_lean_b, trunk_rich_b = sum(sb.trunk.lean_bytes), sum(sb.trunk.rich_bytes)
    aux_lean_b, aux_rich_b = sum(sb.aux.lean_bytes), sum(sb.aux.rich_bytes)
    tier_dense_b = {
        "lean": trunk_lean_b + sb.lm_head.lean_b + aux_lean_b + sb.root_aux.lean_b,
        "rich": trunk_rich_b + sb.lm_head.rich_b + aux_rich_b + sb.root_aux.rich_b,
    }
    expert_specs = [
        (l_idx, spec) for l_idx, spec in enumerate(inventory.experts_by_layer) if spec is not None
    ]
    main_scale_b = sum(
        expert_scale_bytes(s.num_experts, s.hidden_size, s.intermediate_size)
        for _, s in expert_specs
    )
    main_bpb = sum(
        3 * s.num_experts * expert_unit_bytes(s.hidden_size, s.intermediate_size)
        for _, s in expert_specs
    )
    mtp_scale_b = sum(
        expert_scale_bytes(s.num_experts, s.hidden_size, s.intermediate_size)
        for s in inventory.mtp_experts
    )
    mtp_bpb = sum(
        3 * s.num_experts * expert_unit_bytes(s.hidden_size, s.intermediate_size)
        for s in inventory.mtp_experts
    )
    total_scales = main_scale_b + mtp_scale_b
    total_bpb = main_bpb + mtp_bpb

    min_ple = 3 if inventory.ple is not None else None
    max_ple = 6 if inventory.ple is not None else None
    b_min = (
        sb.fixed_total
        + tier_dense_b["lean"]
        + _ple_b_for(inventory, min_ple)
        + total_scales
        + (5 * total_bpb + 1) // 2
    )
    b_max = (
        sb.fixed_total
        + tier_dense_b["rich"]
        + _ple_b_for(inventory, max_ple)
        + total_scales
        + 6 * total_bpb
    )
    min_bpw = Fraction(8 * b_min, n_params)
    max_achieved_bpw = Fraction(8 * b_max, n_params)
    max_bpw = max_achieved_bpw + MAX_UNDERSHOOT_BPW

    def _k_avg(tier_name: str, p: int | None) -> Fraction:
        return Fraction(
            budget_b
            - sb.fixed_total
            - tier_dense_b[tier_name]
            - _ple_b_for(inventory, p)
            - total_scales,
            total_bpb,
        )

    if inventory.ple is not None:
        picked = [
            p for p in PLE_CANDIDATE_BITS if _k_avg("lean", p) >= Fraction(p) - PLE_HEADROOM_K
        ]
        ple_bits: int | None = picked[0] if picked else 3
    else:
        ple_bits = None

    tier = "rich" if _k_avg("rich", ple_bits) >= RICH_TIER_K else "lean"
    k_val = _k_avg(tier, ple_bits)
    if k_val < MIN_EXPERT_K:
        raise BudgetInfeasibleError(
            f"target bpw={_fmt(target_bpw)} is below minimum feasible bpw "
            f"(expert avg k={float(k_val):.3f} < 2.5); "
            f"feasible bpw range for {inventory.model_id!r} is [{_fmt(min_bpw)}, {_fmt(max_bpw)}]"
        )

    k_mtp: int | None = min(6, max(2, int(k_val))) if inventory.has_mtp_experts else None
    mtp_exp_payload_b = (k_mtp * mtp_bpb) if k_mtp is not None else 0
    ple_b = _ple_b_for(inventory, ple_bits)
    rem_main_exp = (
        budget_b - sb.fixed_total - tier_dense_b[tier] - ple_b - total_scales - mtp_exp_payload_b
    )
    split = _split_expert_units(expert_specs, rem_main_exp, inventory.n_layers)
    if split is None:
        raise BudgetInfeasibleError(
            f"target bpw={_fmt(target_bpw)} cannot satisfy per-layer expert floor; "
            f"feasible bpw range for {inventory.model_id!r} is [{_fmt(min_bpw)}, {_fmt(max_bpw)}]"
        )
    units_by_layer, main_exp_payload_b = split
    achieved_bytes = (
        sb.fixed_total
        + tier_dense_b[tier]
        + ple_b
        + total_scales
        + mtp_exp_payload_b
        + main_exp_payload_b
    )
    achieved_bpw = _check_achieved(
        inventory, target_bpw, budget_b, achieved_bytes, min_bpw, max_bpw
    )
    is_rich = tier == "rich"
    return ResolvedBudget(
        target_bpw=target_bpw,
        disk_budget_bytes=budget_b,
        achieved_bytes=achieved_bytes,
        achieved_bpw=achieved_bpw,
        min_bpw=min_bpw,
        max_bpw=max_bpw,
        max_achieved_bpw=max_achieved_bpw,
        tier=tier,
        ple_bits=ple_bits,
        lm_head_codec=sb.lm_head.rich_codec if is_rich else sb.lm_head.lean_codec,
        embed_codec=sb.embed_codec,
        embed_bits=sb.embed_bits,
        embed_group_size=sb.embed_gs,
        trunk_codecs=sb.trunk.rich_codecs if is_rich else sb.trunk.lean_codecs,
        aux_codecs=(
            (sb.aux.rich_codecs if is_rich else sb.aux.lean_codecs) if sb.aux.present else None
        ),
        root_aux_codec=sb.root_aux.rich_codec if is_rich else sb.root_aux.lean_codec,
        mtp_expert_k=k_mtp,
        units_by_layer=units_by_layer,
        expert_avg_bits=Fraction(main_exp_payload_b, main_bpb),
        pair_grid=_select_recipe_pair_grid(inventory, units_by_layer),
        byte_breakdown={
            "fixed_raw": sb.fixed_raw_b,
            "embed": sb.embed_b,
            "lm_head": sb.lm_head.rich_b if is_rich else sb.lm_head.lean_b,
            "trunk": trunk_rich_b if is_rich else trunk_lean_b,
            "aux": aux_rich_b if is_rich else aux_lean_b,
            "root_aux": sb.root_aux.rich_b if is_rich else sb.root_aux.lean_b,
            "ple": ple_b,
            "mtp_dense": sb.mtp_dense_b,
            "mtp_experts": mtp_exp_payload_b + mtp_scale_b,
            "experts": main_exp_payload_b + main_scale_b,
            "assets": inventory.asset_bytes,
            "header_reserve": sb.hdr_reserve_b,
            "total": achieved_bytes,
        },
        codec_demotions=sb.demotions,
    )


def _resolve_dense(
    inventory: ModelInventory,
    target_bpw: Fraction,
    budget_b: int,
    sb: _SiteBytes,
) -> ResolvedBudget:
    n_params = inventory.total_params
    b_min = (
        sb.fixed_total
        + sum(sb.trunk.lean_bytes)
        + sb.lm_head.lean_b
        + sum(sb.aux.lean_bytes)
        + sb.root_aux.lean_b
        + _ple_b_for(inventory, 3 if inventory.ple is not None else None)
    )
    b_max = (
        sb.fixed_total
        + sum(sb.trunk.rich_bytes)
        + sb.lm_head.rich_b
        + sum(sb.aux.rich_bytes)
        + sb.root_aux.rich_b
        + _ple_b_for(inventory, 6 if inventory.ple is not None else None)
    )
    min_bpw = Fraction(8 * b_min, n_params)
    max_achieved_bpw = Fraction(8 * b_max, n_params)
    max_bpw = max_achieved_bpw + MAX_UNDERSHOOT_BPW

    if budget_b < b_min:
        raise BudgetInfeasibleError(
            f"target bpw={_fmt(target_bpw)} is below dense lean floor {_fmt(min_bpw)}; "
            f"feasible bpw range for {inventory.model_id!r} is [{_fmt(min_bpw)}, {_fmt(max_bpw)}]"
        )

    order = _outermost_inward_order(inventory.n_layers)

    def _run_upgrade(
        lm_first: bool,
    ) -> tuple[int, tuple[str, ...], tuple[str, ...], str | None, str | None, int | None]:
        t_c, a_c = list(sb.trunk.lean_codecs), list(sb.aux.lean_codecs)
        lm_c, ra_c = sb.lm_head.lean_codec, sb.root_aux.lean_codec
        pb = 3 if inventory.ple is not None else None
        used = b_min

        def _try_scalar(site: _ScalarSite, cur: str | None) -> str | None:
            nonlocal used
            if (
                cur is not None
                and site.rich_codec is not None
                and cur != site.rich_codec
                and used + (site.rich_b - site.lean_b) <= budget_b
            ):
                used += site.rich_b - site.lean_b
                return site.rich_codec
            return cur

        if lm_first:
            lm_c = _try_scalar(sb.lm_head, lm_c)
        for l_idx in order:
            delta = sb.trunk.rich_bytes[l_idx] - sb.trunk.lean_bytes[l_idx]
            if t_c[l_idx] != sb.trunk.rich_codecs[l_idx] and used + delta <= budget_b:
                t_c[l_idx] = sb.trunk.rich_codecs[l_idx]
                used += delta
        if not lm_first:
            lm_c = _try_scalar(sb.lm_head, lm_c)
        if sb.aux.present:
            for l_idx in order:
                delta_a = sb.aux.rich_bytes[l_idx] - sb.aux.lean_bytes[l_idx]
                if a_c[l_idx] != sb.aux.rich_codecs[l_idx] and used + delta_a <= budget_b:
                    a_c[l_idx] = sb.aux.rich_codecs[l_idx]
                    used += delta_a
        ra_c = _try_scalar(sb.root_aux, ra_c)
        if inventory.ple is not None and pb is not None:
            for cand_p in (4, 5, 6):
                delta_p = _ple_b_for(inventory, cand_p) - _ple_b_for(inventory, pb)
                if used + delta_p <= budget_b:
                    used += delta_p
                    pb = cand_p
        return used, tuple(t_c), tuple(a_c), lm_c, ra_c, pb

    best = _run_upgrade(lm_first=False)
    if (
        target_bpw - Fraction(8 * best[0], n_params) > MAX_UNDERSHOOT_BPW
        and sb.lm_head.lean_codec is not None
        and sb.lm_head.rich_codec is not None
        and sb.lm_head.lean_codec != sb.lm_head.rich_codec
    ):
        cand2 = _run_upgrade(lm_first=True)
        if cand2[0] > best[0]:
            best = cand2

    achieved_bytes, trunk_t, aux_t, lm_c, ra_c, ple_bits = best
    achieved_bpw = _check_achieved(
        inventory, target_bpw, budget_b, achieved_bytes, min_bpw, max_bpw
    )
    if trunk_t == sb.trunk.lean_codecs and lm_c == sb.lm_head.lean_codec:
        tier = "lean"
    elif trunk_t == sb.trunk.rich_codecs and lm_c == sb.lm_head.rich_codec:
        tier = "rich"
    else:
        tier = "mixed"

    return ResolvedBudget(
        target_bpw=target_bpw,
        disk_budget_bytes=budget_b,
        achieved_bytes=achieved_bytes,
        achieved_bpw=achieved_bpw,
        min_bpw=min_bpw,
        max_bpw=max_bpw,
        max_achieved_bpw=max_achieved_bpw,
        tier=tier,
        ple_bits=ple_bits,
        lm_head_codec=lm_c,
        embed_codec=sb.embed_codec,
        embed_bits=sb.embed_bits,
        embed_group_size=sb.embed_gs,
        trunk_codecs=trunk_t,
        aux_codecs=aux_t if sb.aux.present else None,
        root_aux_codec=ra_c,
        mtp_expert_k=None,
        units_by_layer=None,
        expert_avg_bits=None,
        pair_grid=GRID_17PAIR_GU2TO5_DN2TO6,
        byte_breakdown={
            "fixed_raw": sb.fixed_raw_b,
            "embed": sb.embed_b,
            "lm_head": sb.lm_head.bytes_for(lm_c),
            "trunk": sb.trunk.bytes_for(trunk_t),
            "aux": sb.aux.bytes_for(aux_t) if sb.aux.present else 0,
            "root_aux": sb.root_aux.bytes_for(ra_c),
            "ple": _ple_b_for(inventory, ple_bits),
            "mtp_dense": sb.mtp_dense_b,
            "mtp_experts": 0,
            "experts": 0,
            "assets": inventory.asset_bytes,
            "header_reserve": sb.hdr_reserve_b,
            "total": achieved_bytes,
        },
        codec_demotions=sb.demotions,
    )


__all__ = [
    "MAX_UNDERSHOOT_BPW",
    "MIN_EXPERT_K",
    "PLE_CANDIDATE_BITS",
    "PLE_HEADROOM_K",
    "RESOLVER_VERSION",
    "RICH_TIER_K",
    "ResolvedBudget",
    "parse_target_bpw",
    "resolve_budget",
]
