"""Unified single-recipe quantization policy resolver (`ResolvedRecipe`, `resolve_recipe`).

Maps a target public BPW (ADR-0004 whole-checkpoint bits-per-parameter) and model geometry to one
immutable, deterministic policy specification without variant-name branches.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .config.guards import (
    GRID_4PAIR_GU5TO6_DN5TO6,
    GRID_5PAIR_GU4TO5_DN4TO6,
    GRID_9PAIR_GU2TO4_DN2TO4,
    GRID_9PAIR_GU3TO5_DN4TO6,
    PAIR_GRID_PAIRS,
    PROD_MAX_GROUPS,
    PROD_N_LAYERS,
    UNIFIED_SCHEMA_VERSION,
    VALID_AUX_CODECS,
    VALID_LM_HEAD_CODECS,
    VALID_NORM_CONVENTIONS,
    VALID_PLE_BITS,
    VALID_TRUNK_CODECS,
    _is_finite_num,
    _is_int,
    _req,
)

# Exact Qwen4-35B-A3B total parameter count from ADR-0004 (`bpw = 8 * (shard + ple) / TOTAL_PARAMS`).
QWEN4_35B_TOTAL_PARAMS = 56_376_690_595
_GIB = float(1024**3)
# Empirical PLE table bytes per bit for Qwen4-35B-A3B (40L x 248,320 vocab x 256 dim + Q4PLES1 meta).
_QWEN4_PLE_BYTES_PER_BIT = 2_558_000_000


@dataclass(frozen=True)
class ModelGeometry:
    """Architecture geometry inputs for unified policy resolution and byte estimation."""

    arch_id: str = "qwen4_moe"
    n_layers: int = PROD_N_LAYERS
    total_params: int = QWEN4_35B_TOTAL_PARAMS
    max_groups: int = PROD_MAX_GROUPS

    def __post_init__(self) -> None:
        _req(isinstance(self.arch_id, str) and bool(self.arch_id), "arch_id must be non-empty")
        _req(_is_int(self.n_layers) and self.n_layers >= 1, "n_layers must be >= 1")
        _req(_is_int(self.total_params) and self.total_params >= 1, "total_params must be >= 1")
        _req(
            _is_int(self.max_groups) and 1 <= self.max_groups <= PROD_MAX_GROUPS,
            f"max_groups must be in [1, {PROD_MAX_GROUPS}]",
        )


QWEN4_35B_GEOMETRY = ModelGeometry()


@dataclass(frozen=True)
class PredictedBytes:
    """Predicted whole-checkpoint packed byte split (text/non-PLE vs PLE)."""

    ple_bytes: int
    non_ple_bytes: int
    total_bytes: int
    predicted_bpw: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ple_bytes": self.ple_bytes,
            "non_ple_bytes": self.non_ple_bytes,
            "total_bytes": self.total_bytes,
            "ple_gib": round(self.ple_bytes / _GIB, 3),
            "non_ple_gib": round(self.non_ple_bytes / _GIB, 3),
            "total_gib": round(self.total_bytes / _GIB, 3),
            "predicted_bpw": round(self.predicted_bpw, 4),
        }


@dataclass(frozen=True)
class ResolvedRecipe:
    """Immutable operating-point specification produced by `resolve_recipe`."""

    schema_version: int
    target_bpw: float
    variant: str
    arch_id: str
    n_layers: int
    norm_convention: str
    pair_grid: str
    allocation_pair_grid: str
    pool_u_range: tuple[tuple[str, int, int, int], ...]
    u_ref: int
    units_run: int
    u_step: int
    ple_bits: int
    trunk_codec: str
    trunk_group_size: int
    lm_head_codec: str
    lm_head_group_size: int
    bf16_prefix_layers: int
    aux_codec: str
    aux_group_size: int
    embed_bits: int
    mtp_expert_bpw: float
    expert_max_k: int
    max_total_gib: float
    max_active_non_ple_gib: float
    recommended_probit_sigma: float | None
    recommended_probit_tau: float
    predicted_non_ple_gib: float

    def __post_init__(self) -> None:
        _req(
            _is_int(self.schema_version) and self.schema_version == UNIFIED_SCHEMA_VERSION,
            f"schema_version must be {UNIFIED_SCHEMA_VERSION}",
        )
        _req(
            _is_finite_num(self.target_bpw) and self.target_bpw > 0.0,
            "target_bpw must be positive finite",
        )
        _req(isinstance(self.variant, str) and bool(self.variant), "variant must be non-empty")
        _req(isinstance(self.arch_id, str) and bool(self.arch_id), "arch_id must be non-empty")
        _req(_is_int(self.n_layers) and self.n_layers >= 1, "n_layers must be >= 1")
        _req(
            self.norm_convention in VALID_NORM_CONVENTIONS,
            f"invalid norm_convention={self.norm_convention!r}",
        )
        _req(self.pair_grid in PAIR_GRID_PAIRS, f"invalid pair_grid={self.pair_grid!r}")
        _req(
            self.allocation_pair_grid in PAIR_GRID_PAIRS,
            f"invalid allocation_pair_grid={self.allocation_pair_grid!r}",
        )
        exp_pairs = set(PAIR_GRID_PAIRS[self.pair_grid])
        missing = [p for p in PAIR_GRID_PAIRS[self.allocation_pair_grid] if p not in exp_pairs]
        _req(not missing, f"allocation_pair_grid requires pairs {missing} outside pair_grid")
        _req(
            isinstance(self.pool_u_range, tuple) and bool(self.pool_u_range),
            "pool_u_range must be non-empty",
        )
        for item in self.pool_u_range:
            _req(isinstance(item, tuple) and len(item) == 4, f"invalid pool_u_range item {item!r}")
            g_name, u_lo, u_hi, step = item
            _req(g_name in PAIR_GRID_PAIRS, f"invalid pool_u_range grid={g_name!r}")
            g_missing = [p for p in PAIR_GRID_PAIRS[g_name] if p not in exp_pairs]
            _req(not g_missing, f"pool_u_range grid {g_name!r} outside pair_grid")
            _req(
                _is_int(u_lo) and _is_int(u_hi) and _is_int(step) and 0 < u_lo <= u_hi and step > 0,
                f"invalid pool_u_range bounds {item!r}",
            )
        _req(_is_int(self.u_ref) and self.u_ref > 0, "u_ref must be > 0")
        _req(_is_int(self.units_run) and self.units_run > 0, "units_run must be > 0")
        _req(_is_int(self.u_step) and self.u_step > 0, "u_step must be > 0")
        _req(self.ple_bits in VALID_PLE_BITS, f"ple_bits must be in {VALID_PLE_BITS}")
        _req(self.trunk_codec in VALID_TRUNK_CODECS, f"invalid trunk_codec={self.trunk_codec!r}")
        _req(
            self.lm_head_codec in VALID_LM_HEAD_CODECS,
            f"invalid lm_head_codec={self.lm_head_codec!r}",
        )
        _req(self.aux_codec in VALID_AUX_CODECS, f"invalid aux_codec={self.aux_codec!r}")
        _req(_is_int(self.trunk_group_size) and self.trunk_group_size > 0, "trunk_group_size > 0")
        _req(
            _is_int(self.lm_head_group_size) and self.lm_head_group_size > 0,
            "lm_head_group_size > 0",
        )
        _req(_is_int(self.aux_group_size) and self.aux_group_size > 0, "aux_group_size > 0")
        if self.trunk_codec == "affine":
            _req(self.trunk_group_size == 64, "CUDA affine trunk requires group_size=64")
        if self.lm_head_codec == "affine":
            _req(self.lm_head_group_size == 64, "CUDA affine lm_head requires group_size=64")
        if self.aux_codec == "affine":
            _req(self.aux_group_size == 64, "CUDA affine aux requires group_size=64")
        _req(
            _is_int(self.bf16_prefix_layers) and 0 <= self.bf16_prefix_layers <= self.n_layers,
            f"bf16_prefix_layers must be in [0, {self.n_layers}]",
        )
        _req(_is_int(self.embed_bits) and self.embed_bits == 8, "embed_bits must be 8")
        _req(
            _is_finite_num(self.mtp_expert_bpw)
            and float(self.mtp_expert_bpw) > 0.0
            and round(float(self.mtp_expert_bpw)) in (2, 3, 4, 5, 6),
            f"invalid mtp_expert_bpw={self.mtp_expert_bpw!r}",
        )
        _req(_is_int(self.expert_max_k) and 2 <= self.expert_max_k <= 6, "expert_max_k in [2, 6]")
        _req(
            _is_finite_num(self.max_total_gib)
            and _is_finite_num(self.max_active_non_ple_gib)
            and 0.0 < self.max_active_non_ple_gib <= self.max_total_gib,
            "max_active_non_ple_gib must be in (0, max_total_gib]",
        )
        _req(
            self.recommended_probit_sigma is None
            or (
                _is_finite_num(self.recommended_probit_sigma)
                and self.recommended_probit_sigma > 0.0
            ),
            "recommended_probit_sigma must be positive finite or None",
        )
        _req(
            _is_finite_num(self.recommended_probit_tau) and self.recommended_probit_tau > 0.0,
            "recommended_probit_tau must be positive finite",
        )
        _req(
            _is_finite_num(self.predicted_non_ple_gib) and self.predicted_non_ple_gib > 0.0,
            "predicted_non_ple_gib must be positive finite",
        )

    def predicted_bytes(self, geometry: ModelGeometry = QWEN4_35B_GEOMETRY) -> PredictedBytes:
        _req(
            geometry == QWEN4_35B_GEOMETRY,
            f"unsupported geometry {geometry!r}; expected {QWEN4_35B_GEOMETRY!r}",
        )
        ple_b = round(self.ple_bits * _QWEN4_PLE_BYTES_PER_BIT)
        non_ple_b = round(self.predicted_non_ple_gib * _GIB)
        total_b = ple_b + non_ple_b
        bpw = 8.0 * total_b / float(geometry.total_params)
        return PredictedBytes(
            ple_bytes=ple_b,
            non_ple_bytes=non_ple_b,
            total_bytes=total_b,
            predicted_bpw=bpw,
        )

    def to_dict(self, geometry: ModelGeometry = QWEN4_35B_GEOMETRY) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_bpw": self.target_bpw,
            "variant": self.variant,
            "arch_id": self.arch_id,
            "n_layers": self.n_layers,
            "norm_convention": self.norm_convention,
            "experts": {
                "pair_grid": self.pair_grid,
                "allocation_pair_grid": self.allocation_pair_grid,
                "pool_u_range": [list(item) for item in self.pool_u_range],
                "u_ref": self.u_ref,
                "units_run": self.units_run,
                "u_step": self.u_step,
                "expert_max_k": self.expert_max_k,
                "mtp_expert_bpw": self.mtp_expert_bpw,
            },
            "dense": {
                "ple_bits": self.ple_bits,
                "embed_bits": self.embed_bits,
                "trunk_codec": self.trunk_codec,
                "trunk_group_size": self.trunk_group_size,
                "lm_head_codec": self.lm_head_codec,
                "lm_head_group_size": self.lm_head_group_size,
                "bf16_prefix_layers": self.bf16_prefix_layers,
                "aux_codec": self.aux_codec,
                "aux_group_size": self.aux_group_size,
            },
            "budget": {
                "max_total_gib": self.max_total_gib,
                "max_active_non_ple_gib": self.max_active_non_ple_gib,
            },
            "routing": {
                "probit_default_enabled": False,
                "recommended_probit_sigma": self.recommended_probit_sigma,
                "recommended_probit_tau": self.recommended_probit_tau,
            },
            "predicted_bytes": self.predicted_bytes(geometry).to_dict(),
        }

    def fingerprint(self, geometry: ModelGeometry = QWEN4_35B_GEOMETRY) -> str:
        payload = self.to_dict(geometry)
        return hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            ).encode()
        ).hexdigest()


# Single ordered unified policy table covering all 4 operating points (ADR-0004 public bpw).
UNIFIED_POLICY_TABLE: tuple[ResolvedRecipe, ...] = (
    ResolvedRecipe(
        schema_version=UNIFIED_SCHEMA_VERSION,
        target_bpw=3.3,
        variant="3.3bpw",
        arch_id="qwen4_moe",
        n_layers=PROD_N_LAYERS,
        norm_convention="zero_centred",
        pair_grid=GRID_9PAIR_GU2TO4_DN2TO4,
        allocation_pair_grid=GRID_9PAIR_GU2TO4_DN2TO4,
        pool_u_range=((GRID_9PAIR_GU2TO4_DN2TO4, 2224, 2544, 32),),
        u_ref=2384,
        units_run=2384,
        u_step=32,
        ple_bits=3,
        trunk_codec="trellis-w15",
        trunk_group_size=64,
        lm_head_codec="trellis-w15",
        lm_head_group_size=64,
        bf16_prefix_layers=0,
        aux_codec="affine",
        aux_group_size=64,
        embed_bits=8,
        mtp_expert_bpw=3.0,
        expert_max_k=5,
        max_total_gib=22.0,
        max_active_non_ple_gib=14.5,
        recommended_probit_sigma=None,
        recommended_probit_tau=1.5,
        predicted_non_ple_gib=14.38,
    ),
    ResolvedRecipe(
        schema_version=UNIFIED_SCHEMA_VERSION,
        target_bpw=4.2,
        variant="4.2bpw",
        arch_id="qwen4_moe",
        n_layers=PROD_N_LAYERS,
        norm_convention="zero_centred",
        pair_grid=GRID_9PAIR_GU3TO5_DN4TO6,
        allocation_pair_grid=GRID_5PAIR_GU4TO5_DN4TO6,
        pool_u_range=(
            (GRID_9PAIR_GU3TO5_DN4TO6, 2560, 3584, 32),
            (GRID_5PAIR_GU4TO5_DN4TO6, 3072, 3584, 32),
        ),
        u_ref=3136,
        units_run=3072,
        u_step=32,
        ple_bits=4,
        trunk_codec="trellis-w15",
        trunk_group_size=64,
        lm_head_codec="trellis-w15",
        lm_head_group_size=64,
        bf16_prefix_layers=0,
        aux_codec="affine",
        aux_group_size=64,
        embed_bits=8,
        mtp_expert_bpw=4.0,
        expert_max_k=6,
        max_total_gib=28.0,
        max_active_non_ple_gib=18.5,
        recommended_probit_sigma=0.045,
        recommended_probit_tau=1.5,
        predicted_non_ple_gib=18.14,
    ),
    ResolvedRecipe(
        schema_version=UNIFIED_SCHEMA_VERSION,
        target_bpw=5.1,
        variant="5.1bpw",
        arch_id="qwen4_moe",
        n_layers=PROD_N_LAYERS,
        norm_convention="zero_centred",
        pair_grid=GRID_9PAIR_GU3TO5_DN4TO6,
        allocation_pair_grid=GRID_5PAIR_GU4TO5_DN4TO6,
        pool_u_range=(
            (GRID_9PAIR_GU3TO5_DN4TO6, 2560, 3584, 32),
            (GRID_5PAIR_GU4TO5_DN4TO6, 3072, 3584, 32),
        ),
        u_ref=3584,
        units_run=3584,
        u_step=32,
        ple_bits=5,
        trunk_codec="affine",
        trunk_group_size=64,
        lm_head_codec="affine",
        lm_head_group_size=64,
        bf16_prefix_layers=6,
        aux_codec="affine",
        aux_group_size=64,
        embed_bits=8,
        mtp_expert_bpw=4.0,
        expert_max_k=6,
        max_total_gib=34.0,
        max_active_non_ple_gib=22.0,
        recommended_probit_sigma=0.035,
        recommended_probit_tau=1.5,
        predicted_non_ple_gib=21.41,
    ),
    ResolvedRecipe(
        schema_version=UNIFIED_SCHEMA_VERSION,
        target_bpw=6.1,
        variant="6.1bpw",
        arch_id="qwen4_moe",
        n_layers=PROD_N_LAYERS,
        norm_convention="zero_centred",
        pair_grid=GRID_4PAIR_GU5TO6_DN5TO6,
        allocation_pair_grid=GRID_4PAIR_GU5TO6_DN5TO6,
        pool_u_range=((GRID_4PAIR_GU5TO6_DN5TO6, 4096, 4608, 32),),
        u_ref=4480,
        units_run=4480,
        u_step=32,
        ple_bits=6,
        trunk_codec="affine",
        trunk_group_size=64,
        lm_head_codec="affine",
        lm_head_group_size=64,
        bf16_prefix_layers=6,
        aux_codec="affine",
        aux_group_size=64,
        embed_bits=8,
        mtp_expert_bpw=5.0,
        expert_max_k=6,
        max_total_gib=41.0,
        max_active_non_ple_gib=26.5,
        recommended_probit_sigma=0.025,
        recommended_probit_tau=1.5,
        predicted_non_ple_gib=25.88,
    ),
)

POLICY_MATCH_TOLERANCE_BPW = 0.05


def resolve_recipe(
    target_bpw: float,
    geometry: ModelGeometry = QWEN4_35B_GEOMETRY,
    *,
    tolerance_bpw: float = POLICY_MATCH_TOLERANCE_BPW,
) -> ResolvedRecipe:
    """Resolve a target public BPW to a single unified operating point, failing closed otherwise."""
    _req(
        _is_finite_num(target_bpw) and float(target_bpw) > 0.0,
        f"target_bpw must be a positive finite number, got {target_bpw!r}",
    )
    _req(
        _is_finite_num(tolerance_bpw) and float(tolerance_bpw) >= 0.0,
        f"tolerance_bpw must be finite >= 0, got {tolerance_bpw!r}",
    )
    _req(
        geometry == QWEN4_35B_GEOMETRY,
        f"unsupported geometry {geometry!r}; expected {QWEN4_35B_GEOMETRY!r}",
    )
    scored: list[tuple[float, ResolvedRecipe]] = []
    for spec in UNIFIED_POLICY_TABLE:
        dist = abs(spec.target_bpw - float(target_bpw))
        if dist <= float(tolerance_bpw) + 1e-12:
            scored.append((dist, spec))
    if not scored:
        avail = ", ".join(f"{s.target_bpw:.1f}" for s in UNIFIED_POLICY_TABLE)
        raise ValueError(
            f"Unsupported target_bpw={float(target_bpw):.4g} within +/-{float(tolerance_bpw):g} bpw "
            f"(supported operating points: {avail})."
        )
    scored.sort(key=lambda item: (item[0], item[1].target_bpw))
    if len(scored) >= 2 and abs(scored[1][0] - scored[0][0]) <= 1e-9:
        tied = ", ".join(s.variant for dist, s in scored if abs(dist - scored[0][0]) <= 1e-9)
        raise ValueError(
            f"Ambiguous target_bpw={float(target_bpw):.4g}: tied operating points {tied}"
        )
    return scored[0][1]


__all__ = [
    "POLICY_MATCH_TOLERANCE_BPW",
    "QWEN4_35B_GEOMETRY",
    "QWEN4_35B_TOTAL_PARAMS",
    "UNIFIED_POLICY_TABLE",
    "ModelGeometry",
    "PredictedBytes",
    "ResolvedRecipe",
    "resolve_recipe",
]
