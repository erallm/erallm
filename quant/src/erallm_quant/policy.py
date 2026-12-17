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

# Canonical PLE table variant identifier for each supported uniform bit-width.
PLE_ARM_BY_BITS: dict[int, str] = {
    2: "u_2p10_f2",
    3: "u_3p10_f3",
    4: "u_4p10_f4",
    5: "u_5p10_f5",
    6: "u_6p10_f6",
}

_DEFAULT_UNIFIED_LAUNCH_ENV: dict[str, str] = {
    "TRITON_CACHE_DIR": "${cache_root}/_triton",
    "TORCHINDUCTOR_CACHE_DIR": "${cache_root}/_inductor",
    "TORCH_EXTENSIONS_DIR": "${cache_root}/_torch_ext",
    "FAST_VITERBI_CACHE": "${cache_root}/_fast_viterbi",
    "CUDA_CACHE_PATH": "${cache_root}/_cuda_cache",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "W3_FAST_LDL_FP32": "1",
    "W3_FAST_SY_FINAL_FP32": "1",
    "W3_FAST_POLISH_REFINE": "1",
    "W3_FAST_NO_FWHT_EXT": "0",
    "W3_FAST_QP_NO_EXT": "0",
    "W3_FAST_PROF": "0",
}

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
    """Immutable operating-point specification produced by `resolve_recipe`.

    Allocation unit conventions:
    - `units_run`: pass-1 per-layer candidate-envelope midpoint (`experts.units_per_layer` and
      `allocation.envelope.units_run`).
    - `u_ref`: pass-2 cross-layer Fisher allocation average budget per layer
      (`allocation.cross_layer.u_ref`; e.g. 3,136 at 4.2 bpw while pass-1 `units_run` is 3,072).
    """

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
        # Pass-1 envelope midpoint is 3,072 units/layer; pass-2 cross-layer Fisher target is
        # 3,136 units/layer (matching the evaluated 4.2 bpw checkpoint).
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
        aux_codec="raw",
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
        aux_codec="raw",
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


def build_unified_recipe_dict(
    resolved: ResolvedRecipe,
    *,
    name: str | None = None,
    expert_calib_bundle: str | None = None,
    dense_calib_bundle: str | None = None,
    reuse_ple_bin: str | None = None,
    no_assemble: bool = False,
) -> dict[str, Any]:
    """Materialize a deterministic `schema_version=2` recipe config dict from `ResolvedRecipe`."""
    _req(isinstance(resolved, ResolvedRecipe), "resolved must be a ResolvedRecipe")
    _req(
        resolved.ple_bits in PLE_ARM_BY_BITS,
        f"no PLE variant registered for ple_bits={resolved.ple_bits}",
    )
    eff_name = f"{resolved.variant}_v2" if name is None else name
    _req(isinstance(eff_name, str) and bool(eff_name), "name must be a non-empty string")
    calib_obj: dict[str, Any] = {
        "public_kld_npz": "${calib_root}/public_kld_blocks512.npz",
        "expert_calib_seqs": -1,
        "dense_calib_seqs": 588,
        "window_len": 512,
    }
    if expert_calib_bundle is not None:
        calib_obj["expert_calib_bundle"] = expert_calib_bundle
    if dense_calib_bundle is not None:
        calib_obj["dense_calib_bundle"] = dense_calib_bundle
    return {
        "schema_version": resolved.schema_version,
        "name": eff_name,
        "parity_scope": f"{resolved.variant}_{resolved.n_layers}layer",
        "bf16_dir": "${research_root}/reference_model",
        "infra_dir": "${calib_root}/infra",
        "n_layers": resolved.n_layers,
        "impl": "fast",
        "device": "cuda",
        "no_lock": True,
        "out_dir": None,
        "calib": calib_obj,
        "experts": {
            "pair_grid": resolved.pair_grid,
            "units_per_layer": resolved.units_run,
            "units_by_layer": None,
            "units_by_layer_json": None,
            "max_groups": PROD_MAX_GROUPS,
            "lam_ood": 0.25,
            "h_in_mode": "w64_pbunion_cold",
            "loost_cold_thresh": 8192,
            "fisher_dir": "${research_root}/fisher",
            "yaqa_fisher": True,
            "safe_yaqa": True,
            "cs_svh": False,
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "polish_scales": True,
            "polish_lam_u": 0.1,
            "polish_lam_v": 0.01,
            "chain_quant_gu": True,
            "sequential_quant_path": False,
            "base_ckpt": None,
            "override_stage_b_dir": None,
            "comp_alpha_max": 0.0,
        },
        "allocation": {
            "mode": "inline",
            "pair_grid": resolved.allocation_pair_grid,
            "cost": {
                "cost_mode": "rob_only",
                "gamma": 0.0,
                "lam_rob": 1.0,
                "pen2": 1.0,
                "n_floor": 512.0,
                "winsor_q": None,
            },
            "pool_mask": True,
            "source": None,
            "envelope": {
                "pool_u_range": [list(item) for item in resolved.pool_u_range],
                "units_run": resolved.units_run,
                "lam_ood": 0.25,
            },
            "cross_layer": {
                "kind": "qe02b_fisher",
                "fisher_summary_json": "${research_root}/fisher/fisher_summary.json",
                "u_ref": resolved.u_ref,
                "u_step": resolved.u_step,
                "headroom_frac": 0.5,
                "curv_transform": "linear",
            },
        },
        "dense": {
            "stage_a_dir": f"${{research_root}}/stage_a_{resolved.variant}",
            "expert_arm": eff_name,
            "ple_arm": PLE_ARM_BY_BITS[resolved.ple_bits],
            "embed_bits": resolved.embed_bits,
            "mtp_expert_bpw": resolved.mtp_expert_bpw,
            "expert_max_k": resolved.expert_max_k,
            "dense_fisher_npz": "${research_root}/fisher/fisher_dense_diag.npz",
            "cs_eps": 0.015,
            "cs_mode": "block128",
            "cs_max_block_rms": 2.0,
            "sequential_quant_path": True,
            "ple_bin_path": reuse_ple_bin,
            "affine_gptq": True,
            "polish_scales": True,
            "no_assemble": bool(no_assemble),
            "norm_convention": resolved.norm_convention,
            "trunk_codec": resolved.trunk_codec,
            "trunk_group_size": resolved.trunk_group_size,
            "lm_head_codec": resolved.lm_head_codec,
            "lm_head_group_size": resolved.lm_head_group_size,
            "aux_codec": resolved.aux_codec,
            "aux_group_size": resolved.aux_group_size,
            "bf16_prefix_layers": resolved.bf16_prefix_layers,
            "ple_bits": resolved.ple_bits,
        },
        "budget": {
            "max_total_gib": resolved.max_total_gib,
            "max_active_non_ple_gib": resolved.max_active_non_ple_gib,
            "max_groups_per_layer": PROD_MAX_GROUPS,
            "min_calib_seqs": 168,
        },
        "launch": {
            "lock_path": "${lock_path}",
            "candidate_root": "${candidate_root}",
            "env": dict(_DEFAULT_UNIFIED_LAUNCH_ENV),
        },
    }


def resolve_unified_config(
    target_bpw: float,
    *,
    geometry: ModelGeometry = QWEN4_35B_GEOMETRY,
    tolerance_bpw: float = POLICY_MATCH_TOLERANCE_BPW,
    site: Any = None,
    overrides: Any = None,
    name: str | None = None,
    expert_calib_bundle: str | None = None,
    dense_calib_bundle: str | None = None,
    reuse_ple_bin: str | None = None,
    no_assemble: bool = False,
) -> tuple[ResolvedRecipe, Any]:
    """Resolve `target_bpw` via `resolve_recipe` and return `(ResolvedRecipe, RecipeConfig)`."""
    from .config.schema import parse_config

    resolved = resolve_recipe(target_bpw, geometry=geometry, tolerance_bpw=tolerance_bpw)
    raw = build_unified_recipe_dict(
        resolved,
        name=name,
        expert_calib_bundle=expert_calib_bundle,
        dense_calib_bundle=dense_calib_bundle,
        reuse_ple_bin=reuse_ple_bin,
        no_assemble=no_assemble,
    )
    cfg = parse_config(raw, site=site, overrides=overrides)
    return resolved, cfg


__all__ = [
    "PLE_ARM_BY_BITS",
    "POLICY_MATCH_TOLERANCE_BPW",
    "QWEN4_35B_GEOMETRY",
    "QWEN4_35B_TOTAL_PARAMS",
    "UNIFIED_POLICY_TABLE",
    "ModelGeometry",
    "PredictedBytes",
    "ResolvedRecipe",
    "build_unified_recipe_dict",
    "resolve_recipe",
    "resolve_unified_config",
]
