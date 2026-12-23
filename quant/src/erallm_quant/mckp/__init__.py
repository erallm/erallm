"""Pure-numpy in-process MCKP allocator (pair grids, orig + QE-01 costs, envelope mask, <=8-group exact DP, cross-layer DP)."""

from __future__ import annotations

from .costs import (
    DEFAULT_LAM_OOD,
    INFEASIBLE_COST,
    MAX_GROUPS_PER_LAYER,
    PAIRS_2P75,
    PAIRS_3P00,
    PAIRS_4P00,
    PAIRS_4P00_NO3B,
    PAIRS_GU4TO6_DN4TO6,
    UNION_PAIRS,
    VALID_COST_MODES,
    VALID_CROSS_LAYER_KINDS,
    VALID_CURV_TRANSFORMS,
    CostSpec,
    CrossLayerPlan,
    CrossLayerSpec,
    EnvelopeSpec,
    LayerPlan,
    apply_pool_mask,
    combine_costs,
    compute_robust_layer_costs,
    pair_grid_def,
    parse_layers,
    parse_pool_u_range,
    trimmed_mean,
)
from .costs import (
    _ref_pair_index as _ref_pair_index,
)
from .costs import (
    _require_finite_array as _require_finite_array,
)
from .costs import (
    _require_finite_scalar as _require_finite_scalar,
)
from .costs import (
    _require_strict_int as _require_strict_int,
)
from .costs import (
    _resolve_and_check_read_file as _resolve_and_check_read_file,
)
from .costs import (
    _resolve_envelope_arg as _resolve_envelope_arg,
)
from .cross_layer import (
    allocate_cross_layer_qe02b,
    auto_homologous_u_bounds,
    compute_fisher_curvature_weights,
    load_fisher_layer_g_rms,
    solve_homologous_cross_layer,
)
from .curves import (
    _exact_max_groups_curve as _exact_max_groups_curve,
)
from .curves import (
    solve_cross_layer_unit_allocation,
    solve_mckp_all_budgets_dp,
)
from .layers import (
    _allocate_layer_from_arrays as _allocate_layer_from_arrays,
)
from .layers import (
    _extract_costs_arrays as _extract_costs_arrays,
)
from .layers import (
    _read_checked_npz_and_sha as _read_checked_npz_and_sha,
)
from .layers import (
    allocate_layer,
    allocate_layers,
    resolve_units_by_layer,
    resolve_units_vector,
    sha256_file,
)
from .solver import (
    _FORBIDDEN_COST_THRESH as _FORBIDDEN_COST_THRESH,
)
from .solver import (
    _exact_feasibility_search_mckp as _exact_feasibility_search_mckp,
)
from .solver import (
    _solution_has_forbidden as _solution_has_forbidden,
)
from .solver import (
    _subset_can_reach_exact as _subset_can_reach_exact,
)
from .solver import (
    _subset_can_reach_exact_masked as _subset_can_reach_exact_masked,
)
from .solver import (
    enforce_max_groups_mckp,
    envelope_keep_mask,
    envelope_mask,
    layer_2bit_expert_share,
    layer_2bit_param_share,
    pool_component_experts,
    solve_layer_mckp,
    solve_mckp_pairs_dp,
)
from .two_point import (
    DEFAULT_COLD_MIN_BITS,
    DEFAULT_COLD_TOK_THRESH,
    DEFAULT_TAIL_FRAC,
    DEGENERATE_B_FRAC,
    POOL_HIGH_B,
    POOL_LOW_B,
    SLOPE_FALLBACK_HI,
    SLOPE_FALLBACK_LO,
    TWO_POINT_SLOPE,
    TwoPointAllocationResult,
    allocate_two_point,
    cold_mask,
    estimate_tail_slope_median,
    fit_two_point,
    select_tail,
    select_two_point_pool,
)

__all__ = [
    "DEFAULT_COLD_MIN_BITS",
    "DEFAULT_COLD_TOK_THRESH",
    "DEFAULT_LAM_OOD",
    "DEFAULT_TAIL_FRAC",
    "DEGENERATE_B_FRAC",
    "INFEASIBLE_COST",
    "MAX_GROUPS_PER_LAYER",
    "PAIRS_2P75",
    "PAIRS_3P00",
    "PAIRS_4P00",
    "PAIRS_4P00_NO3B",
    "PAIRS_GU4TO6_DN4TO6",
    "POOL_HIGH_B",
    "POOL_LOW_B",
    "SLOPE_FALLBACK_HI",
    "SLOPE_FALLBACK_LO",
    "TWO_POINT_SLOPE",
    "UNION_PAIRS",
    "VALID_COST_MODES",
    "VALID_CROSS_LAYER_KINDS",
    "VALID_CURV_TRANSFORMS",
    "CostSpec",
    "CrossLayerPlan",
    "CrossLayerSpec",
    "EnvelopeSpec",
    "LayerPlan",
    "TwoPointAllocationResult",
    "allocate_cross_layer_qe02b",
    "allocate_layer",
    "allocate_layers",
    "allocate_two_point",
    "apply_pool_mask",
    "auto_homologous_u_bounds",
    "cold_mask",
    "combine_costs",
    "compute_fisher_curvature_weights",
    "compute_robust_layer_costs",
    "enforce_max_groups_mckp",
    "envelope_keep_mask",
    "envelope_mask",
    "estimate_tail_slope_median",
    "fit_two_point",
    "layer_2bit_expert_share",
    "layer_2bit_param_share",
    "load_fisher_layer_g_rms",
    "pair_grid_def",
    "parse_layers",
    "parse_pool_u_range",
    "pool_component_experts",
    "resolve_units_by_layer",
    "resolve_units_vector",
    "select_tail",
    "select_two_point_pool",
    "sha256_file",
    "solve_cross_layer_unit_allocation",
    "solve_homologous_cross_layer",
    "solve_layer_mckp",
    "solve_mckp_all_budgets_dp",
    "solve_mckp_pairs_dp",
    "trimmed_mean",
]
