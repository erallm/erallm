"""Unified automatic joint-allocation planner (`CurveBank`, `plan`, `fit_group_kappas`, `select_rho`)."""

from __future__ import annotations

from .bank import CurveBank
from .inventory import (
    EXECUTABLE_ARCHITECTURES,
    ExpertGroupSpec,
    ModelInventory,
    PleSpec,
    TensorEntry,
)
from .payload import (
    affine8_bytes,
    dense_matrix_bytes,
    expert_scale_bytes,
    expert_unit_bytes,
    experts_layer_bytes,
    header_reserve_bytes,
    mtp_experts_bytes,
    ple_bytes,
    raw_bytes,
    trellis_bytes,
)
from .probe import fit_group_kappas, select_rho
from .resolve import RESOLVER_VERSION, ResolvedBudget, parse_target_bpw, resolve_budget
from .sites import Site, SiteOption
from .solve import (
    AllocationPlan,
    BudgetInfeasibleError,
    BudgetSpec,
    SearchBudgetExhaustedError,
    plan,
)
from .streaming import StreamingPlan, normalize_probe_mode, plan_model_dir, plan_streaming

__all__ = [
    "EXECUTABLE_ARCHITECTURES",
    "RESOLVER_VERSION",
    "AllocationPlan",
    "BudgetInfeasibleError",
    "BudgetSpec",
    "CurveBank",
    "ExpertGroupSpec",
    "ModelInventory",
    "PleSpec",
    "ResolvedBudget",
    "SearchBudgetExhaustedError",
    "Site",
    "SiteOption",
    "StreamingPlan",
    "TensorEntry",
    "affine8_bytes",
    "dense_matrix_bytes",
    "expert_scale_bytes",
    "expert_unit_bytes",
    "experts_layer_bytes",
    "fit_group_kappas",
    "header_reserve_bytes",
    "mtp_experts_bytes",
    "normalize_probe_mode",
    "parse_target_bpw",
    "plan",
    "plan_model_dir",
    "plan_streaming",
    "ple_bytes",
    "raw_bytes",
    "resolve_budget",
    "select_rho",
    "trellis_bytes",
]
