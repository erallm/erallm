"""Unified automatic joint-allocation planner (`CurveBank`, `plan`, `fit_group_kappas`, `select_rho`)."""

from __future__ import annotations

from .bank import CurveBank
from .probe import fit_group_kappas, select_rho
from .sites import Site, SiteOption
from .solve import (
    AllocationPlan,
    BudgetInfeasibleError,
    BudgetSpec,
    SearchBudgetExhaustedError,
    plan,
)

__all__ = [
    "AllocationPlan",
    "BudgetInfeasibleError",
    "BudgetSpec",
    "CurveBank",
    "SearchBudgetExhaustedError",
    "Site",
    "SiteOption",
    "fit_group_kappas",
    "plan",
    "select_rho",
]
