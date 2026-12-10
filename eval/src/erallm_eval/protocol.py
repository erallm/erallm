"""Core **Protocol**, **Subject**, and **Evidence** primitives for **Evaluation**."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Subject:
    """Evaluated system: a checkpoint paired with the runtime executing it."""

    id: str
    runtime: str
    is_baseline: bool = False


@dataclass(frozen=True)
class Protocol:
    """Pinned evaluation specification."""

    id: str
    sealed: bool
    metric: str


@dataclass(frozen=True)
class Evidence:
    """Immutable record of one Protocol run on one Subject."""

    protocol_id: str
    subject_id: str
    point_estimate: float
    ci_lo: float
    ci_hi: float


def paired_bootstrap_ratio(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Return `(delta_pct, ci_lo_pct, ci_hi_pct)` via paired block bootstrap."""
    if candidate.shape != reference.shape or candidate.ndim != 1 or candidate.size == 0:
        raise ValueError("candidate and reference must be non-empty 1D arrays of equal shape")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be an int >= 1, got {n_boot!r}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, candidate.size, size=(n_boot, candidate.size))
    ratios = candidate[idx].mean(axis=1) / reference[idx].mean(axis=1)
    point = (float(candidate.mean()) / float(reference.mean()) - 1.0) * 100.0
    lo = (float(np.quantile(ratios, 0.025)) - 1.0) * 100.0
    hi = (float(np.quantile(ratios, 0.975)) - 1.0) * 100.0
    return (point, lo, hi)
