"""Core **Protocol**, **Subject**, and **Evidence** primitives for **Evaluation**."""

from __future__ import annotations

from dataclasses import dataclass

from erallm_eval.stats import paired_bootstrap_ratio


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


__all__ = ["Evidence", "Protocol", "Subject", "paired_bootstrap_ratio"]
