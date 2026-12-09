"""Serializable **Recipe** and **Allocation** domain primitives for **Quantization**."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from erallm_format import CODEC_ID, trellis_w15_pair

if TYPE_CHECKING:
    from erallm_quant.config.schema import RecipeConfig


@dataclass(frozen=True)
class Allocation:
    """Layer-wise rate allocation across a model's layers."""

    units_by_layer: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.units_by_layer or any(
            isinstance(u, bool) or not isinstance(u, int) or u <= 0 for u in self.units_by_layer
        ):
            raise ValueError("Allocation requires positive per-layer unit budgets")

    @property
    def total_units(self) -> int:
        """Sum of allocated units across all layers."""
        return sum(self.units_by_layer)


@dataclass(frozen=True)
class Recipe:
    """Deterministic quantization recipe declaring codec, rate, and allocation."""

    name: str
    codec: str
    default_rate_n: int
    allocation: Allocation

    def validate(self) -> None:
        """Fail-closed validation against the pinned Format contract."""
        if self.codec == CODEC_ID and trellis_w15_pair(self.default_rate_n) is None:
            raise ValueError(f"invalid trellis-w15 rate_n={self.default_rate_n}")

    @classmethod
    def from_recipe_config(
        cls,
        cfg: RecipeConfig,
        units_by_layer: Sequence[int] | None = None,
        *,
        name: str | None = None,
        default_rate_n: int | None = None,
    ) -> Recipe:
        """Build and validate a domain `Recipe` from a resolved `RecipeConfig`."""
        return cfg.to_recipe(
            units_by_layer=units_by_layer,
            name=name,
            default_rate_n=default_rate_n,
        )
