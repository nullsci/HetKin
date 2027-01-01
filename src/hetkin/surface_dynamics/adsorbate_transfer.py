"""Explicit adsorbate bookkeeping rules for surface phase transitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal

AdsorbateTransferMode = Literal["retain", "desorb", "redistribute", "trap"]


@dataclass(frozen=True, slots=True)
class AdsorbateTransferRule:
    """Declare where adsorbates go when a surface area changes phase.

    ``retain`` moves each adsorbate to the transition destination, ``desorb`` records
    it in the released pool, ``trap`` records it in the inactive trapped pool, and
    ``redistribute`` moves it among explicitly weighted phases. Redistribution weights
    are normalized after validation so the active adsorbate inventory is conserved.
    """

    mode: AdsorbateTransferMode
    redistribution_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in {"retain", "desorb", "redistribute", "trap"}:
            raise ValueError(f"unsupported adsorbate transfer mode {self.mode!r}")
        weights = {
            str(name).strip(): float(value) for name, value in self.redistribution_weights.items()
        }
        if self.mode != "redistribute":
            if weights:
                raise ValueError("redistribution_weights are only valid for redistribute mode")
            object.__setattr__(self, "redistribution_weights", MappingProxyType({}))
            return
        if not weights or any(not name for name in weights):
            raise ValueError("redistribute mode requires named destination phase weights")
        if any(not math.isfinite(value) or value < 0.0 for value in weights.values()):
            raise ValueError("redistribution weights must be finite and non-negative")
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("redistribution weights must sum to a positive value")
        object.__setattr__(
            self,
            "redistribution_weights",
            MappingProxyType({name: value / total for name, value in weights.items()}),
        )


__all__ = ["AdsorbateTransferMode", "AdsorbateTransferRule"]
