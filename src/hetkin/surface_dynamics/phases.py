"""Definitions for dynamic surface phases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType


def _finite_mapping(values: Mapping[str, float], *, field_name: str) -> Mapping[str, float]:
    normalized = {str(name): float(value) for name, value in values.items()}
    if any(not name.strip() for name in normalized):
        raise ValueError(f"{field_name} keys must be non-empty")
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ValueError(f"{field_name} values must be finite")
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class SurfacePhaseDef:
    """Static metadata for one dynamically populated surface phase.

    ``energy_shifts_ev`` and ``barrier_shifts_ev`` are deliberately named maps rather
    than mechanism-specific arrays. They can be applied by a mean-field adapter without
    coupling this package to a second public reaction-network type.
    """

    name: str
    site_families: Sequence[str]
    initial_fraction: float
    site_density: float
    energy_shifts_ev: Mapping[str, float] = field(default_factory=dict)
    barrier_shifts_ev: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        families = tuple(str(family).strip() for family in self.site_families)
        initial_fraction = float(self.initial_fraction)
        site_density = float(self.site_density)
        if not name:
            raise ValueError("surface phase name must be non-empty")
        if not families or any(not family for family in families):
            raise ValueError(f"surface phase {name!r} requires non-empty site families")
        if len(set(families)) != len(families):
            raise ValueError(f"surface phase {name!r} has duplicate site families")
        if not math.isfinite(initial_fraction) or initial_fraction < 0.0:
            raise ValueError(f"surface phase {name!r} initial_fraction must be finite and >= 0")
        if not math.isfinite(site_density) or site_density <= 0.0:
            raise ValueError(f"surface phase {name!r} site_density must be finite and > 0")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "site_families", families)
        object.__setattr__(self, "initial_fraction", initial_fraction)
        object.__setattr__(self, "site_density", site_density)
        object.__setattr__(
            self,
            "energy_shifts_ev",
            _finite_mapping(self.energy_shifts_ev, field_name="energy_shifts_ev"),
        )
        object.__setattr__(
            self,
            "barrier_shifts_ev",
            _finite_mapping(self.barrier_shifts_ev, field_name="barrier_shifts_ev"),
        )


__all__ = ["SurfacePhaseDef"]
