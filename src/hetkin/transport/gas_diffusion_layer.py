"""Minimal experimental descriptors for one-dimensional multi-region transport."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TransportRegion:
    """A homogeneous porous region; this is a descriptor, not a CFD model."""

    name: str
    thickness_m: float
    porosity: float = 1.0
    tortuosity: float = 1.0
    phase: str = "gas"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("region name must not be empty")
        if self.thickness_m <= 0.0:
            raise ValueError("region thickness must be positive")
        if not 0.0 < self.porosity <= 1.0:
            raise ValueError("region porosity must lie in (0, 1]")
        if self.tortuosity < 1.0:
            raise ValueError("region tortuosity must be at least one")

    @property
    def diffusivity_multiplier(self) -> float:
        return self.porosity / self.tortuosity


@dataclass(frozen=True, slots=True)
class GasDiffusionLayer:
    """Experimental ordered multi-region descriptor with no multiphase solver claim."""

    regions: tuple[TransportRegion, ...]

    def __post_init__(self) -> None:
        if not self.regions:
            raise ValueError("a gas diffusion layer requires at least one region")
        names = [region.name for region in self.regions]
        if len(set(names)) != len(names):
            raise ValueError("transport region names must be unique")

    @property
    def thickness_m(self) -> float:
        return sum(region.thickness_m for region in self.regions)
