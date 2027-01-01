#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical conditions and initialization schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .validation import (
    SchemaValidationError,
    copy_mapping_str_float,
    copy_mapping_str_int,
    copy_metadata,
    ensure_finite,
    ensure_fraction_mapping,
    ensure_integer,
    ensure_non_empty_name,
    ensure_non_negative,
    ensure_positive,
)


@dataclass(frozen=True, slots=True)
class ConditionSet:
    """Canonical thermodynamic and electrochemical conditions."""

    temperature_k: float
    total_pressure_bar: float = 1.0
    gas_mole_fractions: dict[str, float] = field(default_factory=dict)
    species_activities: dict[str, float] = field(default_factory=dict)
    potential_v: float | None = None
    ph: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "temperature_k",
            ensure_positive(self.temperature_k, field_name="temperature_k"),
        )
        object.__setattr__(
            self,
            "total_pressure_bar",
            ensure_positive(self.total_pressure_bar, field_name="total_pressure_bar"),
        )
        object.__setattr__(
            self,
            "gas_mole_fractions",
            ensure_fraction_mapping(
                self.gas_mole_fractions,
                field_name="gas_mole_fractions",
                require_sum_to_one=True,
            ),
        )
        activities = copy_mapping_str_float(
            self.species_activities, field_name="species_activities"
        )
        for key, value in activities.items():
            activities[key] = ensure_non_negative(value, field_name=f"species_activities[{key}]")
        object.__setattr__(self, "species_activities", activities)
        if self.potential_v is not None:
            object.__setattr__(
                self,
                "potential_v",
                ensure_finite(self.potential_v, field_name="potential_v"),
            )
        if self.ph is not None:
            object.__setattr__(self, "ph", ensure_finite(self.ph, field_name="ph"))
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="condition metadata"),
        )


@dataclass(frozen=True, slots=True)
class MeanfieldStateInit:
    """Initial state for mean-field solvers only."""

    surface_coverages: dict[str, float] = field(default_factory=dict)
    gas_partial_pressures_bar: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coverages = copy_mapping_str_float(self.surface_coverages, field_name="surface_coverages")
        for key, value in coverages.items():
            coverages[key] = ensure_non_negative(value, field_name=f"surface_coverages[{key}]")
            if coverages[key] > 1.0:
                raise SchemaValidationError(f"surface_coverages[{key}] must be <= 1.0")
        pressures = copy_mapping_str_float(
            self.gas_partial_pressures_bar,
            field_name="gas_partial_pressures_bar",
        )
        for key, value in pressures.items():
            pressures[key] = ensure_non_negative(
                value,
                field_name=f"gas_partial_pressures_bar[{key}]",
            )
        object.__setattr__(self, "surface_coverages", coverages)
        object.__setattr__(self, "gas_partial_pressures_bar", pressures)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="meanfield init metadata"),
        )


@dataclass(frozen=True, slots=True)
class LatticeStateInit:
    """Initial state for lattice KMC solvers only."""

    shape: tuple[int, ...]
    occupancy_counts: dict[str, int] = field(default_factory=dict)
    site_species: tuple[str, ...] = ()
    random_seed: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = tuple(
            ensure_integer(item, field_name=f"lattice shape axis {axis}")
            for axis, item in enumerate(self.shape)
        )
        if not shape:
            raise SchemaValidationError("lattice shape must not be empty")
        for axis, value in enumerate(shape):
            if value <= 0:
                raise SchemaValidationError(f"lattice shape axis {axis} must be > 0")
        counts = copy_mapping_str_int(self.occupancy_counts, field_name="occupancy_counts")
        for key, value in counts.items():
            if value < 0:
                raise SchemaValidationError(f"occupancy_counts[{key}] must be >= 0")
        site_species = tuple(str(item) for item in self.site_species)
        if site_species and counts:
            raise SchemaValidationError(
                "lattice initial state must not define both occupancy_counts and site_species"
            )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "occupancy_counts", counts)
        object.__setattr__(self, "site_species", site_species)
        if self.random_seed is not None:
            object.__setattr__(
                self,
                "random_seed",
                ensure_integer(self.random_seed, field_name="lattice random_seed"),
            )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="lattice init metadata"),
        )


@dataclass(frozen=True, slots=True)
class InitialState:
    """Wrapper that keeps mean-field and lattice initialization separate."""

    meanfield: MeanfieldStateInit | None = None
    lattice: LatticeStateInit | None = None

    def __post_init__(self) -> None:
        if self.meanfield is None and self.lattice is None:
            raise SchemaValidationError("initial state must define meanfield or lattice payload")


@dataclass(frozen=True, slots=True)
class SweepAxis:
    """One swept field over a grid of conditions or solver knobs."""

    layer: str
    field: str
    values: tuple[object, ...]
    label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer", ensure_non_empty_name("sweep layer", self.layer))
        object.__setattr__(self, "field", ensure_non_empty_name("sweep field", self.field))
        values = tuple(self.values)
        if not values:
            raise SchemaValidationError(
                f"sweep axis {self.layer}.{self.field} must define at least one value"
            )
        object.__setattr__(self, "values", values)
        if self.label is not None:
            object.__setattr__(self, "label", ensure_non_empty_name("sweep label", self.label))


@dataclass(frozen=True, slots=True)
class ExperimentGrid:
    """Base condition set plus bounded sweep axes for benchmark loops."""

    base_conditions: ConditionSet
    sweeps: tuple[SweepAxis, ...]

    def __post_init__(self) -> None:
        sweeps = tuple(self.sweeps)
        if not sweeps:
            raise SchemaValidationError("experiment grid must define at least one sweep axis")
        object.__setattr__(self, "sweeps", sweeps)


@dataclass(frozen=True, slots=True)
class PolarizationSweepDef:
    """Typed potential sweep and optional Tafel-fit request.

    All numeric normalization is delegated to schema validation helpers so
    file-loaded and programmatically constructed contracts share one policy.
    """

    u_min: float
    u_max: float
    site_density_per_cm2: float
    n_points: int = 21
    n_electrons: dict[str, int] = field(default_factory=dict)
    eta_min: float | None = None
    eta_max: float | None = None
    equilibrium_potential: float = 0.0
    uncompensated_resistance_ohm_m2: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        u_min = ensure_finite(self.u_min, field_name="polarization u_min")
        u_max = ensure_finite(self.u_max, field_name="polarization u_max")
        if u_max <= u_min:
            raise SchemaValidationError("polarization u_max must be greater than u_min")
        density = ensure_positive(self.site_density_per_cm2, field_name="site_density_per_cm2")
        n_points = ensure_integer(self.n_points, field_name="polarization n_points")
        if n_points < 2:
            raise SchemaValidationError("polarization n_points must be >= 2")
        electrons = copy_mapping_str_int(self.n_electrons, field_name="n_electrons")
        if any(value <= 0 for value in electrons.values()):
            raise SchemaValidationError("polarization n_electrons values must be > 0")
        if (self.eta_min is None) != (self.eta_max is None):
            raise SchemaValidationError("polarization Tafel window requires eta_min and eta_max")
        object.__setattr__(self, "u_min", u_min)
        object.__setattr__(self, "u_max", u_max)
        object.__setattr__(self, "site_density_per_cm2", density)
        object.__setattr__(self, "n_points", n_points)
        object.__setattr__(self, "n_electrons", electrons)
        if self.eta_min is not None and self.eta_max is not None:
            object.__setattr__(
                self,
                "eta_min",
                ensure_finite(self.eta_min, field_name="polarization eta_min"),
            )
            object.__setattr__(
                self,
                "eta_max",
                ensure_finite(self.eta_max, field_name="polarization eta_max"),
            )
        object.__setattr__(
            self,
            "equilibrium_potential",
            ensure_finite(
                self.equilibrium_potential,
                field_name="polarization equilibrium_potential",
            ),
        )
        object.__setattr__(
            self,
            "uncompensated_resistance_ohm_m2",
            ensure_non_negative(
                self.uncompensated_resistance_ohm_m2,
                field_name="polarization uncompensated_resistance_ohm_m2",
            ),
        )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="polarization metadata")
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> PolarizationSweepDef:
        known = {
            "u_min",
            "u_max",
            "site_density_per_cm2",
            "n_points",
            "n_electrons",
            "eta_min",
            "eta_max",
            "equilibrium_potential",
            "uncompensated_resistance_ohm_m2",
            "metadata",
        }
        extras = {str(key): value for key, value in payload.items() if str(key) not in known}
        raw_electrons = payload.get("n_electrons")
        electrons = raw_electrons if isinstance(raw_electrons, Mapping) else {}
        raw_metadata = payload.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        metadata.update(extras)
        return cls(
            u_min=ensure_finite(payload.get("u_min"), field_name="polarization u_min"),
            u_max=ensure_finite(payload.get("u_max"), field_name="polarization u_max"),
            site_density_per_cm2=ensure_finite(
                payload.get("site_density_per_cm2"),
                field_name="polarization site_density_per_cm2",
            ),
            n_points=ensure_integer(
                payload.get("n_points", 21), field_name="polarization n_points"
            ),
            n_electrons={
                str(key): ensure_integer(value, field_name=f"n_electrons[{key}]")
                for key, value in electrons.items()
            },
            eta_min=(
                None
                if payload.get("eta_min") is None
                else ensure_finite(payload.get("eta_min"), field_name="polarization eta_min")
            ),
            eta_max=(
                None
                if payload.get("eta_max") is None
                else ensure_finite(payload.get("eta_max"), field_name="polarization eta_max")
            ),
            equilibrium_potential=ensure_finite(
                payload.get("equilibrium_potential", 0.0),
                field_name="polarization equilibrium_potential",
            ),
            uncompensated_resistance_ohm_m2=ensure_non_negative(
                ensure_finite(
                    payload.get("uncompensated_resistance_ohm_m2", 0.0),
                    field_name="polarization uncompensated_resistance_ohm_m2",
                ),
                field_name="polarization uncompensated_resistance_ohm_m2",
            ),
            metadata=metadata,
        )

    def to_mapping(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "u_min": self.u_min,
            "u_max": self.u_max,
            "n_points": self.n_points,
            "site_density_per_cm2": self.site_density_per_cm2,
            "n_electrons": dict(self.n_electrons),
            "eta_min": self.eta_min,
            "eta_max": self.eta_max,
            "equilibrium_potential": self.equilibrium_potential,
            "uncompensated_resistance_ohm_m2": self.uncompensated_resistance_ohm_m2,
        }
        payload.update(self.metadata)
        return payload


@dataclass(frozen=True, slots=True)
class DescriptorBatchDef:
    """Typed descriptor-point projection request used by compile and sweep layers."""

    point: dict[str, object] = field(default_factory=dict)
    runtime_projection: str | None = None
    target_species: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "point", copy_metadata(self.point, field_name="descriptor point"))
        if self.runtime_projection is not None:
            object.__setattr__(
                self,
                "runtime_projection",
                ensure_non_empty_name("descriptor runtime projection", self.runtime_projection),
            )
        object.__setattr__(
            self,
            "target_species",
            tuple(
                ensure_non_empty_name("descriptor target species", item)
                for item in self.target_species
            ),
        )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="descriptor metadata")
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> DescriptorBatchDef:
        raw_point = payload.get("point")
        point = dict(raw_point) if isinstance(raw_point, Mapping) else {}
        raw_targets = payload.get("target_species")
        targets = (
            tuple(str(item) for item in raw_targets)
            if isinstance(raw_targets, (list, tuple))
            else ()
        )
        known = {"point", "runtime_projection", "target_species", "metadata"}
        raw_metadata = payload.get("metadata")
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        metadata.update(
            {str(key): value for key, value in payload.items() if str(key) not in known}
        )
        return cls(
            point=point,
            runtime_projection=(
                None
                if payload.get("runtime_projection") is None
                else str(payload["runtime_projection"])
            ),
            target_species=targets,
            metadata=metadata,
        )

    def to_mapping(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "point": dict(self.point),
            "runtime_projection": self.runtime_projection,
            "target_species": list(self.target_species),
        }
        payload.update(self.metadata)
        return payload
