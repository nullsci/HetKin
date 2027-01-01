#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical output request and result schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .solver import SolveMode, SolverFamily
from .validation import (
    SchemaValidationError,
    copy_mapping_str_float,
    copy_mapping_str_int,
    copy_metadata,
    copy_string_mapping,
    ensure_non_empty_name,
)


@dataclass(frozen=True, slots=True)
class OutputRequest:
    """Requested observables and result-shape hints."""

    observables: tuple[str, ...] = ("surface_coverages", "net_rates")
    include_metadata: bool = True
    trajectory_stride: int = 1

    def __post_init__(self) -> None:
        observables = tuple(ensure_non_empty_name("observable", item) for item in self.observables)
        if not observables:
            raise SchemaValidationError("output request must define at least one observable")
        stride = int(self.trajectory_stride)
        if stride <= 0:
            raise SchemaValidationError("trajectory_stride must be > 0")
        object.__setattr__(self, "observables", observables)
        object.__setattr__(self, "trajectory_stride", stride)


@dataclass(frozen=True, slots=True)
class RunMetadata:
    """Run-level provenance for reproducible outputs."""

    problem_name: str
    solver_family: SolverFamily
    solve_mode: SolveMode
    schema_version: str
    package_version: str | None = None
    run_label: str | None = None
    random_seed: int | None = None
    provenance: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "problem_name", ensure_non_empty_name("problem", self.problem_name)
        )
        object.__setattr__(
            self, "schema_version", ensure_non_empty_name("schema version", self.schema_version)
        )
        if self.package_version is not None:
            object.__setattr__(
                self,
                "package_version",
                ensure_non_empty_name("package version", self.package_version),
            )
        if self.run_label is not None:
            object.__setattr__(
                self,
                "run_label",
                ensure_non_empty_name("run label", self.run_label),
            )
        if self.random_seed is not None:
            object.__setattr__(self, "random_seed", int(self.random_seed))
        object.__setattr__(
            self,
            "provenance",
            copy_string_mapping(self.provenance, field_name="run provenance"),
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="run metadata"),
        )


@dataclass(frozen=True, slots=True)
class SteadyStateResult:
    """Canonical steady-state result surface."""

    metadata: RunMetadata
    converged: bool
    surface_coverages: dict[str, float] = field(default_factory=dict)
    net_rates: dict[str, float] = field(default_factory=dict)
    residual_norm: float | None = None
    iterations: int = 0
    turnover_frequencies: dict[str, float] | None = None
    product_selectivity: dict[str, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "surface_coverages",
            copy_mapping_str_float(self.surface_coverages, field_name="surface_coverages"),
        )
        object.__setattr__(
            self,
            "net_rates",
            copy_mapping_str_float(self.net_rates, field_name="net_rates"),
        )
        object.__setattr__(self, "iterations", int(self.iterations))
        if self.iterations < 0:
            raise SchemaValidationError("iterations must be >= 0")


@dataclass(frozen=True, slots=True)
class TransientResult:
    """Canonical transient result surface."""

    metadata: RunMetadata
    times_s: tuple[float, ...]
    surface_coverages: dict[str, tuple[float, ...]] = field(default_factory=dict)
    net_rates: dict[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        times_s = tuple(float(value) for value in self.times_s)
        if not times_s:
            raise SchemaValidationError("transient result must define at least one time point")
        object.__setattr__(self, "times_s", times_s)
        object.__setattr__(self, "surface_coverages", _copy_series_mapping(self.surface_coverages))
        object.__setattr__(self, "net_rates", _copy_series_mapping(self.net_rates))
        _ensure_series_lengths(
            self.surface_coverages, expected_length=len(times_s), field_name="surface_coverages"
        )
        _ensure_series_lengths(self.net_rates, expected_length=len(times_s), field_name="net_rates")


@dataclass(frozen=True, slots=True)
class ReactorProfileResult:
    """Canonical reactor profile result surface."""

    metadata: RunMetadata
    coordinate_name: str
    coordinate_values: tuple[float, ...]
    surface_coverages: dict[str, tuple[float, ...]] = field(default_factory=dict)
    gas_mole_fractions: dict[str, tuple[float, ...]] = field(default_factory=dict)
    reactor_type: str | None = None
    reactor_mode: str | None = None
    site_loading_mol: float | None = None
    molar_amounts: dict[str, tuple[float, ...]] = field(default_factory=dict)
    molar_flows: dict[str, tuple[float, ...]] = field(default_factory=dict)
    gas_temperatures_k: tuple[float, ...] | None = None
    bulk_pressures_bar: dict[str, tuple[float, ...]] = field(default_factory=dict)
    surface_pressures_bar: dict[str, tuple[float, ...]] = field(default_factory=dict)
    carberry_numbers: dict[str, tuple[float, ...]] = field(default_factory=dict)
    effectiveness_factors: dict[str, tuple[float, ...]] = field(default_factory=dict)
    peclet_numbers: dict[str, float] = field(default_factory=dict)
    washcoat_radius_m: tuple[float, ...] | None = None
    washcoat_radial_pressures_bar: dict[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "coordinate_name",
            ensure_non_empty_name("reactor coordinate", self.coordinate_name),
        )
        coordinate_values = tuple(float(value) for value in self.coordinate_values)
        if not coordinate_values:
            raise SchemaValidationError("reactor profile must define at least one coordinate value")
        object.__setattr__(self, "coordinate_values", coordinate_values)
        object.__setattr__(self, "surface_coverages", _copy_series_mapping(self.surface_coverages))
        object.__setattr__(
            self, "gas_mole_fractions", _copy_series_mapping(self.gas_mole_fractions)
        )
        object.__setattr__(self, "molar_amounts", _copy_series_mapping(self.molar_amounts))
        object.__setattr__(self, "molar_flows", _copy_series_mapping(self.molar_flows))
        object.__setattr__(
            self, "bulk_pressures_bar", _copy_series_mapping(self.bulk_pressures_bar)
        )
        object.__setattr__(
            self, "surface_pressures_bar", _copy_series_mapping(self.surface_pressures_bar)
        )
        object.__setattr__(self, "carberry_numbers", _copy_series_mapping(self.carberry_numbers))
        object.__setattr__(
            self, "effectiveness_factors", _copy_series_mapping(self.effectiveness_factors)
        )
        object.__setattr__(
            self,
            "peclet_numbers",
            {str(k): float(v) for k, v in self.peclet_numbers.items()},
        )
        object.__setattr__(
            self,
            "washcoat_radial_pressures_bar",
            _copy_series_mapping(self.washcoat_radial_pressures_bar),
        )
        if self.reactor_type is not None:
            object.__setattr__(self, "reactor_type", str(self.reactor_type).strip())
        if self.reactor_mode is not None:
            object.__setattr__(self, "reactor_mode", str(self.reactor_mode).strip())
        if self.site_loading_mol is not None:
            object.__setattr__(self, "site_loading_mol", float(self.site_loading_mol))
        temps = self.gas_temperatures_k
        if temps is not None:
            temps_t = tuple(float(value) for value in temps)
            if len(temps_t) != len(coordinate_values):
                raise SchemaValidationError(
                    "gas_temperatures_k length must match coordinate_values length"
                )
            object.__setattr__(self, "gas_temperatures_k", temps_t)
        if self.washcoat_radius_m is not None:
            radii_t = tuple(float(value) for value in self.washcoat_radius_m)
            if not radii_t:
                raise SchemaValidationError("washcoat_radius_m must not be empty when provided")
            object.__setattr__(self, "washcoat_radius_m", radii_t)
        _ensure_series_lengths(
            self.surface_coverages,
            expected_length=len(coordinate_values),
            field_name="surface_coverages",
        )
        _ensure_series_lengths(
            self.gas_mole_fractions,
            expected_length=len(coordinate_values),
            field_name="gas_mole_fractions",
        )
        _ensure_series_lengths(
            self.molar_amounts,
            expected_length=len(coordinate_values),
            field_name="molar_amounts",
        )
        _ensure_series_lengths(
            self.molar_flows,
            expected_length=len(coordinate_values),
            field_name="molar_flows",
        )
        for fname in (
            "bulk_pressures_bar",
            "surface_pressures_bar",
            "carberry_numbers",
            "effectiveness_factors",
        ):
            _ensure_series_lengths(
                getattr(self, fname),
                expected_length=len(coordinate_values),
                field_name=fname,
            )
        if self.washcoat_radial_pressures_bar:
            if self.washcoat_radius_m is None:
                raise SchemaValidationError(
                    "washcoat_radial_pressures_bar requires washcoat_radius_m"
                )
            _ensure_series_lengths(
                self.washcoat_radial_pressures_bar,
                expected_length=len(self.washcoat_radius_m),
                field_name="washcoat_radial_pressures_bar",
            )

    @property
    def axial_positions_m(self) -> tuple[float, ...]:
        """Compatibility accessor for axial reactor outputs."""

        if self.coordinate_name != "axial_position_m":
            raise AttributeError(
                "axial_positions_m is only defined when coordinate_name == 'axial_position_m'"
            )
        return self.coordinate_values


@dataclass(frozen=True, slots=True)
class PolarizationCurveResult:
    """Canonical electrochemical polarization curve (mean-field bridge)."""

    metadata: RunMetadata
    potentials_V: tuple[float, ...]
    current_densities_A_per_cm2: tuple[float, ...]
    coverages: dict[str, tuple[float, ...]] = field(default_factory=dict)
    temperature_K: float | None = None
    pH: float | None = None
    tafel_fit: dict[str, object] | None = None
    applied_potentials_V: tuple[float, ...] | None = None
    interfacial_potentials_V: tuple[float, ...] | None = None
    partial_currents_A_per_cm2: dict[str, tuple[float, ...]] | None = None
    faradaic_efficiencies: dict[str, tuple[float, ...]] | None = None
    reaction_orders: dict[str, tuple[float, ...]] | None = None
    ph_reaction_order: tuple[float, ...] | None = None
    drc: dict[str, tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        potentials_V = tuple(float(value) for value in self.potentials_V)
        current_densities_A_per_cm2 = tuple(
            float(value) for value in self.current_densities_A_per_cm2
        )
        if not potentials_V or len(potentials_V) != len(current_densities_A_per_cm2):
            raise SchemaValidationError(
                "polarization curve requires matching potentials_V and current_densities lengths"
            )
        object.__setattr__(self, "potentials_V", potentials_V)
        object.__setattr__(self, "current_densities_A_per_cm2", current_densities_A_per_cm2)
        object.__setattr__(self, "coverages", _copy_series_mapping(self.coverages))
        for series in self.coverages.values():
            if len(series) != len(potentials_V):
                raise SchemaValidationError("polarization coverages must match potentials_V length")
        if self.temperature_K is not None:
            object.__setattr__(self, "temperature_K", float(self.temperature_K))
        if self.pH is not None:
            object.__setattr__(self, "pH", float(self.pH))
        if self.tafel_fit is not None:
            object.__setattr__(
                self,
                "tafel_fit",
                copy_metadata(self.tafel_fit, field_name="tafel_fit"),
            )
        for vec_name in (
            "applied_potentials_V",
            "interfacial_potentials_V",
            "ph_reaction_order",
        ):
            raw_vec = getattr(self, vec_name)
            if raw_vec is not None:
                vec = tuple(float(v) for v in raw_vec)
                if len(vec) != len(potentials_V):
                    raise SchemaValidationError(
                        f"polarization {vec_name} must match potentials_V length"
                    )
                object.__setattr__(self, vec_name, vec)
        for map_name in (
            "partial_currents_A_per_cm2",
            "faradaic_efficiencies",
            "reaction_orders",
            "drc",
        ):
            raw_map = getattr(self, map_name)
            if raw_map is not None:
                copied = _copy_series_mapping(dict(raw_map))
                _ensure_series_lengths(
                    copied, expected_length=len(potentials_V), field_name=map_name
                )
                object.__setattr__(self, map_name, copied)


@dataclass(frozen=True, slots=True)
class KMCSteadyStateResult:
    """Canonical lattice KMC steady-state statistics."""

    metadata: RunMetadata
    converged: bool
    warmup_events: int
    warmup_time_s: float
    production_events: int
    production_time_s: float
    total_time_s: float
    mean_coverages: dict[str, float] = field(default_factory=dict)
    process_tofs: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("warmup_events", "production_events"):
            event_value = int(getattr(self, field_name))
            if event_value < 0:
                raise SchemaValidationError(f"{field_name} must be >= 0")
            object.__setattr__(self, field_name, event_value)
        for field_name in ("warmup_time_s", "production_time_s", "total_time_s"):
            time_value = float(getattr(self, field_name))
            if time_value < 0.0:
                raise SchemaValidationError(f"{field_name} must be >= 0")
            object.__setattr__(self, field_name, time_value)
        object.__setattr__(
            self,
            "mean_coverages",
            copy_mapping_str_float(self.mean_coverages, field_name="mean_coverages"),
        )
        object.__setattr__(
            self,
            "process_tofs",
            copy_mapping_str_float(self.process_tofs, field_name="process_tofs"),
        )


@dataclass(frozen=True, slots=True)
class KMCTrajectoryFrame:
    """One sampled KMC trajectory frame."""

    step: int
    time_s: float
    event: str | None = None
    coverages: dict[str, float] = field(default_factory=dict)
    event_counts: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        step = int(self.step)
        if step < 0:
            raise SchemaValidationError("trajectory frame step must be >= 0")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "time_s", float(self.time_s))
        if self.event is not None:
            object.__setattr__(self, "event", ensure_non_empty_name("trajectory event", self.event))
        object.__setattr__(
            self, "coverages", copy_mapping_str_float(self.coverages, field_name="coverages")
        )
        object.__setattr__(
            self,
            "event_counts",
            copy_mapping_str_int(self.event_counts, field_name="event_counts"),
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="trajectory frame metadata"),
        )


@dataclass(frozen=True, slots=True)
class KMCTrajectoryResult:
    """Canonical KMC trajectory result surface."""

    metadata: RunMetadata
    frames: tuple[KMCTrajectoryFrame, ...]
    final_event_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frames = tuple(self.frames)
        if not frames:
            raise SchemaValidationError("trajectory result must define at least one frame")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(
            self,
            "final_event_counts",
            copy_mapping_str_int(self.final_event_counts, field_name="final_event_counts"),
        )


def _copy_series_mapping(mapping: dict[str, tuple[float, ...]]) -> dict[str, tuple[float, ...]]:
    copied: dict[str, tuple[float, ...]] = {}
    for raw_key, raw_values in mapping.items():
        key = ensure_non_empty_name("series key", str(raw_key))
        copied[key] = tuple(float(value) for value in raw_values)
    return copied


def _ensure_series_lengths(
    mapping: dict[str, tuple[float, ...]],
    *,
    expected_length: int,
    field_name: str,
) -> None:
    for key, values in mapping.items():
        if len(values) != expected_length:
            raise SchemaValidationError(
                f"{field_name}[{key}] length {len(values)} does not match expected length {expected_length}"
            )
