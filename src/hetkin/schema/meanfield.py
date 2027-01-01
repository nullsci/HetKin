#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical schema for mean-field robustness and analysis options.

Additive, backward-compatible schema surface for the mean-field solver
robustness extensions (Boltzmann multi-guess initialisation, ODE fallback,
isobaric/isochoric pressure mode) and the analysis workflows (isotherms,
multi-phase surfaces).  All dataclasses are self-contained with defaults, so
existing payloads are unaffected; import as ``hetkin.schema.meanfield``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_non_empty_name,
    ensure_positive,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


class PressureMode(str, Enum):
    """Pressure closure for mean-field steady-state solves."""

    ISOBARIC = "isobaric"
    ISOCHORIC = "isochoric"


@dataclass(frozen=True, slots=True)
class MeanfieldRobustnessOptions:
    """Robustness options for mean-field steady-state solves.

    Parameters
    ----------
    multi_guess:
        Solve from the best of several Boltzmann-weighted initial guesses
        (:meth:`MicrokineticModel.solve_steady_state_coverages_multi_guess`).
    n_guesses:
        Number of candidate guesses when ``multi_guess`` is enabled.
    ode_fallback:
        Relax stalled Newton iterates with the Diffrax transient path inside
        the ``"auto"`` solver.
    pressure_mode:
        ``"isobaric"`` (fixed partial pressures) or ``"isochoric"`` (closed
        gas-element inventory; pressures derived from the coverages).
    gas_inventory:
        Element -> amount mapping for the isochoric closure.
    gas_scale:
        Amount-to-bar conversion factor for the isochoric closure.
    metadata:
        Free-form metadata.
    """

    multi_guess: bool = True
    n_guesses: int = 8
    ode_fallback: bool = True
    pressure_mode: str = "isobaric"
    gas_inventory: dict[str, float] = field(default_factory=dict)
    gas_scale: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mode = str(self.pressure_mode).strip().lower()
        if mode not in {"isobaric", "isochoric"}:
            raise SchemaValidationError(
                f"pressure_mode must be 'isobaric' or 'isochoric' (got {self.pressure_mode!r})"
            )
        object.__setattr__(self, "pressure_mode", mode)
        n = int(self.n_guesses)
        if n < 1:
            raise SchemaValidationError("n_guesses must be >= 1")
        object.__setattr__(self, "n_guesses", n)
        inventory = {str(k): float(v) for k, v in dict(self.gas_inventory).items()}
        for element, amount in inventory.items():
            if amount < 0.0:
                raise SchemaValidationError(f"gas_inventory[{element!r}] must be >= 0")
        object.__setattr__(self, "gas_inventory", inventory)
        if self.gas_scale is not None:
            scale = float(self.gas_scale)
            if scale <= 0.0:
                raise SchemaValidationError("gas_scale must be > 0")
            object.__setattr__(self, "gas_scale", scale)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="meanfield robustness metadata"),
        )


@runtime_checkable
class _PressureModeModel(Protocol):
    """Structural type of the solver surface this helper wires options into.

    Checking the ``set_pressure_mode`` method structurally (instead of
    ``isinstance`` against :class:`hetkin.meanfield.model.MicrokineticModel`)
    keeps the schema layer free of any import edge into the JAX model layer.
    """

    def set_pressure_mode(
        self,
        mode: str,
        *,
        gas_inventory: Mapping[str, float] | None = ...,
        gas_scale: float | None = ...,
    ) -> object: ...


def apply_meanfield_robustness(model: object, options: MeanfieldRobustnessOptions) -> None:
    """Apply robustness options to a ``MicrokineticModel`` in place.

    Wiring helper between the canonical schema and the solver: sets the
    pressure mode / inventory / scale via
    :meth:`MicrokineticModel.set_pressure_mode`.  The multi-guess and ODE
    fallback flags are solver-level controls that the caller uses to select
    the solve entry point; they are validated here for round-tripping.
    """
    if not isinstance(model, _PressureModeModel):
        raise TypeError("apply_meanfield_robustness requires a MicrokineticModel")
    if options.pressure_mode == "isochoric" or options.gas_inventory or options.gas_scale:
        model.set_pressure_mode(
            options.pressure_mode,
            gas_inventory=options.gas_inventory,
            gas_scale=options.gas_scale,
        )


@dataclass(frozen=True, slots=True)
class IsothermSpec:
    """Isotherm analysis request (equilibrium coverage vs pressure)."""

    pressures_bar: tuple[float, ...]
    target_gas: str
    mode: Literal["kinetic", "thermodynamic"] = "kinetic"
    temperature_k: float | None = None
    fixed_pressures_bar: dict[str, float] = field(default_factory=dict)
    tolerance: float = 1.0e-8
    max_iterations: int = 64
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pressures = tuple(float(p) for p in self.pressures_bar)
        if not pressures:
            raise SchemaValidationError("pressures_bar must be non-empty")
        if any(p <= 0.0 for p in pressures):
            raise SchemaValidationError("pressures_bar values must be > 0")
        object.__setattr__(self, "pressures_bar", pressures)
        object.__setattr__(
            self,
            "target_gas",
            ensure_non_empty_name("isotherm target gas", self.target_gas),
        )
        mode = str(self.mode).strip().lower()
        if mode not in {"kinetic", "thermodynamic"}:
            raise SchemaValidationError(
                f"isotherm mode must be 'kinetic' or 'thermodynamic' (got {self.mode!r})"
            )
        object.__setattr__(self, "mode", mode)
        if self.temperature_k is not None:
            object.__setattr__(
                self,
                "temperature_k",
                ensure_positive(self.temperature_k, field_name="temperature_k"),
            )
        fixed = {str(k): float(v) for k, v in dict(self.fixed_pressures_bar).items()}
        for name, value in fixed.items():
            if value < 0.0:
                raise SchemaValidationError(f"fixed_pressures_bar[{name!r}] must be >= 0")
        object.__setattr__(self, "fixed_pressures_bar", fixed)
        object.__setattr__(
            self,
            "tolerance",
            ensure_positive(self.tolerance, field_name="isotherm tolerance"),
        )
        iters = int(self.max_iterations)
        if iters <= 0:
            raise SchemaValidationError("isotherm max_iterations must be > 0")
        object.__setattr__(self, "max_iterations", iters)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="isotherm metadata"),
        )


@dataclass(frozen=True, slots=True)
class SurfacePhaseSpec:
    """One surface phase of a multi-phase surface model."""

    label: str
    site_fraction: float = 1.0
    site_density: float | None = None
    species_energy_shift_ev: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", ensure_non_empty_name("phase label", self.label))
        object.__setattr__(
            self,
            "site_fraction",
            ensure_positive(self.site_fraction, field_name="site_fraction"),
        )
        if self.site_density is not None:
            object.__setattr__(
                self,
                "site_density",
                ensure_positive(self.site_density, field_name="site_density"),
            )
        object.__setattr__(
            self,
            "species_energy_shift_ev",
            {str(k): float(v) for k, v in dict(self.species_energy_shift_ev).items()},
        )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="phase metadata"),
        )


@dataclass(frozen=True, slots=True)
class MultiPhaseSpec:
    """Multi-surface-phase model specification (terrace + step, ...)."""

    phases: tuple[SurfacePhaseSpec, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.phases:
            raise SchemaValidationError("MultiPhaseSpec requires at least one phase")
        labels = [phase.label for phase in self.phases]
        if len(set(labels)) != len(labels):
            raise SchemaValidationError(f"duplicate phase labels: {labels}")
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="multiphase metadata"),
        )


@dataclass(frozen=True, slots=True)
class ReactorBedOptions:
    """Physical bed parameters for slab-PFR reactors (experimental).

    All fields are optional with defaults, so the dataclass is additive and
    backward compatible.  The catalyst mass follows the solid (skeletal)
    density convention: ``mass = bed_density * (1 - void_fraction) * A * L``,
    and the total site loading is ``site_density_mol_per_kg * mass``.
    """

    bed_density_kg_m3: float | None = None
    site_density_mol_per_kg: float | None = None
    void_fraction: float = 0.4
    cross_section_area_m2: float | None = None
    length_m: float | None = None
    friction_coefficient: float = 0.0
    particle_diameter_m: float | None = None
    viscosity_pa_s: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bed_density_kg_m3 is not None:
            object.__setattr__(
                self,
                "bed_density_kg_m3",
                ensure_positive(self.bed_density_kg_m3, field_name="bed_density_kg_m3"),
            )
        if self.site_density_mol_per_kg is not None:
            object.__setattr__(
                self,
                "site_density_mol_per_kg",
                ensure_positive(self.site_density_mol_per_kg, field_name="site_density_mol_per_kg"),
            )
        object.__setattr__(
            self,
            "void_fraction",
            ensure_positive(self.void_fraction, field_name="void_fraction"),
        )
        if self.void_fraction >= 1.0:
            raise SchemaValidationError("void_fraction must be < 1")
        if self.cross_section_area_m2 is not None:
            object.__setattr__(
                self,
                "cross_section_area_m2",
                ensure_positive(self.cross_section_area_m2, field_name="cross_section_area_m2"),
            )
        if self.length_m is not None:
            object.__setattr__(
                self,
                "length_m",
                ensure_positive(self.length_m, field_name="length_m"),
            )
        object.__setattr__(
            self,
            "friction_coefficient",
            max(float(self.friction_coefficient), 0.0),
        )
        if self.particle_diameter_m is not None:
            object.__setattr__(
                self,
                "particle_diameter_m",
                ensure_positive(self.particle_diameter_m, field_name="particle_diameter_m"),
            )
        if self.viscosity_pa_s is not None:
            object.__setattr__(
                self,
                "viscosity_pa_s",
                ensure_positive(self.viscosity_pa_s, field_name="viscosity_pa_s"),
            )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="bed options metadata"),
        )

    def resolve_catalyst_mass_kg(self) -> float:
        """Catalyst mass from bed geometry, solid density, and void fraction."""

        bed_density = self.bed_density_kg_m3
        cross_section_area = self.cross_section_area_m2
        length = self.length_m
        if bed_density is None or cross_section_area is None or length is None:
            raise SchemaValidationError(
                "bed density, cross-section area, and length are required "
                "to resolve the catalyst mass"
            )
        volume_bed_m3 = float(cross_section_area) * float(length)
        solid_fraction = 1.0 - self.void_fraction
        return float(bed_density) * solid_fraction * volume_bed_m3

    def resolve_loading_mol(self) -> float:
        """Total surface site loading (mol) from bed parameters."""

        if self.site_density_mol_per_kg is None:
            raise SchemaValidationError(
                "site_density_mol_per_kg is required to resolve the site loading"
            )
        return self.site_density_mol_per_kg * self.resolve_catalyst_mass_kg()

    def to_parameters_dict(self) -> dict[str, object]:
        """Flattened parameter mapping for runner/sweep payloads."""

        return {
            "bed_density_kg_m3": self.bed_density_kg_m3,
            "site_density_mol_per_kg": self.site_density_mol_per_kg,
            "void_fraction": self.void_fraction,
            "cross_section_area_m2": self.cross_section_area_m2,
            "length_m": self.length_m,
            "friction_coefficient": self.friction_coefficient,
            "particle_diameter_m": self.particle_diameter_m,
            "viscosity_pa_s": self.viscosity_pa_s,
        }


@dataclass(frozen=True, slots=True)
class TemperatureProgramSpec:
    """TPR/TPO temperature-programmed experiment spec (experimental).

    ``mode`` selects the atmosphere: ``"tpr"`` flows a reducing gas (H2),
    ``"tpo"`` flows an oxidizing gas (O2).  Temperature ramps linearly from
    ``temperature_start_k`` at ``ramp_rate_k_per_s``.
    """

    reactant_gas: str
    temperature_start_k: float
    temperature_end_k: float
    ramp_rate_k_per_s: float
    mode: str = "tpr"
    reactant_pressure_bar: float = 0.05
    num_points: int = 200
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mode = str(self.mode).strip().lower()
        if mode not in {"tpr", "tpo"}:
            raise SchemaValidationError(
                f"temperature-program mode must be 'tpr' or 'tpo' (got {self.mode!r})"
            )
        object.__setattr__(self, "mode", mode)
        object.__setattr__(
            self,
            "reactant_gas",
            ensure_non_empty_name("temperature-program reactant gas", self.reactant_gas),
        )
        object.__setattr__(
            self,
            "temperature_start_k",
            ensure_positive(self.temperature_start_k, field_name="temperature_start_k"),
        )
        object.__setattr__(
            self,
            "temperature_end_k",
            ensure_positive(self.temperature_end_k, field_name="temperature_end_k"),
        )
        if self.temperature_end_k <= self.temperature_start_k:
            raise SchemaValidationError(
                "temperature_end_k must be greater than temperature_start_k"
            )
        object.__setattr__(
            self,
            "ramp_rate_k_per_s",
            ensure_positive(self.ramp_rate_k_per_s, field_name="ramp_rate_k_per_s"),
        )
        object.__setattr__(
            self,
            "reactant_pressure_bar",
            ensure_positive(self.reactant_pressure_bar, field_name="reactant_pressure_bar"),
        )
        points = int(self.num_points)
        if points < 2:
            raise SchemaValidationError("temperature-program num_points must be >= 2")
        object.__setattr__(self, "num_points", points)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="temperature-program metadata"),
        )
