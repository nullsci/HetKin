#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical solver request schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_closed_interval,
    ensure_integer,
    ensure_non_empty_name,
    ensure_non_negative,
    ensure_positive,
)


class SolverFamily(str, Enum):
    """Solver family selector."""

    MEANFIELD = "meanfield"
    LATTICE_KMC = "lattice_kmc"


class SolveMode(str, Enum):
    """Canonical solve modes across solver families."""

    STEADY_STATE = "steady_state"
    TRANSIENT = "transient"
    REACTOR_PROFILE = "reactor_profile"
    POLARIZATION = "polarization"
    TRAJECTORY = "trajectory"
    KMC_STEADY_STATE = "kmc_steady_state"


MeanfieldSolverMethod = Literal[
    "auto",
    "newton",
    "log_newton",
    "numbers_squared",
    "numbers_exponential",
]
_MEANFIELD_SOLVER_METHODS = {
    "auto",
    "newton",
    "log_newton",
    "numbers_squared",
    "numbers_exponential",
}


@dataclass(frozen=True, slots=True)
class MeanfieldNumerics:
    """Numerical controls for mean-field solvers."""

    steady_state_tolerance: float = 1.0e-10
    max_newton_iterations: int = 100
    transient_end_time_s: float | None = None
    transient_time_points: int = 200
    solver_method: MeanfieldSolverMethod = "auto"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "steady_state_tolerance",
            ensure_positive(self.steady_state_tolerance, field_name="steady_state_tolerance"),
        )
        iterations = ensure_integer(self.max_newton_iterations, field_name="max_newton_iterations")
        if iterations <= 0:
            raise SchemaValidationError("max_newton_iterations must be > 0")
        object.__setattr__(self, "max_newton_iterations", iterations)
        if self.transient_end_time_s is not None:
            object.__setattr__(
                self,
                "transient_end_time_s",
                ensure_positive(self.transient_end_time_s, field_name="transient_end_time_s"),
            )
        points = ensure_integer(self.transient_time_points, field_name="transient_time_points")
        if points <= 0:
            raise SchemaValidationError("transient_time_points must be > 0")
        object.__setattr__(self, "transient_time_points", points)
        method = str(self.solver_method).strip()
        if method not in _MEANFIELD_SOLVER_METHODS:
            choices = ", ".join(sorted(_MEANFIELD_SOLVER_METHODS))
            raise SchemaValidationError(f"solver_method must be one of {choices} (got {method!r})")
        object.__setattr__(self, "solver_method", method)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="meanfield numerics metadata"),
        )


@dataclass(frozen=True, slots=True)
class LatticeNumerics:
    """Numerical controls for lattice KMC solvers."""

    max_events: int
    random_seed: int
    sampling_interval: int = 1
    warmup_events: int = 0
    backend: Literal["python_baseline", "numba"] = "python_baseline"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        max_events = ensure_integer(self.max_events, field_name="max_events")
        random_seed = ensure_integer(self.random_seed, field_name="random_seed")
        sampling_interval = ensure_integer(self.sampling_interval, field_name="sampling_interval")
        warmup_events = ensure_integer(self.warmup_events, field_name="warmup_events")
        backend = str(self.backend)
        if backend not in {"python_baseline", "numba"}:
            raise SchemaValidationError(
                f"lattice backend must be 'python_baseline' or 'numba' (got {backend!r})"
            )
        if max_events <= 0:
            raise SchemaValidationError("max_events must be > 0")
        if sampling_interval <= 0:
            raise SchemaValidationError("sampling_interval must be > 0")
        if warmup_events < 0:
            raise SchemaValidationError("warmup_events must be >= 0")
        object.__setattr__(self, "max_events", max_events)
        object.__setattr__(self, "random_seed", random_seed)
        object.__setattr__(self, "sampling_interval", sampling_interval)
        object.__setattr__(self, "warmup_events", warmup_events)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="lattice numerics metadata"),
        )


@dataclass(frozen=True, slots=True)
class KMCSteadyStateOptions:
    """Online detection and production controls for canonical KMC steady state."""

    window_events: int = 5_000
    n_windows: int = 10
    tolerance: float = 0.05
    min_warmup_events: int = 10_000
    max_total_events: int = 10_000_000
    production_events: int = 100_000
    production_samples: int = 200

    def __post_init__(self) -> None:
        for field_name in (
            "window_events",
            "n_windows",
            "max_total_events",
            "production_events",
            "production_samples",
        ):
            value = ensure_integer(getattr(self, field_name), field_name=field_name)
            if value <= 0:
                raise SchemaValidationError(f"{field_name} must be > 0")
            object.__setattr__(self, field_name, value)
        min_warmup_events = ensure_integer(self.min_warmup_events, field_name="min_warmup_events")
        if min_warmup_events < 0:
            raise SchemaValidationError("min_warmup_events must be >= 0")
        object.__setattr__(self, "min_warmup_events", min_warmup_events)
        if self.n_windows < 2 or self.n_windows % 2:
            raise SchemaValidationError("n_windows must be an even integer >= 2")
        if self.max_total_events < self.min_warmup_events:
            raise SchemaValidationError("max_total_events must be >= min_warmup_events")
        tolerance = ensure_positive(self.tolerance, field_name="tolerance")
        object.__setattr__(self, "tolerance", tolerance)


@dataclass(frozen=True, slots=True)
class KmcAccelerationDef:
    """Schema-level configuration for KMC time-acceleration algorithms.

    Selects a strategy and exposes the union of all strategy-specific
    parameters with sensible defaults.  The execution layer maps this
    to the concrete ``RateRescalingConfig`` /
    ``TemporalAccelerationConfig`` objects.

    Parameters
    ----------
    strategy:
        Acceleration method.  One of ``"none"``, ``"superbasin"``,
        ``"rate_rescaling"``, ``"tau_leaping"``.  Only ``"none"`` and
        ``"rate_rescaling"`` are implemented: the schema still accepts the
        ``"superbasin"`` / ``"tau_leaping"`` spellings (the published
        ``problem-v0.2`` JSON contract enumerates them), but both are
        *reserved, not implemented* — canonical compile rejects them with
        ``SchemaValidationError``, and direct ``AcceleratedKMC`` use fails
        closed with ``ValueError`` at ``set_acceleration_strategy`` during
        configuration.
    detection_window:
        (rate_rescaling) Events between equilibration checks.
    equilibration_threshold:
        (rate_rescaling) Imbalance threshold.
    max_rescale_factor:
        (rate_rescaling) Upper bound on rate-constant rescaling.
    tau_epsilon:
        (reserved for tau_leaping; currently unused).
    min_events_per_step:
        (rate_rescaling) Minimum forward events before a reaction pair can be
        classified as quasi-equilibrated.
    """

    strategy: str = "none"
    detection_window: int = 10_000
    equilibration_threshold: float = 0.05
    max_rescale_factor: float = 1e6
    tau_epsilon: float = 0.03
    min_events_per_step: int = 50

    def __post_init__(self) -> None:
        strategy = str(self.strategy).strip().lower()
        # "superbasin" and "tau_leaping" remain valid spellings for the
        # published JSON contract, but no implementation backs them: canonical
        # compile fails closed and AcceleratedKMC rejects them with ValueError
        # at set_acceleration_strategy (configuration time).
        valid_strategies = {"none", "superbasin", "rate_rescaling", "tau_leaping"}
        if strategy not in valid_strategies:
            raise SchemaValidationError(
                f"kmc acceleration strategy must be one of {sorted(valid_strategies)}; "
                f"got {strategy!r}"
            )
        object.__setattr__(self, "strategy", strategy)
        dw = ensure_integer(self.detection_window, field_name="detection_window")
        if dw <= 0:
            raise SchemaValidationError("detection_window must be > 0")
        object.__setattr__(self, "detection_window", dw)
        et = ensure_positive(self.equilibration_threshold, field_name="equilibration_threshold")
        if et >= 1.0:
            raise SchemaValidationError("equilibration_threshold must be in (0, 1)")
        object.__setattr__(self, "equilibration_threshold", et)
        mrf = ensure_positive(self.max_rescale_factor, field_name="max_rescale_factor")
        if mrf < 1.0:
            raise SchemaValidationError("max_rescale_factor must be >= 1")
        object.__setattr__(self, "max_rescale_factor", mrf)
        te = ensure_positive(self.tau_epsilon, field_name="tau_epsilon")
        if te <= 0.0:
            raise SchemaValidationError("tau_epsilon must be > 0")
        object.__setattr__(self, "tau_epsilon", te)
        min_events = ensure_integer(
            self.min_events_per_step,
            field_name="min_events_per_step",
        )
        if min_events <= 0:
            raise SchemaValidationError("min_events_per_step must be > 0")
        object.__setattr__(self, "min_events_per_step", min_events)


@dataclass(frozen=True, slots=True)
class ReactorEnergyOptions:
    """Energy balance configuration for non-isothermal reactor operation."""

    energy_balance: bool = False
    wall_temperature: float | None = None
    heat_transfer_coefficient: float | None = None
    inlet_temperature: float | None = None
    radiation_emissivity: float | None = None
    radiation_view_factor: float | None = None

    def __post_init__(self) -> None:
        if self.wall_temperature is not None:
            wt = ensure_positive(self.wall_temperature, field_name="wall_temperature")
            if wt <= 0.0:
                raise SchemaValidationError("wall_temperature must be > 0")
            object.__setattr__(self, "wall_temperature", wt)
        if self.heat_transfer_coefficient is not None:
            htc = ensure_non_negative(
                self.heat_transfer_coefficient,
                field_name="heat_transfer_coefficient",
            )
            if htc < 0.0:
                raise SchemaValidationError("heat_transfer_coefficient must be >= 0")
            object.__setattr__(self, "heat_transfer_coefficient", htc)
        if self.inlet_temperature is not None:
            it = ensure_positive(self.inlet_temperature, field_name="inlet_temperature")
            if it <= 0.0:
                raise SchemaValidationError("inlet_temperature must be > 0")
            object.__setattr__(self, "inlet_temperature", it)
        if self.radiation_emissivity is not None:
            re = ensure_closed_interval(
                self.radiation_emissivity,
                field_name="radiation_emissivity",
            )
            if re < 0.0 or re > 1.0:
                raise SchemaValidationError("radiation_emissivity must be between 0 and 1")
            object.__setattr__(self, "radiation_emissivity", re)
        if self.radiation_view_factor is not None:
            rvf = ensure_non_negative(
                self.radiation_view_factor,
                field_name="radiation_view_factor",
            )
            if rvf < 0.0:
                raise SchemaValidationError("radiation_view_factor must be >= 0")
            object.__setattr__(self, "radiation_view_factor", rvf)


@dataclass(frozen=True, slots=True)
class SolverRequest:
    """One explicit solver request with family-specific numerics."""

    family: SolverFamily
    mode: SolveMode
    meanfield: MeanfieldNumerics | None = None
    lattice: LatticeNumerics | None = None
    kmc_steady_state: KMCSteadyStateOptions | None = None
    acceleration: KmcAccelerationDef | None = None
    reactor_energy: ReactorEnergyOptions | None = None
    label: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family is SolverFamily.MEANFIELD:
            if (
                self.lattice is not None
                or self.kmc_steady_state is not None
                or self.acceleration is not None
            ):
                raise SchemaValidationError(
                    "meanfield solver request must not include lattice numerics, KMC options, "
                    "or KMC acceleration"
                )
            if self.mode not in {
                SolveMode.STEADY_STATE,
                SolveMode.TRANSIENT,
                SolveMode.REACTOR_PROFILE,
                SolveMode.POLARIZATION,
            }:
                raise SchemaValidationError(
                    "meanfield solver request currently supports steady_state, transient, "
                    "reactor_profile, or polarization mode only"
                )
        if self.family is SolverFamily.LATTICE_KMC:
            if self.meanfield is not None:
                raise SchemaValidationError(
                    "lattice solver request must not include meanfield numerics"
                )
            if self.mode not in {SolveMode.TRAJECTORY, SolveMode.KMC_STEADY_STATE}:
                raise SchemaValidationError(
                    "lattice solver request currently supports trajectory or kmc_steady_state mode only"
                )
            if self.lattice is None:
                raise SchemaValidationError("lattice solver request requires lattice numerics")
            if self.mode is SolveMode.TRAJECTORY and self.kmc_steady_state is not None:
                raise SchemaValidationError(
                    "lattice trajectory mode must not include kmc_steady_state options"
                )
            if self.mode is SolveMode.KMC_STEADY_STATE and self.acceleration is not None:
                raise SchemaValidationError(
                    "lattice kmc_steady_state mode must not include trajectory acceleration"
                )
            if self.mode is SolveMode.KMC_STEADY_STATE and self.kmc_steady_state is None:
                raise SchemaValidationError(
                    "lattice kmc_steady_state mode requires kmc_steady_state options"
                )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="solver metadata"),
        )
        if self.label is not None:
            object.__setattr__(self, "label", ensure_non_empty_name("solver label", self.label))
