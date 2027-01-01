#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Execution-layer prepared-run and result types.

These types sit strictly above ``hetkin.compile``:

- compile produces family-specific runtime bundles
- execution prepares those bundles into explicit run requests
- execution returns benchmark-friendly result objects without modifying schema

The module intentionally avoids forcing mean-field and lattice runs into a
fully identical shape. They share metadata/status/diagnostics, but keep
family-specific observable payloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol, TypeAlias

import jax

from hetkin.compile import (
    CompiledLatticeProblem,
    CompiledLatticeState,
    CompiledMeanfieldProblem,
    CompiledMeanfieldState,
    LatticeRuntimeOptions,
    MeanfieldReactorContract,
    MeanfieldRuntimeContract,
    MeanfieldRuntimeOptions,
)
from hetkin.core import ThermoKineticParameters
from hetkin.electrochem import ElectrochemicalMicrokineticModel
from hetkin.lattice.geometry import KMCTrajectory
from hetkin.meanfield import MicrokineticModel
from hetkin.schema import KMCSteadyStateOptions, SolveMode, SolverFamily
from hetkin.schema.reactor import ReactorNetworkDef


class LatticeTrajectoryModel(Protocol):
    @property
    def lattice(self) -> object: ...

    @property
    def coverage_species(self) -> tuple[str, ...]: ...

    @property
    def _state(self) -> jax.Array: ...

    @_state.setter
    def _state(self, value: jax.Array) -> None: ...

    def run_trajectory_at_steps(
        self, *, key: jax.Array, sample_steps: jax.Array
    ) -> KMCTrajectory: ...


class ExecutionStatus(str, Enum):
    """Terminal execution states returned by the thin runner layer."""

    SUCCEEDED = "succeeded"
    NOT_CONVERGED = "not_converged"
    FAILED = "failed"


@dataclass(slots=True)
class FailureInfo:
    """Structured runtime failure payload.

    This is populated when the execution layer catches a solver/runtime
    exception and converts it into a result object instead of raising. Contract
    violations such as family/mode mismatch still raise dedicated execution
    errors directly.
    """

    error_type: str
    message: str
    recoverable: bool = False
    status_code: str | None = None
    failure_stage: str | None = None
    remediation_hint: str | None = None


@dataclass(slots=True)
class RuntimeMetadata:
    """Minimal run provenance for reproducibility.

    Fields in this object are restricted to information already available from
    compile artifacts and execution-time overrides. It is intentionally not the
    canonical schema output object.
    """

    problem_name: str
    solver_family: SolverFamily
    mode: SolveMode
    solver_label: str | None = None
    uses_electrochem: bool | None = None
    random_seed: int | None = None
    run_label: str | None = None
    runtime_options: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class Diagnostics:
    """Cross-family execution diagnostics available today.

    Not every field is meaningful for every solver family. Unsupported values
    remain ``None`` rather than being guessed.
    """

    iterations: int | None = None
    residual_norm: float | None = None
    dynamically_stable: bool | None = None
    leading_jacobian_eigenvalue: float | None = None
    jacobian_condition_number: float | None = None
    jacobian_rank: int | None = None
    final_time_s: float | None = None
    sample_count: int | None = None
    sample_steps: tuple[int, ...] = ()
    wall_time_s: float | None = None
    notes: tuple[str, ...] = ()
    capability_snapshot: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class LatticeTrajectorySampling:
    """Execution-time sampling contract for lattice trajectories.

    ``compile_default`` preserves the compile-layer sampling policy derived from
    lattice numerics. ``explicit_steps`` is an execution-layer override for custom
    sampling grids.
    """

    mode: Literal["compile_default", "explicit_steps"] = "compile_default"
    sample_steps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        sample_steps = tuple(int(value) for value in self.sample_steps)
        if self.mode == "explicit_steps":
            if not sample_steps:
                raise ValueError("explicit lattice sampling requires at least one sample step")
            previous = -1
            for step in sample_steps:
                if step < 0:
                    raise ValueError("lattice sample steps must be >= 0")
                if step <= previous:
                    raise ValueError("lattice sample steps must be strictly increasing")
                previous = step
        object.__setattr__(self, "sample_steps", sample_steps)


@dataclass(slots=True)
class OutputArtifactRef:
    """Optional pointer to serialized output material.

    The execution layer does not write artifacts in this round, but benchmark
    reporting will need a place to hang file references later.
    """

    kind: str
    path: str
    format: str | None = None
    description: str | None = None


@dataclass(slots=True)
class BasePreparedRun:
    """Common execution-time envelope produced by prepare_run()."""

    mode: SolveMode
    metadata: RuntimeMetadata


@dataclass(slots=True)
class PreparedMeanfieldRun(BasePreparedRun):
    """Prepared mean-field execution envelope.

    ``build_model()``, ``build_initial_state()`` and ``build_runtime_options()``
    are already resolved, but no solver call has happened yet.
    """

    compiled_problem: CompiledMeanfieldProblem
    model: MicrokineticModel | ElectrochemicalMicrokineticModel
    runtime_parameters: ThermoKineticParameters
    runtime_contract: MeanfieldRuntimeContract
    initial_state: CompiledMeanfieldState
    runtime_options: MeanfieldRuntimeOptions
    reactor_contract: MeanfieldReactorContract | None = None


@dataclass(slots=True)
class PreparedReactorNetworkRun(BasePreparedRun):
    """Prepared reactor-network execution envelope (experimental).

    ``mode`` is always ``SolveMode.REACTOR_PROFILE``; the network graph is
    carried as a validated schema object and solved by the reactor-network
    runner inside the canonical pipeline.
    """

    compiled_problem: CompiledMeanfieldProblem
    model: MicrokineticModel
    runtime_parameters: ThermoKineticParameters
    network_def: ReactorNetworkDef
    runtime_options: MeanfieldRuntimeOptions
    initial_state: CompiledMeanfieldState


@dataclass(slots=True)
class PreparedLatticeSteadyStateRun(BasePreparedRun):
    """Prepared lattice KMC steady-state execution envelope."""

    compiled_problem: CompiledLatticeProblem
    model: LatticeTrajectoryModel
    initial_state: CompiledLatticeState
    runtime_options: LatticeRuntimeOptions
    steady_state_options: KMCSteadyStateOptions


@dataclass(slots=True)
class PreparedLatticeRun(BasePreparedRun):
    """Prepared lattice execution envelope.

    The runtime model is built up front, but initial occupancy is still applied
    explicitly during execution to keep initialization visible and testable.
    """

    compiled_problem: CompiledLatticeProblem
    model: LatticeTrajectoryModel
    initial_state: CompiledLatticeState
    runtime_options: LatticeRuntimeOptions
    sampling: LatticeTrajectorySampling = field(default_factory=LatticeTrajectorySampling)
    random_key: jax.Array | None = None


@dataclass(slots=True)
class MeanfieldSteadyStateObservables:
    """Observables returned by a mean-field steady-state execution."""

    surface_coverages: dict[str, float]
    net_rates: dict[str, float]


@dataclass(slots=True)
class MeanfieldTransientObservables:
    """Observables returned by a mean-field transient execution."""

    times_s: tuple[float, ...]
    surface_coverages: dict[str, tuple[float, ...]]
    net_rates: dict[str, tuple[float, ...]]


@dataclass(slots=True)
class MeanfieldReactorProfileObservables:
    """Observables returned by a mean-field reactor-profile execution."""

    coordinate_name: str
    coordinate_values: tuple[float, ...]
    surface_coverages: dict[str, tuple[float, ...]]
    gas_mole_fractions: dict[str, tuple[float, ...]]
    molar_amounts: dict[str, tuple[float, ...]] | None = None
    molar_flows: dict[str, tuple[float, ...]] | None = None
    gas_temperatures_k: tuple[float, ...] | None = None
    reactor_type: str | None = None
    reactor_mode: str | None = None
    site_loading_mol: float | None = None
    bulk_pressures_bar: dict[str, tuple[float, ...]] | None = None
    surface_pressures_bar: dict[str, tuple[float, ...]] | None = None
    carberry_numbers: dict[str, tuple[float, ...]] | None = None
    effectiveness_factors: dict[str, tuple[float, ...]] | None = None
    peclet_numbers: dict[str, float] | None = None
    washcoat_radius_m: tuple[float, ...] | None = None
    washcoat_radial_pressures_bar: dict[str, tuple[float, ...]] | None = None


@dataclass(slots=True)
class LatticeSteadyStateObservables:
    """Statistics returned by canonical lattice KMC steady-state execution."""

    warmup_events: int
    warmup_time_s: float
    production_events: int
    production_time_s: float
    total_time_s: float
    mean_coverages: dict[str, float]
    process_tofs: dict[str, float]


@dataclass(slots=True)
class LatticeTrajectoryObservables:
    """Observables returned by a lattice trajectory execution."""

    times_s: tuple[float, ...]
    coverages: dict[str, tuple[float, ...]]
    sample_steps: tuple[int, ...]


class ExecutionResultProtocol(Protocol):
    """Shared protocol for all execution results."""

    status: ExecutionStatus
    metadata: RuntimeMetadata
    diagnostics: Diagnostics
    failure: FailureInfo | None
    converged: bool | None
    artifacts: tuple[OutputArtifactRef, ...]


@dataclass(slots=True)
class BaseExecutionResult:
    """Shared execution result surface across solver families."""

    status: ExecutionStatus
    metadata: RuntimeMetadata
    diagnostics: Diagnostics
    failure: FailureInfo | None = None
    converged: bool | None = None
    artifacts: tuple[OutputArtifactRef, ...] = ()


@dataclass(slots=True)
class MeanfieldSteadyStateResult(BaseExecutionResult):
    """Execution result for mean-field steady-state runs."""

    observables: MeanfieldSteadyStateObservables | None = None


@dataclass(slots=True)
class MeanfieldTransientResult(BaseExecutionResult):
    """Execution result for mean-field transient runs."""

    observables: MeanfieldTransientObservables | None = None


@dataclass(slots=True)
class MeanfieldReactorProfileResult(BaseExecutionResult):
    """Execution result for mean-field reactor-profile runs."""

    observables: MeanfieldReactorProfileObservables | None = None


@dataclass(slots=True)
class MeanfieldReactorNetworkNodeObservables:
    """Per-node observables of a reactor-network run."""

    reactor_type: str
    surface_coverages: dict[str, tuple[float, ...]]
    gas_mole_fractions: dict[str, tuple[float, ...]]
    molar_flows: dict[str, tuple[float, ...]] | None = None
    molar_amounts: dict[str, tuple[float, ...]] | None = None
    gas_temperatures_k: tuple[float, ...] | None = None


@dataclass(slots=True)
class MeanfieldReactorNetworkObservables:
    """Observables returned by a reactor-network execution (experimental)."""

    times_s: tuple[float, ...]
    nodes: dict[str, MeanfieldReactorNetworkNodeObservables]


@dataclass(slots=True)
class MeanfieldReactorNetworkResult(BaseExecutionResult):
    """Execution result for reactor-network runs (experimental)."""

    observables: MeanfieldReactorNetworkObservables | None = None


@dataclass(slots=True)
class MeanfieldPolarizationObservables:
    """Observables from an electrochemical polarization sweep."""

    potentials_V: tuple[float, ...]
    current_densities_A_per_cm2: tuple[float, ...]
    coverages: dict[str, tuple[float, ...]]
    temperature_K: float
    pH: float
    tafel_fit: dict[str, object] | None = None


@dataclass(slots=True)
class MeanfieldPolarizationResult(BaseExecutionResult):
    """Execution result for mean-field polarization runs."""

    observables: MeanfieldPolarizationObservables | None = None


@dataclass(slots=True)
class LatticeSteadyStateResult(BaseExecutionResult):
    """Execution result for lattice KMC steady-state runs."""

    observables: LatticeSteadyStateObservables | None = None


@dataclass(slots=True)
class LatticeTrajectoryResult(BaseExecutionResult):
    """Execution result for lattice trajectory runs."""

    observables: LatticeTrajectoryObservables | None = None


PreparedRun = (
    PreparedMeanfieldRun
    | PreparedReactorNetworkRun
    | PreparedLatticeRun
    | PreparedLatticeSteadyStateRun
)
ExecutionResult = (
    MeanfieldSteadyStateResult
    | MeanfieldTransientResult
    | MeanfieldReactorProfileResult
    | MeanfieldPolarizationResult
    | MeanfieldReactorNetworkResult
    | LatticeTrajectoryResult
    | LatticeSteadyStateResult
)
CompiledProblem: TypeAlias = CompiledMeanfieldProblem | CompiledLatticeProblem
