#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Lattice execution helpers.

This module keeps lattice execution explicit:

- the compile layer produces model/state/options separately
- the execution layer applies initial occupancy immediately before runtime use
- trajectory sampling policy is chosen here, not in ``io.py``
"""

from __future__ import annotations

from collections.abc import Sequence
import time

import jax
import jax.numpy as jnp

from hetkin.lattice import (
    AcceleratedKMC,
    EventDrivenKMC,
    SteadyStateDetectionConfig,
    run_to_steady_state,
)
from hetkin.schema import SolveMode

from .errors import FamilyMismatchError, ModeMismatchError
from .types import (
    Diagnostics,
    ExecutionStatus,
    FailureInfo,
    LatticeSteadyStateObservables,
    LatticeSteadyStateResult,
    LatticeTrajectoryObservables,
    LatticeTrajectoryResult,
    PreparedLatticeRun,
    PreparedLatticeSteadyStateRun,
)


def run_lattice_steady_state(
    prepared_run: PreparedLatticeSteadyStateRun,
) -> LatticeSteadyStateResult:
    """Execute online KMC steady-state detection and production sampling."""

    _require_lattice_mode(prepared_run, expected_mode=SolveMode.KMC_STEADY_STATE)
    started = time.perf_counter()
    try:
        model = prepared_run.model
        if not isinstance(model, EventDrivenKMC):
            raise FamilyMismatchError(
                "prepared lattice steady-state run requires an EventDrivenKMC runtime model"
            )
        prepared_run.compiled_problem.initialize_model_state(
            model,
            initial_state=prepared_run.initial_state,
        )
        options = prepared_run.steady_state_options
        steady = run_to_steady_state(
            model,
            detection=SteadyStateDetectionConfig(
                window_events=options.window_events,
                n_windows=options.n_windows,
                tolerance=options.tolerance,
                min_warmup_events=options.min_warmup_events,
                max_total_events=options.max_total_events,
            ),
            production_events=options.production_events,
            production_samples=options.production_samples,
        )
        status = ExecutionStatus.SUCCEEDED if steady.converged else ExecutionStatus.NOT_CONVERGED
        return LatticeSteadyStateResult(
            status=status,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                final_time_s=steady.total_time_s,
                wall_time_s=time.perf_counter() - started,
                notes=(
                    f"warmup_events={steady.warmup_events}",
                    f"production_events={steady.production_events}",
                ),
                capability_snapshot={
                    "family": prepared_run.metadata.solver_family.value,
                    "mode": prepared_run.metadata.mode.value,
                    "runtime_contract": "lattice_kmc_steady_state",
                },
            ),
            converged=steady.converged,
            observables=LatticeSteadyStateObservables(
                warmup_events=steady.warmup_events,
                warmup_time_s=steady.warmup_time_s,
                production_events=steady.production_events,
                production_time_s=steady.production_time_s,
                total_time_s=steady.total_time_s,
                mean_coverages=dict(steady.mean_coverages),
                process_tofs={} if steady.tof_stats is None else dict(steady.tof_stats),
            ),
        )
    except Exception as exc:  # pragma: no cover - failure path mirrors trajectory execution.
        return LatticeSteadyStateResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot={
                    "family": prepared_run.metadata.solver_family.value,
                    "mode": prepared_run.metadata.mode.value,
                    "runtime_contract": "lattice_kmc_steady_state",
                },
            ),
            failure=FailureInfo(
                error_type=type(exc).__name__,
                message=str(exc),
                status_code="lattice.steady_state_execution_failed",
                failure_stage="run",
                remediation_hint=(
                    "Inspect KMC steady-state detection budgets, enabled events, and initial state."
                ),
            ),
        )


def run_trajectory(
    prepared_run: PreparedLatticeRun,
    *,
    sample_steps: Sequence[int] | jax.Array | None = None,
) -> LatticeTrajectoryResult:
    """Execute one prepared lattice trajectory run.

    If ``sample_steps`` is omitted, the execution layer uses the sampling
    contract already attached to the prepared run. That contract defaults to
    the compile-layer sampling policy and can be overridden explicitly for
    benchmark-imposed sample points.
    """

    _require_lattice_mode(prepared_run, expected_mode=SolveMode.TRAJECTORY)
    started = time.perf_counter()
    try:
        model = prepared_run.model
        if not isinstance(model, EventDrivenKMC):
            raise FamilyMismatchError(
                "prepared lattice run requires an EventDrivenKMC runtime model"
            )
        prepared_run.compiled_problem.initialize_model_state(
            model,
            initial_state=prepared_run.initial_state,
        )
        if sample_steps is not None:
            steps = jnp.asarray(sample_steps, dtype=jnp.int32)
            sampling_mode = "explicit_steps"
        elif prepared_run.sampling.mode == "explicit_steps":
            steps = jnp.asarray(prepared_run.sampling.sample_steps, dtype=jnp.int32)
            sampling_mode = prepared_run.sampling.mode
        else:
            steps = prepared_run.runtime_options.sample_steps()
            sampling_mode = prepared_run.sampling.mode
        key = (
            prepared_run.random_key
            if prepared_run.random_key is not None
            else jax.random.PRNGKey(prepared_run.runtime_options.random_seed)
        )
        acceleration_diagnostics: dict[str, object] | None = None
        if isinstance(model, AcceleratedKMC):
            trajectory = model.run_canonical_trajectory_at_steps(
                key=key,
                sample_steps=steps,
            )
            acceleration_diagnostics = model.canonical_acceleration_diagnostics()
        else:
            trajectory = model.run_trajectory_at_steps(
                key=key,
                sample_steps=steps,
            )
        steps_tuple = tuple(int(value) for value in steps.tolist())
        times_s = tuple(float(value) for value in trajectory.times.tolist())
        coverages = {
            species: tuple(float(value) for value in trajectory.coverages[:, index].tolist())
            for index, species in enumerate(model.coverage_species)
        }
        notes = [
            f"sampling_mode={sampling_mode}",
            (
                "random_key_source=explicit_override"
                if prepared_run.random_key is not None
                else "random_key_source=runtime_seed"
            ),
        ]
        capability_snapshot: dict[str, object] = {
            "family": prepared_run.metadata.solver_family.value,
            "mode": prepared_run.metadata.mode.value,
            "runtime_contract": "lattice_kmc",
            "sampling_mode": sampling_mode,
        }
        if acceleration_diagnostics is not None:
            strategy = str(acceleration_diagnostics["strategy"])
            notes.append(f"acceleration_strategy={strategy}")
            capability_snapshot["acceleration"] = acceleration_diagnostics
            capability_snapshot["acceleration_contract"] = (
                "exact" if strategy == "none" else "bounded_rate_rescaling"
            )
        diagnostics = Diagnostics(
            final_time_s=times_s[-1],
            sample_count=len(times_s),
            sample_steps=steps_tuple,
            wall_time_s=time.perf_counter() - started,
            notes=tuple(notes),
            capability_snapshot=capability_snapshot,
        )
        observables = LatticeTrajectoryObservables(
            times_s=times_s,
            coverages=coverages,
            sample_steps=steps_tuple,
        )
        return LatticeTrajectoryResult(
            status=ExecutionStatus.SUCCEEDED,
            metadata=prepared_run.metadata,
            diagnostics=diagnostics,
            observables=observables,
        )
    except Exception as exc:  # pragma: no cover - failure path is unit-tested via mocking.
        return LatticeTrajectoryResult(
            status=ExecutionStatus.FAILED,
            metadata=prepared_run.metadata,
            diagnostics=Diagnostics(
                wall_time_s=time.perf_counter() - started,
                capability_snapshot={
                    "family": prepared_run.metadata.solver_family.value,
                    "mode": prepared_run.metadata.mode.value,
                    "runtime_contract": "lattice_kmc",
                },
            ),
            failure=FailureInfo(
                error_type=type(exc).__name__,
                message=str(exc),
                status_code="lattice.execution_failed",
                failure_stage="run",
                remediation_hint=(
                    "Inspect lattice topology, enabled events, and sampling steps; "
                    "then rerun `hetkin validate --run`."
                ),
            ),
        )


def _require_lattice_mode(
    prepared_run: PreparedLatticeRun | PreparedLatticeSteadyStateRun,
    *,
    expected_mode: SolveMode,
) -> None:
    if not isinstance(prepared_run, (PreparedLatticeRun, PreparedLatticeSteadyStateRun)):
        raise FamilyMismatchError("lattice runner requires a prepared lattice run")
    if prepared_run.mode is not expected_mode:
        raise ModeMismatchError(
            f"lattice prepared run mode {prepared_run.mode.value!r} does not match {expected_mode.value!r}"
        )
