#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Execution preparation and generic dispatch helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import jax

from hetkin.compile import (
    CompiledLatticeProblem,
    CompiledMeanfieldProblem,
    serialize_meanfield_reactor_contract,
)
from hetkin.schema import SchemaValidationError, SolveMode, SolverFamily
from hetkin.schema.reactor import (
    reactor_network_from_dict,
    reactor_network_to_dict,
)
from hetkin.schema.validation import ensure_integer

from .errors import FamilyMismatchError, ModeMismatchError, UnsupportedCompiledProblemError
from .lattice import run_lattice_steady_state, run_trajectory
from .meanfield import (
    _validate_reactor_profile_contract,
    run_polarization_curve,
    run_reactor_network,
    run_reactor_profile,
    run_steady_state,
    run_transient,
)
from .types import (
    CompiledProblem,
    ExecutionResult,
    LatticeTrajectoryModel,
    LatticeTrajectorySampling,
    PreparedLatticeRun,
    PreparedLatticeSteadyStateRun,
    PreparedMeanfieldRun,
    PreparedReactorNetworkRun,
    PreparedRun,
    RuntimeMetadata,
)


def prepare_run(
    compiled_problem: CompiledProblem,
    *,
    mode: SolveMode | None = None,
    run_label: str | None = None,
) -> PreparedRun:
    """Materialize one compile bundle into an explicit execution envelope.

    ``prepare_run()`` only accepts compile-layer outputs. It does not parse
    legacy inputs and it does not perform schema validation.
    """

    resolved_mode = compiled_problem.definition.solver.mode if mode is None else mode

    # Reactor-network request (experimental): the graph rides in
    # ``problem.metadata["reactor_network"]`` and is dispatched here before
    # the single-reactor branches.  Additive: networks opt in via the
    # metadata key, nothing in the existing branches changes.
    network_def = compiled_problem.definition.reactor_network
    network_payload: object = compiled_problem.definition.metadata.get("reactor_network")
    if network_def is None and isinstance(network_payload, Mapping):
        network_def = reactor_network_from_dict(
            {str(key): value for key, value in network_payload.items()}
        )
    if network_def is not None:
        if resolved_mode is not SolveMode.REACTOR_PROFILE:
            raise SchemaValidationError(
                "reactor_network requests require solver mode REACTOR_PROFILE, "
                f"got {resolved_mode.value!r}"
            )
        if not isinstance(compiled_problem, CompiledMeanfieldProblem):
            raise FamilyMismatchError(
                "reactor_network requests require a compiled mean-field problem"
            )
        meanfield_runtime_options = compiled_problem.build_runtime_options()
        if (
            network_def.final_time_s is None
            and meanfield_runtime_options.transient_end_time_s is None
        ):
            raise SchemaValidationError(
                "reactor network requires final_time_s (or meanfield "
                "transient_end_time_s) to be configured"
            )
        return PreparedReactorNetworkRun(
            compiled_problem=compiled_problem,
            mode=resolved_mode,
            model=compiled_problem.build_model(),
            runtime_parameters=compiled_problem.build_runtime_parameters(),
            network_def=network_def,
            runtime_options=meanfield_runtime_options,
            initial_state=compiled_problem.build_initial_state(),
            metadata=RuntimeMetadata(
                problem_name=compiled_problem.definition.name,
                solver_family=SolverFamily.MEANFIELD,
                mode=resolved_mode,
                solver_label=compiled_problem.definition.solver.label,
                uses_electrochem=compiled_problem.uses_electrochem,
                run_label=run_label,
                runtime_options={
                    "reactor_network": reactor_network_to_dict(network_def),
                    "runtime_contract": compiled_problem.build_runtime_contract().to_metadata_dict(),
                },
            ),
        )

    if isinstance(compiled_problem, CompiledMeanfieldProblem):
        if resolved_mode is SolveMode.REACTOR_PROFILE:
            _validate_reactor_profile_contract(compiled_problem.reactor_contract)
        meanfield_runtime_options = compiled_problem.build_runtime_options()
        meanfield_runtime_contract = compiled_problem.build_runtime_contract()
        return PreparedMeanfieldRun(
            compiled_problem=compiled_problem,
            mode=resolved_mode,
            model=compiled_problem.build_model(),
            runtime_parameters=compiled_problem.build_runtime_parameters(),
            runtime_contract=meanfield_runtime_contract,
            initial_state=compiled_problem.build_initial_state(),
            runtime_options=meanfield_runtime_options,
            reactor_contract=compiled_problem.reactor_contract,
            metadata=RuntimeMetadata(
                problem_name=compiled_problem.definition.name,
                solver_family=SolverFamily.MEANFIELD,
                mode=resolved_mode,
                solver_label=compiled_problem.definition.solver.label,
                uses_electrochem=compiled_problem.uses_electrochem,
                run_label=run_label,
                runtime_options={
                    "max_iterations": meanfield_runtime_options.max_iterations,
                    "tolerance": meanfield_runtime_options.tolerance,
                    "transient_end_time_s": meanfield_runtime_options.transient_end_time_s,
                    "transient_time_points": meanfield_runtime_options.transient_time_points,
                    "solver_method": meanfield_runtime_options.solver_method,
                    "runtime_contract": meanfield_runtime_contract.to_metadata_dict(),
                    "reactor_contract": serialize_meanfield_reactor_contract(
                        compiled_problem.reactor_contract
                    ),
                },
            ),
        )

    if isinstance(compiled_problem, CompiledLatticeProblem):
        if resolved_mode not in {SolveMode.TRAJECTORY, SolveMode.KMC_STEADY_STATE}:
            raise ModeMismatchError(
                "lattice execution supports trajectory or kmc_steady_state, "
                f"got {resolved_mode.value!r}"
            )
        lattice_runtime_options = compiled_problem.build_runtime_options()
        lattice_model: LatticeTrajectoryModel = compiled_problem.build_model(
            runtime_options=lattice_runtime_options
        )
        lattice_metadata_options: dict[str, object] = {
            "max_events": lattice_runtime_options.max_events,
            "random_seed": lattice_runtime_options.random_seed,
            "sampling_interval": lattice_runtime_options.sampling_interval,
            "warmup_events": lattice_runtime_options.warmup_events,
        }
        acceleration = compiled_problem.definition.solver.acceleration
        if acceleration is not None:
            lattice_metadata_options["acceleration"] = {
                "strategy": acceleration.strategy,
                "detection_window": acceleration.detection_window,
                "min_events_per_step": acceleration.min_events_per_step,
                "equilibration_threshold": acceleration.equilibration_threshold,
                "max_rescale_factor": acceleration.max_rescale_factor,
                "tau_epsilon": acceleration.tau_epsilon,
                "canonical_contract": (
                    "exact" if acceleration.strategy == "none" else "bounded_rate_rescaling"
                ),
            }
        runtime_metadata = RuntimeMetadata(
            problem_name=compiled_problem.definition.name,
            solver_family=SolverFamily.LATTICE_KMC,
            mode=resolved_mode,
            solver_label=compiled_problem.definition.solver.label,
            random_seed=lattice_runtime_options.random_seed,
            run_label=run_label,
            runtime_options=lattice_metadata_options,
        )
        if (
            resolved_mode is SolveMode.TRAJECTORY
            and compiled_problem.definition.solver.kmc_steady_state is not None
        ):
            raise ModeMismatchError(
                "trajectory execution cannot reuse a kmc_steady_state solver request"
            )
        if resolved_mode is SolveMode.KMC_STEADY_STATE:
            steady_options = compiled_problem.definition.solver.kmc_steady_state
            if steady_options is None:
                raise SchemaValidationError(
                    "kmc_steady_state execution requires typed kmc_steady_state options"
                )
            runtime_metadata.runtime_options["kmc_steady_state"] = {
                "window_events": steady_options.window_events,
                "n_windows": steady_options.n_windows,
                "tolerance": steady_options.tolerance,
                "min_warmup_events": steady_options.min_warmup_events,
                "max_total_events": steady_options.max_total_events,
                "production_events": steady_options.production_events,
                "production_samples": steady_options.production_samples,
            }
            return PreparedLatticeSteadyStateRun(
                compiled_problem=compiled_problem,
                mode=resolved_mode,
                model=lattice_model,
                initial_state=compiled_problem.build_initial_state(),
                runtime_options=lattice_runtime_options,
                steady_state_options=steady_options,
                metadata=runtime_metadata,
            )
        return PreparedLatticeRun(
            compiled_problem=compiled_problem,
            mode=resolved_mode,
            model=lattice_model,
            initial_state=compiled_problem.build_initial_state(),
            runtime_options=lattice_runtime_options,
            sampling=LatticeTrajectorySampling(),
            metadata=runtime_metadata,
        )

    raise UnsupportedCompiledProblemError(
        f"prepare_run() requires a compiled hetkin problem, got {type(compiled_problem).__name__}"
    )


def run(prepared_run: PreparedRun) -> ExecutionResult:
    """Dispatch a prepared run to the correct family-specific executor."""

    if isinstance(prepared_run, PreparedReactorNetworkRun):
        return run_reactor_network(prepared_run)

    if isinstance(prepared_run, PreparedMeanfieldRun):
        if prepared_run.mode is SolveMode.STEADY_STATE:
            return run_steady_state(prepared_run)
        if prepared_run.mode is SolveMode.TRANSIENT:
            return run_transient(prepared_run)
        if prepared_run.mode is SolveMode.REACTOR_PROFILE:
            return run_reactor_profile(prepared_run)
        if prepared_run.mode is SolveMode.POLARIZATION:
            return run_polarization_curve(prepared_run)
        raise ModeMismatchError(
            f"mean-field prepared run mode {prepared_run.mode.value!r} is not executable"
        )

    if isinstance(prepared_run, PreparedLatticeSteadyStateRun):
        if prepared_run.mode is SolveMode.KMC_STEADY_STATE:
            return run_lattice_steady_state(prepared_run)
        raise ModeMismatchError(
            f"lattice prepared run mode {prepared_run.mode.value!r} is not executable"
        )

    if isinstance(prepared_run, PreparedLatticeRun):
        if prepared_run.mode is SolveMode.TRAJECTORY:
            return run_trajectory(prepared_run)
        raise ModeMismatchError(
            f"lattice prepared run mode {prepared_run.mode.value!r} is not executable"
        )

    raise UnsupportedCompiledProblemError(
        f"run() requires a prepared hetkin run, got {type(prepared_run).__name__}"
    )


def with_sample_steps(
    prepared_run: PreparedLatticeRun,
    *,
    sample_steps: Sequence[int] | jax.Array,
) -> PreparedLatticeRun:
    """Return a prepared lattice run with explicit execution-layer sampling.

    This keeps explicit sampling attached to the prepared run instead of passing
    raw ``sample_steps`` arrays through ad hoc call sites.
    """

    if not isinstance(prepared_run, PreparedLatticeRun):
        raise FamilyMismatchError("lattice sampling override requires PreparedLatticeRun")

    raw_steps = jax.device_get(sample_steps)
    if hasattr(raw_steps, "tolist"):
        sample_steps_tuple = tuple(
            ensure_integer(value, field_name="sample_steps") for value in raw_steps.tolist()
        )
    else:
        sample_steps_tuple = tuple(
            ensure_integer(value, field_name="sample_steps") for value in raw_steps
        )
    sampling = LatticeTrajectorySampling(
        mode="explicit_steps",
        sample_steps=sample_steps_tuple,
    )
    metadata = replace(
        prepared_run.metadata,
        runtime_options={
            **prepared_run.metadata.runtime_options,
            "sampling_mode": sampling.mode,
            "sample_steps": sample_steps_tuple,
        },
    )
    return replace(prepared_run, sampling=sampling, metadata=metadata)


def with_random_key(
    prepared_run: PreparedLatticeRun,
    *,
    random_key: jax.Array,
) -> PreparedLatticeRun:
    """Return a prepared lattice run with an explicit execution-time PRNG key.

    This is intentionally an execution-layer override. Compile continues to own
    integer seed configuration, while callers that need a specific PRNGKey
    contract can attach it here without changing solver or schema surfaces.
    """

    if not isinstance(prepared_run, PreparedLatticeRun):
        raise FamilyMismatchError("lattice random-key override requires PreparedLatticeRun")

    key = jax.device_put(random_key)
    if len(key.shape) != 1 or ensure_integer(key.shape[0], field_name="random_key shape") != 2:
        raise ValueError("lattice random_key override must be a PRNGKey array with shape (2,)")

    metadata = replace(
        prepared_run.metadata,
        runtime_options={
            **prepared_run.metadata.runtime_options,
            "random_key_override": True,
        },
    )
    return replace(prepared_run, random_key=key, metadata=metadata)
