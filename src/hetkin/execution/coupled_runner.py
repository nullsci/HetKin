"""Diffrax runner for CompiledRuntimeGraph with exact protocol segmentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, cast

import diffrax
import jax
import jax.numpy as jnp

from hetkin.compile.runtime_graph import CompiledRuntimeGraph, RuntimeGraphDiagnostics
from hetkin.compile.study_compiler import CompiledStudy
from hetkin.compile.study_inference import register_coupled_runner
from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.components import RuntimeContext, RuntimeControls, RuntimeParameters

from .segmented_runner import (
    EventBoundaryRecord,
    SegmentIntegrationResult,
    SegmentRecord,
    integrate_segmented,
)

CoupledSolver = Literal["explicit", "implicit", "tsit5", "kvaerno5"]


@dataclass(frozen=True, slots=True)
class CoupledSegmentDiagnostics:
    """Terminal invariant and constraint diagnostics for one solved segment."""

    index: int
    start_time: float
    end_time: float
    invariants: Mapping[str, float | jax.Array] = field(default_factory=dict)
    constraint_violations: Mapping[str, jax.Array] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "invariants", MappingProxyType(dict(self.invariants)))
        object.__setattr__(
            self,
            "constraint_violations",
            MappingProxyType(dict(self.constraint_violations)),
        )


@dataclass(frozen=True, slots=True)
class CoupledTrajectory:
    """Canonical graph trajectory with namespaced observables and segment evidence."""

    times_s: jax.Array
    states: jax.Array
    observables: Mapping[str, jax.Array]
    state_names: tuple[str, ...]
    segments: tuple[SegmentRecord, ...]
    event_boundaries: tuple[EventBoundaryRecord, ...]
    invariant_diagnostics: tuple[CoupledSegmentDiagnostics, ...]
    solver: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "times_s", jnp.asarray(self.times_s))
        object.__setattr__(self, "states", jnp.asarray(self.states))
        object.__setattr__(self, "observables", MappingProxyType(dict(self.observables)))

    @property
    def final_state(self) -> jax.Array:
        return self.states[-1]


_EXPLICIT_SOLVER = diffrax.Tsit5()
_IMPLICIT_SOLVER = diffrax.Kvaerno5()
_PID_CONTROLLER_CACHE: dict[tuple[float, float], diffrax.PIDController] = {}
_MAX_RUNNER_CACHE_ENTRIES = 64
_COUPLED_TERM_CACHE: BoundedIdentityCache[diffrax.ODETerm] = BoundedIdentityCache(
    maxsize=_MAX_RUNNER_CACHE_ENTRIES
)
_COUPLED_SOLVE_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(
    maxsize=_MAX_RUNNER_CACHE_ENTRIES
)
_OBSERVABLE_VMAP_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(
    maxsize=_MAX_RUNNER_CACHE_ENTRIES
)


def _cached_observable_evaluator(
    graph: CompiledRuntimeGraph,
    parameters: RuntimeParameters,
    controls: RuntimeControls | None,
) -> Any:
    key = (identity_token(graph), identity_token(parameters), identity_token(controls))
    cached = _OBSERVABLE_VMAP_CACHE.get(key)
    if cached is not None:
        return cached
    get_graph = weak_object_accessor(graph)
    get_params = weak_object_accessor(parameters)
    get_controls = weak_object_accessor(controls) if controls is not None else (lambda: None)

    def _eval_trajectory(
        times: jax.Array,
        states: jax.Array,
    ) -> dict[str, jax.Array]:
        return cast(
            dict[str, jax.Array],
            jax.vmap(
                lambda t, y: get_graph().observables(t, y, get_params(), get_controls()),
                in_axes=(0, 0),
            )(times, states),
        )

    jitted = jax.jit(_eval_trajectory)
    _OBSERVABLE_VMAP_CACHE.set(key, jitted, tracked_objects=(graph, parameters, controls))
    return jitted


def _cached_segment_term(
    graph: CompiledRuntimeGraph,
    parameters: RuntimeParameters,
    controls: RuntimeControls,
) -> diffrax.ODETerm:
    key = (identity_token(graph), identity_token(parameters), identity_token(controls))
    cached = _COUPLED_TERM_CACHE.get(key)
    if cached is not None:
        return cached
    get_graph = weak_object_accessor(graph)
    get_params = weak_object_accessor(parameters)
    get_controls = weak_object_accessor(controls)

    def _segment_rhs(
        time: Any,
        vector: Any,
        _args: Any,
    ) -> jax.Array:
        return cast(
            jax.Array,
            get_graph().rhs(
                jnp.asarray(time),
                jnp.asarray(vector),
                get_params(),
                get_controls(),
            ),
        )

    built = diffrax.ODETerm(_segment_rhs)
    _COUPLED_TERM_CACHE.set(key, built, tracked_objects=(graph, parameters, controls))
    return built


def _solver(name: CoupledSolver) -> tuple[str, diffrax.AbstractSolver]:
    normalized = str(name).strip().lower()
    if normalized in {"explicit", "tsit5"}:
        return "tsit5", _EXPLICIT_SOLVER
    if normalized in {"implicit", "kvaerno5"}:
        return "kvaerno5", _IMPLICIT_SOLVER
    raise ValueError("coupled solver must be explicit/tsit5 or implicit/kvaerno5")


def _stepsize_controller(rtol: float, atol: float) -> diffrax.PIDController:
    key = (float(rtol), float(atol))
    controller = _PID_CONTROLLER_CACHE.get(key)
    if controller is None:
        controller = diffrax.PIDController(rtol=key[0], atol=key[1])
        _PID_CONTROLLER_CACHE[key] = controller
    return controller


def _stack_observables(
    graph: CompiledRuntimeGraph,
    times: jax.Array,
    states: jax.Array,
    parameters: RuntimeParameters,
    controls: RuntimeControls | None = None,
) -> dict[str, jax.Array]:
    if int(times.shape[0]) == 0:
        return {}
    try:
        evaluator = _cached_observable_evaluator(graph, parameters, controls)
        stacked = evaluator(times, states)
        return {str(name): jnp.asarray(value) for name, value in stacked.items()}
    except (ValueError, RuntimeError, TypeError, ArithmeticError) as exc:
        samples = [
            graph.observables(time, state, parameters, controls)
            for time, state in zip(times, states, strict=True)
        ]
        if not samples:
            return {}
        names = tuple(samples[0])
        if any(tuple(sample) != names for sample in samples[1:]):
            raise ValueError("component observable names changed over the trajectory") from exc
        return {name: jnp.stack([sample[name] for sample in samples]) for name in names}


def _diagnostics_mapping(diagnostics: RuntimeGraphDiagnostics) -> dict[str, object]:
    return {
        "invariants": dict(diagnostics.invariants),
        "constraint_violations": dict(diagnostics.constraint_violations),
    }


def run_coupled(
    graph_or_study: CompiledRuntimeGraph | CompiledStudy,
    *,
    start_time: float,
    end_time: float,
    initial_state: jax.Array | None = None,
    parameters: RuntimeParameters | None = None,
    controls: RuntimeControls | None = None,
    context: RuntimeContext | None = None,
    save_times: Sequence[float] | jax.Array | None = None,
    num_points: int = 101,
    solver: CoupledSolver = "explicit",
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    max_steps: int = 262_144,
    term: diffrax.ODETerm | None = None,
    solver_args: tuple[object, ...] | None = None,
) -> CoupledTrajectory:
    """Solve a coupled graph and segment exactly at every protocol jump.

    ``term`` lets a caller supply a *stable* ``diffrax.ODETerm`` (one function
    object reused across calls) with per-call values flowing through
    ``solver_args``; repeated solves then reuse the compiled solver instead of
    recompiling for every evaluation, which matters for likelihood loops and
    keeps XLA's dynamic-library loader under its comfort zone on some
    platforms. Without ``term`` the closure-based default term is built as
    before.
    """

    if isinstance(graph_or_study, CompiledStudy):
        graph = graph_or_study.graph
        resolved_parameters = graph_or_study.parameters if parameters is None else parameters
        resolved_controls = graph_or_study.controls if controls is None else controls
        resolved_context = graph_or_study.context if context is None else context
    else:
        graph = graph_or_study
        resolved_parameters = RuntimeParameters() if parameters is None else parameters
        resolved_controls = RuntimeControls() if controls is None else controls
        resolved_context = RuntimeContext() if context is None else context

    state = (
        graph.initialize(resolved_context) if initial_state is None else jnp.asarray(initial_state)
    )
    graph.state_layout.validate_vector(state)
    if save_times is None:
        if num_points < 2:
            raise ValueError("coupled execution num_points must be at least 2")
        requested_save_times: Sequence[float] | jax.Array = jnp.linspace(
            start_time, end_time, num_points
        )
    else:
        requested_save_times = save_times
    solver_name, diffrax_solver = _solver(solver)
    stepsize_controller = _stepsize_controller(rtol, atol)

    def integrate_one_segment(
        *,
        start_time: float,
        end_time: float,
        initial_state: jax.Array,
        save_times: jax.Array,
        controls: RuntimeControls,
    ) -> SegmentIntegrationResult:
        # Cached ODETerm reuse avoids per-call XLA recompilation across calls with
        # the same graph/parameters/controls, while callers supplying explicit
        # ``term`` + ``solver_args`` route dynamic parameters through args.
        resolved_term = (
            _cached_segment_term(graph, resolved_parameters, controls) if term is None else term
        )
        raw_args = () if solver_args is None else solver_args
        args_leaves, args_treedef = jax.tree_util.tree_flatten(raw_args)
        ts_arr = jnp.asarray(save_times, dtype=float)
        solve_key = (
            identity_token(resolved_term),
            solver_name,
            float(rtol),
            float(atol),
            int(max_steps),
            int(ts_arr.shape[0]),
            args_treedef,
        )
        jitted_diffeq = _COUPLED_SOLVE_CACHE.get(solve_key)
        if jitted_diffeq is None:

            @jax.jit
            def _jitted_diffeq(
                t0_in: jax.Array,
                t1_in: jax.Array,
                dt0_in: jax.Array,
                y0_in: jax.Array,
                save_ts_in: jax.Array,
                flat_args: tuple[Any, ...],
            ) -> jax.Array:
                args_unflat = jax.tree_util.tree_unflatten(args_treedef, flat_args)
                sol = diffrax.diffeqsolve(
                    resolved_term,
                    solver=diffrax_solver,
                    t0=t0_in,
                    t1=t1_in,
                    dt0=dt0_in,
                    y0=y0_in,
                    args=args_unflat,
                    saveat=diffrax.SaveAt(ts=save_ts_in),
                    stepsize_controller=stepsize_controller,
                    max_steps=max_steps,
                    throw=True,
                )
                return cast(jax.Array, jnp.asarray(sol.ys))

            jitted_diffeq = _jitted_diffeq
            _COUPLED_SOLVE_CACHE.set(solve_key, jitted_diffeq, tracked_objects=(resolved_term,))

        states = jitted_diffeq(
            jnp.asarray(start_time, dtype=float),
            jnp.asarray(end_time, dtype=float),
            jnp.asarray(max((end_time - start_time) / 100.0, 1.0e-10), dtype=float),
            jnp.asarray(initial_state, dtype=float),
            ts_arr,
            tuple(args_leaves),
        )
        observables = _stack_observables(
            graph,
            jnp.asarray(save_times),
            states,
            resolved_parameters,
            controls,
        )
        diagnostics = graph.diagnostics(states[-1])
        return SegmentIntegrationResult(
            times_s=save_times,
            states=states,
            observables=observables,
            diagnostics=_diagnostics_mapping(diagnostics),
        )

    segmented = integrate_segmented(
        start_time=start_time,
        end_time=end_time,
        initial_state=state,
        controls=resolved_controls,
        integrator=integrate_one_segment,
        save_times=requested_save_times,
    )
    invariant_diagnostics: list[CoupledSegmentDiagnostics] = []
    for record in segmented.segments:
        invariants = record.diagnostics.get("invariants", {})
        violations = record.diagnostics.get("constraint_violations", {})
        if not isinstance(invariants, Mapping) or not isinstance(violations, Mapping):
            raise TypeError("coupled segment diagnostics have an invalid mapping shape")
        invariant_diagnostics.append(
            CoupledSegmentDiagnostics(
                index=record.index,
                start_time=record.start_time,
                end_time=record.end_time,
                invariants=dict(invariants),
                constraint_violations=dict(violations),
            )
        )
    return CoupledTrajectory(
        times_s=segmented.times_s,
        states=segmented.states,
        observables=segmented.observables,
        state_names=graph.state_layout.names,
        segments=segmented.segments,
        event_boundaries=segmented.event_boundaries,
        invariant_diagnostics=tuple(invariant_diagnostics),
        solver=solver_name,
    )


__all__ = [
    "CoupledSegmentDiagnostics",
    "CoupledSolver",
    "CoupledTrajectory",
    "run_coupled",
]

# Declare this module as the default coupled runner for compiled study
# likelihoods. The compile layer owns the interface; binding it here keeps the
# dependency one-directional (execution -> compile) instead of an import cycle.
register_coupled_runner(run_coupled)
