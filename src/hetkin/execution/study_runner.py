"""Physical execution of a compiled study through the coupled runtime graph.

``run_study`` executes the StudyDefinition's physical problem under its
protocols through :func:`run_coupled` (exact segmentation at every protocol
jump), then maps the canonical trajectory through each observation channel's
operator to produce measurement-time predictions. Physics stays the only
source of canonical state; observation operators only read the trajectory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from hetkin.compile import CompiledStudy, compile_study
from hetkin.compile.study_compiler import (
    CompiledMeanfieldProblem,
    resolve_study_time_span,
)
from hetkin.compile.study_inference import enrich_study_trajectory_mapping
from hetkin.core.components import RuntimeControls
from hetkin.schema import StudyDefinition

from .coupled_runner import CoupledSolver, CoupledTrajectory, run_coupled


@dataclass(frozen=True, slots=True)
class StudyRunResult:
    """Executed physical trajectory plus per-channel measurement predictions."""

    trajectory: CoupledTrajectory
    predictions: Mapping[str, jax.Array]
    study_name: str


def _measurement_save_times(
    study: StudyDefinition, end_time: float, *, start_time: float = 0.0
) -> tuple[float, ...] | None:
    """Union of channel measurement times, or None to use uniform sampling."""
    if study.experiment is None:
        return None
    times: set[float] = set()
    for channel in study.experiment.channels:
        times.update(float(value) for value in channel.times_s)
    bounded = sorted(value for value in times if start_time <= value <= end_time)
    return tuple(bounded) or None


def _trajectory_mapping(
    trajectory: CoupledTrajectory,
    *,
    compiled: CompiledStudy | None = None,
    controls: RuntimeControls | None = None,
) -> dict[str, object]:
    if compiled is not None and isinstance(compiled.physical_problem, CompiledMeanfieldProblem):
        network = compiled.physical_problem.network
        return enrich_study_trajectory_mapping(
            trajectory.times_s,
            trajectory.observables,
            compiled.controls if controls is None else controls,
            species_names=network.species_names,
            reaction_labels=network.reaction_labels,
            components=compiled.graph.components,
        )
    return {"times": trajectory.times_s, **dict(trajectory.observables)}


def run_study(
    study_or_compiled: StudyDefinition | CompiledStudy,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    save_times: Sequence[float] | jax.Array | None = None,
    controls: RuntimeControls | None = None,
    solver: CoupledSolver = "explicit",
    num_points: int = 101,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
) -> StudyRunResult:
    """Execute the study physics under its protocols and predict every channel."""

    if isinstance(study_or_compiled, CompiledStudy):
        compiled = study_or_compiled
    else:
        compiled = compile_study(study_or_compiled)
    if not isinstance(compiled.physical_problem, CompiledMeanfieldProblem):
        raise NotImplementedError(
            "study execution currently supports meanfield problems; lattice studies must use "
            "prepare_run()/run() directly"
        )
    resolved_start = 0.0 if start_time is None else float(start_time)
    if end_time is None:
        _, declared_end = resolve_study_time_span(
            compiled.definition, physical_problem=compiled.physical_problem
        )
        resolved_end = declared_end
    else:
        resolved_end = float(end_time)
    if resolved_end <= resolved_start:
        raise ValueError("study execution end_time must exceed start_time")
    resolved_save = save_times
    if resolved_save is None:
        resolved_save = _measurement_save_times(
            compiled.definition, resolved_end, start_time=resolved_start
        )

    trajectory = run_coupled(
        compiled,
        start_time=resolved_start,
        end_time=resolved_end,
        controls=controls,
        save_times=resolved_save,
        num_points=num_points,
        solver=solver,
        rtol=rtol,
        atol=atol,
    )

    mapping = _trajectory_mapping(trajectory, compiled=compiled, controls=controls)
    predictions: dict[str, jax.Array] = {}
    for name, channel in compiled.observation_channels.items():
        predictions[name] = jnp.asarray(
            channel.model.predict(mapping, None, jnp.asarray(channel.measurement_times_s))
        )
    return StudyRunResult(
        trajectory=trajectory,
        predictions=predictions,
        study_name=compiled.definition.name,
    )


__all__ = [
    "StudyRunResult",
    "resolve_study_time_span",
    "run_study",
]
