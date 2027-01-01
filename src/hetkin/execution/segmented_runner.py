"""Exact protocol-discontinuity segmentation for generic state integrators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

import jax
import jax.numpy as jnp

from hetkin.core.components import RuntimeControls


@dataclass(frozen=True, slots=True)
class SegmentIntegrationResult:
    """One integrator callback result over a closed segment interval."""

    times_s: jax.Array
    states: jax.Array
    observables: Mapping[str, jax.Array] = field(default_factory=dict)
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        times = jnp.asarray(self.times_s)
        states = jnp.asarray(self.states)
        if times.ndim != 1 or times.size == 0:
            raise ValueError("segment times must be a non-empty one-dimensional array")
        if states.ndim < 2 or states.shape[0] != times.shape[0]:
            raise ValueError("segment states must have one leading row per time")
        observables = {name: jnp.asarray(value) for name, value in self.observables.items()}
        for name, value in observables.items():
            if value.ndim == 0 or value.shape[0] != times.shape[0]:
                raise ValueError(f"segment observable {name!r} must have one leading row per time")
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "observables", MappingProxyType(observables))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


class SegmentIntegrator(Protocol):
    def __call__(
        self,
        *,
        start_time: float,
        end_time: float,
        initial_state: jax.Array,
        save_times: jax.Array,
        controls: RuntimeControls,
    ) -> SegmentIntegrationResult: ...


@dataclass(frozen=True, slots=True)
class SegmentRecord:
    index: int
    start_time: float
    end_time: float
    sample_start: int
    sample_stop: int
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


@dataclass(frozen=True, slots=True)
class EventBoundaryRecord:
    """A retained sample marking an exact right-continuous control jump."""

    time_s: float
    sample_index: int
    controls_before: Mapping[str, object]
    controls_after: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "controls_before", MappingProxyType(dict(self.controls_before)))
        object.__setattr__(self, "controls_after", MappingProxyType(dict(self.controls_after)))


@dataclass(frozen=True, slots=True)
class SegmentedTrajectory:
    """Concatenated history with duplicate boundary samples removed."""

    times_s: jax.Array
    states: jax.Array
    observables: Mapping[str, jax.Array]
    segments: tuple[SegmentRecord, ...]
    event_boundaries: tuple[EventBoundaryRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "times_s", jnp.asarray(self.times_s))
        object.__setattr__(self, "states", jnp.asarray(self.states))
        object.__setattr__(self, "observables", MappingProxyType(dict(self.observables)))


def _normalize_save_times(
    start_time: float,
    end_time: float,
    boundaries: tuple[float, ...],
    save_times: Sequence[float] | jax.Array | None,
) -> tuple[float, ...]:
    requested = () if save_times is None else tuple(float(value) for value in save_times)
    if any(value < start_time or value > end_time for value in requested):
        raise ValueError("save times must lie inside the requested interval")
    if any(right <= left for left, right in zip(requested, requested[1:], strict=False)):
        raise ValueError("save times must be strictly increasing")
    return tuple(sorted({start_time, end_time, *boundaries, *requested}))


def _validate_segment_result(
    result: SegmentIntegrationResult,
    *,
    start_time: float,
    end_time: float,
    initial_state: jax.Array,
) -> None:
    times = result.times_s
    if float(times[0]) != start_time or float(times[-1]) != end_time:
        raise ValueError("segment integrator must return the exact requested start and end times")
    if bool(jnp.any(jnp.diff(times) <= 0.0)):
        raise ValueError("segment integrator times must be strictly increasing")
    if result.states.shape[1:] != initial_state.shape:
        raise ValueError(
            f"segment state shape {result.states.shape[1:]} drifted from {initial_state.shape}"
        )
    if not bool(jnp.allclose(result.states[0], initial_state, rtol=0.0, atol=1.0e-12)):
        raise ValueError("segment integrator did not preserve the supplied initial state")


def integrate_segmented(
    *,
    start_time: float,
    end_time: float,
    initial_state: jax.Array,
    controls: RuntimeControls,
    integrator: SegmentIntegrator,
    save_times: Sequence[float] | jax.Array | None = None,
) -> SegmentedTrajectory:
    """Split at every jump, carry state, and concatenate without duplicate samples."""

    start = float(start_time)
    end = float(end_time)
    if end < start:
        raise ValueError("integration end must not precede its start")
    state = jnp.asarray(initial_state)
    if state.ndim != 1:
        raise ValueError("segmented integration requires a one-dimensional state vector")
    boundaries = controls.discontinuities(start, end)
    requested = _normalize_save_times(start, end, boundaries, save_times)
    if start == end:
        return SegmentedTrajectory(
            times_s=jnp.asarray([start]),
            states=state[jnp.newaxis, :],
            observables={},
            segments=(),
            event_boundaries=(),
        )

    split_points = (start, *boundaries, end)
    all_times: list[jax.Array] = []
    all_states: list[jax.Array] = []
    observable_parts: dict[str, list[jax.Array]] = {}
    observable_names: tuple[str, ...] | None = None
    segment_records: list[SegmentRecord] = []
    event_records: list[EventBoundaryRecord] = []
    sample_count = 0

    for index, (segment_start, segment_end) in enumerate(
        zip(split_points, split_points[1:], strict=False)
    ):
        segment_save_times = jnp.asarray(
            [value for value in requested if segment_start <= value <= segment_end]
        )
        result = integrator(
            start_time=segment_start,
            end_time=segment_end,
            initial_state=state,
            save_times=segment_save_times,
            controls=controls,
        )
        _validate_segment_result(
            result,
            start_time=segment_start,
            end_time=segment_end,
            initial_state=state,
        )
        current_names = tuple(result.observables)
        if observable_names is None:
            observable_names = current_names
            observable_parts = {name: [] for name in current_names}
        elif current_names != observable_names:
            raise ValueError("segment observable names or ordering changed between segments")

        drop = 1 if index > 0 else 0
        kept_times = result.times_s[drop:]
        kept_states = result.states[drop:]
        all_times.append(kept_times)
        all_states.append(kept_states)
        for name in observable_parts:
            observable_parts[name].append(result.observables[name][drop:])

        kept_count = int(kept_times.shape[0])
        segment_records.append(
            SegmentRecord(
                index=index,
                start_time=segment_start,
                end_time=segment_end,
                sample_start=max(0, sample_count - (1 if index > 0 else 0)),
                sample_stop=sample_count + kept_count,
                diagnostics=result.diagnostics,
            )
        )
        sample_count += kept_count
        state = result.states[-1]

        if segment_end in boundaries:
            epsilon_left = jnp.nextafter(jnp.asarray(segment_end), jnp.asarray(float("-inf")))
            event_records.append(
                EventBoundaryRecord(
                    time_s=segment_end,
                    sample_index=sample_count - 1,
                    controls_before=controls.evaluate(epsilon_left),
                    controls_after=controls.evaluate(segment_end),
                )
            )

    return SegmentedTrajectory(
        times_s=jnp.concatenate(all_times),
        states=jnp.concatenate(all_states, axis=0),
        observables={
            name: jnp.concatenate(parts, axis=0) for name, parts in observable_parts.items()
        },
        segments=tuple(segment_records),
        event_boundaries=tuple(event_records),
    )


run_segmented = integrate_segmented

__all__ = [
    "EventBoundaryRecord",
    "SegmentIntegrationResult",
    "SegmentIntegrator",
    "SegmentRecord",
    "SegmentedTrajectory",
    "integrate_segmented",
    "run_segmented",
]
