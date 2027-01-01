"""Sampling-window observation models for GC and NMR measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from .base import Array, Trajectory, trajectory_times, trajectory_values
from .likelihoods import log_likelihood


def _linear_antiderivative(times: Array, values: Array, query: Array) -> Array:
    flat = values.reshape((values.shape[0], -1))
    widths = jnp.diff(times)
    increments = 0.5 * (flat[:-1] + flat[1:]) * widths[:, None]
    cumulative = jnp.concatenate(
        (jnp.zeros((1, flat.shape[1])), jnp.cumsum(increments, axis=0)), axis=0
    )
    indices = jnp.clip(jnp.searchsorted(times, query, side="right") - 1, 0, times.size - 2)
    dx = jnp.clip(query, times[0], times[-1]) - times[indices]
    slopes = (flat[indices + 1] - flat[indices]) / widths[indices, None]
    result = cumulative[indices] + flat[indices] * dx[:, None] + 0.5 * slopes * dx[:, None] ** 2
    before = query <= times[0]
    after = query >= times[-1]
    result = jnp.where(before[:, None], 0.0, result)
    result = jnp.where(after[:, None], cumulative[-1], result)
    return result.reshape((query.size,) + values.shape[1:])


def sampling_window_average(
    times_s: Any,
    values: Any,
    measurement_times_s: Any,
    window_s: float | Sequence[float] | Array,
) -> Array:
    """Return exact averages of a piecewise-linear signal over sampling windows."""
    times = jnp.asarray(times_s, dtype=float)
    signal = jnp.asarray(values, dtype=float)
    centers = jnp.asarray(measurement_times_s, dtype=float)
    windows = jnp.asarray(window_s, dtype=float)
    if times.ndim != 1 or signal.shape[0] != times.size or times.size < 2:
        raise ValueError("values must share a time axis of length at least two")
    if centers.ndim != 1:
        raise ValueError("measurement_times_s must be one-dimensional")
    if windows.ndim == 0:
        windows = jnp.full(centers.shape, windows)
    if windows.shape != centers.shape:
        raise ValueError("window_s must be scalar or have one value per measurement time")
    if not isinstance(windows, jax.core.Tracer) and bool(jnp.any(windows <= 0.0)):
        raise ValueError("sampling windows must be positive")
    starts = centers - windows / 2.0
    ends = centers + windows / 2.0
    if not isinstance(starts, jax.core.Tracer) and (
        bool(jnp.any(starts < times[0])) or bool(jnp.any(ends > times[-1]))
    ):
        raise ValueError("sampling windows must lie within the physical trajectory time range")
    integral = _linear_antiderivative(times, signal, ends) - _linear_antiderivative(
        times, signal, starts
    )
    denominator = windows.reshape((windows.size,) + (1,) * (signal.ndim - 1))
    return integral / denominator


@dataclass(frozen=True, slots=True)
class SamplingWindowObservationModel:
    """GC/NMR detector model using window integration, not point sampling."""

    signal_field: str | int
    window_s: float | Sequence[float] | Array
    sensitivity: float = 1.0
    baseline: float = 0.0

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        values = trajectory_values(physical_trajectory, self.signal_field)
        averaged = sampling_window_average(
            trajectory_times(physical_trajectory), values, measurement_times, self.window_s
        )
        return self.sensitivity * averaged + self.baseline

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


@dataclass(frozen=True, slots=True)
class GCObservationModel(SamplingWindowObservationModel):
    """Gas-chromatography sampling-window integration."""


@dataclass(frozen=True, slots=True)
class NMRObservationModel(SamplingWindowObservationModel):
    """NMR sampling-window integration."""


__all__ = [
    "GCObservationModel",
    "NMRObservationModel",
    "SamplingWindowObservationModel",
    "sampling_window_average",
]
