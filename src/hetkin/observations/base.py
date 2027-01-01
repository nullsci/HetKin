"""Shared contracts and trajectory utilities for observation operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

Array = jax.Array
Trajectory = Mapping[str, Any] | Array


@runtime_checkable
class ObservationOperator(Protocol):
    """Runtime-checkable contract for mapping physical trajectories to measurements."""

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array: ...

    def log_likelihood(
        self,
        observed: Array | Sequence[float],
        predicted: Array | Sequence[float],
        noise: Any,
    ) -> Array: ...


ObservationModel = ObservationOperator


def _eager_bool(value: Any) -> bool:
    """Convert a JAX value to a Python bool, returning False under tracing.

    Under ``jax.jit`` / ``jax.grad`` the value is a tracer and ``bool()`` raises
    ``TracerBoolConversionError`` (a ``TypeError``); in that case the eager
    validation is skipped so observation predict paths stay JAX-transformable.
    """
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def trajectory_times(trajectory: Trajectory) -> Array:
    """Return strictly increasing trajectory times from a mapping or array."""
    if isinstance(trajectory, Mapping):
        for key in ("times", "time_s", "times_s", "time"):
            if key in trajectory:
                times = jnp.asarray(trajectory[key], dtype=float)
                break
        else:
            raise KeyError("trajectory mapping must contain times, time_s, times_s, or time")
    else:
        values = jnp.asarray(trajectory, dtype=float)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError("array trajectories must have shape (n_times, 1 + n_values)")
        times = values[:, 0]
    if times.ndim != 1 or times.size < 1:
        raise ValueError("trajectory times must be a non-empty one-dimensional array")
    if _eager_bool(jnp.any(jnp.diff(times) <= 0)):
        raise ValueError("trajectory times must be strictly increasing")
    return times


def trajectory_values(trajectory: Trajectory, field: str | int) -> Array:
    """Extract a signal from a mapping trajectory or an array trajectory.

    Array trajectories reserve column zero for time; ``field`` is then a zero-based
    data-column index (1 means the first signal column).
    """
    if isinstance(trajectory, Mapping):
        if not isinstance(field, str):
            raise TypeError("mapping trajectories require a string field name")
        if field not in trajectory:
            raise KeyError(f"trajectory does not contain field {field!r}")
        values = jnp.asarray(trajectory[field], dtype=float)
    else:
        values = jnp.asarray(trajectory, dtype=float)
        if values.ndim != 2:
            raise ValueError("array trajectories must be two-dimensional")
        if not isinstance(field, int) or field < 1 or field >= values.shape[1]:
            raise ValueError("array trajectory field must be a valid data-column index >= 1")
        values = values[:, field]
    if values.shape[0] != trajectory_times(trajectory).shape[0]:
        raise ValueError(f"trajectory field {field!r} has a time-axis length mismatch")
    return values


def interpolate_trajectory(
    trajectory: Trajectory,
    measurement_times: Array | Sequence[float],
    field: str | int,
) -> Array:
    """Linearly interpolate a scalar or trailing-vector trajectory field."""
    times = trajectory_times(trajectory)
    values = trajectory_values(trajectory, field)
    query = jnp.asarray(measurement_times, dtype=float)
    if query.ndim != 1:
        raise ValueError("measurement_times must be one-dimensional")
    if values.ndim == 1:
        return jnp.interp(query, times, values)
    flat = values.reshape((values.shape[0], -1))
    result = jnp.stack(
        [jnp.interp(query, times, flat[:, i]) for i in range(flat.shape[1])], axis=-1
    )
    return result.reshape((query.shape[0],) + values.shape[1:])


def parameter_value(parameters: Mapping[str, Any] | None, key: str, default: Any) -> Any:
    if parameters is None or key not in parameters:
        return default
    return parameters[key]


def apply_calibration_affine(
    values: Array,
    parameters: Mapping[str, Any] | None,
    *,
    scale_key: str = "scale",
    default_scale: Any = None,
    fallback_scale_key: str | None = None,
    offset_key: str = "offset",
) -> Array:
    """Apply optional multiplicative scale and additive offset calibration parameters."""
    scale = parameter_value(parameters, scale_key, None)
    if scale is None and fallback_scale_key is not None:
        scale = parameter_value(parameters, fallback_scale_key, None)
    if scale is None:
        scale = default_scale
    result = values
    if scale is not None:
        result = result * scale
    offset = parameter_value(parameters, offset_key, None)
    if offset is not None:
        result = result + jnp.asarray(offset, dtype=float)
    return result


@dataclass(frozen=True, slots=True)
class IdentityObservationModel:
    """Interpolate one canonical physical field without modifying physical state."""

    field: str | int = "value"

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        return apply_calibration_affine(
            interpolate_trajectory(physical_trajectory, measurement_times, self.field),
            parameters,
        )

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        from .likelihoods import log_likelihood

        return log_likelihood(observed, predicted, noise)


__all__ = [
    "Array",
    "IdentityObservationModel",
    "ObservationModel",
    "ObservationOperator",
    "Trajectory",
    "apply_calibration_affine",
    "interpolate_trajectory",
    "parameter_value",
    "trajectory_times",
    "trajectory_values",
]
