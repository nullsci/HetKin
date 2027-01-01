"""Linear Raman and IR observation operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from .base import (
    Array,
    Trajectory,
    apply_calibration_affine,
    interpolate_trajectory,
    parameter_value,
)
from .likelihoods import log_likelihood


def _as_time_matrix(values: Array, n_times: int, name: str) -> Array:
    values = jnp.asarray(values, dtype=float)
    if values.ndim == 1:
        if values.shape[0] != n_times:
            raise ValueError(f"{name} must have {n_times} time samples")
        return values[:, None]
    if values.ndim != 2 or values.shape[0] != n_times:
        raise ValueError(f"{name} must have shape ({n_times}, n_channels)")
    return values


def _interpolate_matrix(trajectory: Trajectory, times: Array, field: str | int) -> Array:
    return _as_time_matrix(
        interpolate_trajectory(trajectory, times, field), times.size, "trajectory field"
    )


@dataclass(frozen=True, slots=True)
class SpectroscopyObservationModel:
    """Raman/IR linear mixture with baseline and configurable peak shifts.

    ``coverage_coefficients`` has shape ``(n_channels, n_species)`` and
    ``phase_coefficients`` has shape ``(n_channels, n_phases)``. Baselines may
    be constant channel values or polynomial coefficients with time in seconds.
    """

    coverage_coefficients: Array
    coverage_field: str | int = "coverages"
    phase_coefficients: Array | None = None
    phase_field: str | int = "phase_fractions"
    baseline: Array | Sequence[float] | float = 0.0
    peak_positions: Array | Sequence[float] | None = None
    potential_shift_coefficients: Array | Sequence[float] | None = None
    coverage_shift_coefficients: Array | None = None
    potential_field: str | int = "potential_v"

    def __post_init__(self) -> None:
        coefficients = jnp.asarray(self.coverage_coefficients, dtype=float)
        if coefficients.ndim != 2:
            raise ValueError("coverage_coefficients must have shape (n_channels, n_species)")
        object.__setattr__(self, "coverage_coefficients", coefficients)
        if self.phase_coefficients is not None:
            phases = jnp.asarray(self.phase_coefficients, dtype=float)
            if phases.ndim != 2 or phases.shape[0] != coefficients.shape[0]:
                raise ValueError("phase_coefficients must have shape (n_channels, n_phases)")
            object.__setattr__(self, "phase_coefficients", phases)
        if self.peak_positions is not None:
            positions = jnp.asarray(self.peak_positions, dtype=float)
            if positions.ndim != 1 or positions.shape[0] != coefficients.shape[0]:
                raise ValueError("peak_positions must have one value per channel")
            object.__setattr__(self, "peak_positions", positions)

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        times = jnp.asarray(measurement_times, dtype=float)
        coverages = _interpolate_matrix(physical_trajectory, times, self.coverage_field)
        if coverages.shape[1] != self.coverage_coefficients.shape[1]:
            raise ValueError("coverage trajectory width does not match coverage_coefficients")
        signal = coverages @ self.coverage_coefficients.T
        if self.phase_coefficients is not None:
            phases = _interpolate_matrix(physical_trajectory, times, self.phase_field)
            if phases.shape[1] != self.phase_coefficients.shape[1]:
                raise ValueError("phase trajectory width does not match phase_coefficients")
            signal = signal + phases @ self.phase_coefficients.T
        baseline = jnp.asarray(parameter_value(parameters, "baseline", self.baseline), dtype=float)
        if baseline.ndim == 0 or baseline.ndim == 1 and baseline.shape[0] == signal.shape[1]:
            signal = signal + baseline
        elif baseline.ndim == 2 and baseline.shape[1] == signal.shape[1]:
            powers = jnp.stack([times**i for i in range(baseline.shape[0])], axis=1)
            signal = signal + powers @ baseline
        else:
            raise ValueError(
                "baseline must be scalar, channel vector, or (polynomial_order, channels)"
            )
        return apply_calibration_affine(signal, parameters)

    def peak_positions_at(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        if self.peak_positions is None:
            raise ValueError("peak_positions were not configured")
        peak_positions = jnp.asarray(self.peak_positions, dtype=float)
        times = jnp.asarray(measurement_times, dtype=float)
        positions = jnp.broadcast_to(peak_positions, (times.size, peak_positions.size))
        if self.potential_shift_coefficients is not None:
            potential = interpolate_trajectory(physical_trajectory, times, self.potential_field)
            shifts = jnp.asarray(self.potential_shift_coefficients, dtype=float)
            if shifts.shape != peak_positions.shape:
                raise ValueError("potential_shift_coefficients must match peak_positions")
            positions = positions + potential[:, None] * shifts[None, :]
        if self.coverage_shift_coefficients is not None:
            coverages = _interpolate_matrix(physical_trajectory, times, self.coverage_field)
            shifts = jnp.asarray(self.coverage_shift_coefficients, dtype=float)
            if shifts.shape != (peak_positions.size, coverages.shape[1]):
                raise ValueError("coverage_shift_coefficients must have shape (channels, species)")
            positions = positions + coverages @ shifts.T
        return positions

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


@dataclass(frozen=True, slots=True)
class RamanObservationModel(SpectroscopyObservationModel):
    """Raman specialization of the shared linear spectroscopy operator."""


@dataclass(frozen=True, slots=True)
class IRObservationModel(SpectroscopyObservationModel):
    """Infrared specialization of the shared linear spectroscopy operator."""


__all__ = ["IRObservationModel", "RamanObservationModel", "SpectroscopyObservationModel"]
