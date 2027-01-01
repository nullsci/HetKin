"""X-ray absorption and diffraction observation operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from .base import (
    Array,
    Trajectory,
    _eager_bool,
    apply_calibration_affine,
    interpolate_trajectory,
    parameter_value,
)
from .likelihoods import log_likelihood


def _phase_matrix(trajectory: Trajectory, times: Array, field: str | int) -> Array:
    phases = jnp.asarray(interpolate_trajectory(trajectory, times, field), dtype=float)
    if phases.ndim == 1:
        phases = phases[:, None]
    if phases.ndim != 2:
        raise ValueError("phase fractions must have shape (n_times, n_phases)")
    return phases


@dataclass(frozen=True, slots=True)
class XASObservationModel:
    """Convex phase mixture of reference XAS spectra."""

    reference_spectra: Array
    phase_field: str | int = "phase_fractions"
    validate_simplex: bool = True
    tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        references = jnp.asarray(self.reference_spectra, dtype=float)
        if references.ndim != 2:
            raise ValueError("reference_spectra must have shape (n_phases, n_energy_points)")
        object.__setattr__(self, "reference_spectra", references)

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        times = jnp.asarray(measurement_times, dtype=float)
        phases = _phase_matrix(physical_trajectory, times, self.phase_field)
        if phases.shape[1] != self.reference_spectra.shape[0]:
            raise ValueError("phase fraction width does not match reference spectrum count")
        if self.validate_simplex:
            # Both checks test a violation indicator so that skipped tracing
            # (_eager_bool returning False) falls through instead of raising.
            if _eager_bool(jnp.any(phases < -self.tolerance)):
                raise ValueError("XAS phase fractions must be non-negative")
            if _eager_bool(~jnp.allclose(jnp.sum(phases, axis=1), 1.0, atol=self.tolerance)):
                raise ValueError("XAS phase fractions must sum to one")
        return apply_calibration_affine(phases @ self.reference_spectra, parameters)

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


@dataclass(frozen=True, slots=True)
class XRDObservationModel:
    """Map phase fractions to integrated diffraction peak areas."""

    peak_area_coefficients: Array
    phase_field: str | int = "phase_fractions"
    baseline: Array | Sequence[float] | float = 0.0

    def __post_init__(self) -> None:
        coefficients = jnp.asarray(self.peak_area_coefficients, dtype=float)
        if coefficients.ndim != 2:
            raise ValueError("peak_area_coefficients must have shape (n_peaks, n_phases)")
        if bool(jnp.any(coefficients < 0.0)):
            raise ValueError("peak_area_coefficients must be non-negative")
        object.__setattr__(self, "peak_area_coefficients", coefficients)

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        times = jnp.asarray(measurement_times, dtype=float)
        phases = _phase_matrix(physical_trajectory, times, self.phase_field)
        if phases.shape[1] != self.peak_area_coefficients.shape[1]:
            raise ValueError("phase fraction width does not match peak-area coefficients")
        baseline = parameter_value(parameters, "baseline", self.baseline)
        signal = phases @ self.peak_area_coefficients.T + jnp.asarray(baseline, dtype=float)
        return apply_calibration_affine(signal, parameters)

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


__all__ = ["XASObservationModel", "XRDObservationModel"]
