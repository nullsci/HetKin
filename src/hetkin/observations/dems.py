"""Differential electrochemical mass-spectrometry (DEMS) response models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax.numpy as jnp
from jax.scipy.special import gammaln

from .base import (
    Array,
    Trajectory,
    _eager_bool,
    apply_calibration_affine,
    trajectory_times,
    trajectory_values,
)
from .likelihoods import log_likelihood


def exponential_kernel(lags_s: Any, time_constant_s: float) -> Array:
    """Unit-area causal exponential residence-time kernel."""
    if time_constant_s <= 0.0:
        raise ValueError("time_constant_s must be positive")
    lags = jnp.asarray(lags_s, dtype=float)
    return jnp.where(lags >= 0.0, jnp.exp(-lags / time_constant_s) / time_constant_s, 0.0)


def gamma_kernel(lags_s: Any, shape: float, scale_s: float) -> Array:
    """Unit-area causal gamma residence-time kernel."""
    if shape <= 0.0 or scale_s <= 0.0:
        raise ValueError("gamma shape and scale_s must be positive")
    lags = jnp.asarray(lags_s, dtype=float)
    if shape == 1.0:
        safe_lags = jnp.maximum(lags, 0.0)
        return jnp.where(lags >= 0.0, jnp.exp(-safe_lags / scale_s) / scale_s, 0.0)
    safe = jnp.maximum(lags, jnp.finfo(lags.dtype).tiny)
    log_density = (
        (shape - 1.0) * jnp.log(safe) - safe / scale_s - gammaln(shape) - shape * math.log(scale_s)
    )
    return jnp.where(lags >= 0.0, jnp.exp(log_density), 0.0)


def calibrated_kernel(lags_s: Any, kernel_times_s: Any, kernel_values: Any) -> Array:
    """Interpolate and normalize a sampled causal instrument kernel."""
    lags = jnp.asarray(lags_s, dtype=float)
    times = jnp.asarray(kernel_times_s, dtype=float)
    values = jnp.asarray(kernel_values, dtype=float)
    if times.ndim != 1 or values.shape != times.shape or times.size < 2:
        raise ValueError("calibrated kernel times and values must be equal one-dimensional arrays")
    if bool(jnp.any(jnp.diff(times) <= 0.0)) or float(times[0]) < 0.0:
        raise ValueError("calibrated kernel times must be strictly increasing and non-negative")
    if bool(jnp.any(values < 0.0)):
        raise ValueError("calibrated kernel values must be non-negative")
    area = jnp.trapezoid(values, times)
    if float(area) <= 0.0:
        raise ValueError("calibrated kernel must have positive area")
    interpolated = jnp.interp(lags, times, values / area, left=0.0, right=0.0)
    return jnp.where(lags >= 0.0, interpolated, 0.0)


def causal_convolution(times_s: Any, signal: Any, kernel_values: Any) -> Array:
    """Causally convolve sampled signals using trapezoidal quadrature.

    The returned array uses the same time grid. Kernel truncation loses at most
    its omitted tail mass; callers should choose a grid spanning the desired
    tolerance (for an exponential, eight time constants leaves <3.4e-4 mass).
    """
    times = jnp.asarray(times_s, dtype=float)
    values = jnp.asarray(signal, dtype=float)
    kernel = jnp.asarray(kernel_values, dtype=float)
    if times.ndim != 1 or values.shape[0] != times.size:
        raise ValueError("signal time axis must match one-dimensional times_s")
    if kernel.shape != (times.size, times.size):
        raise ValueError("kernel_values must have shape (n_times, n_times)")
    if _eager_bool(jnp.any(jnp.diff(times) <= 0.0)):
        raise ValueError("times_s must be strictly increasing")
    widths = jnp.diff(times)
    # Full trapezoidal point weights (used for interior points j < i).
    point_weights = jnp.concatenate(
        (widths[:1] / 2.0, (widths[:-1] + widths[1:]) / 2.0, widths[-1:] / 2.0)
    )
    # Per-row causal endpoint weight: row i integrates over [times[0], times[i]],
    # so the endpoint j == i receives half the last interval, widths[i-1] / 2
    # (zero for i == 0, where the integration interval has zero width).
    endpoint_weights = jnp.concatenate((jnp.zeros(1), widths / 2.0))
    idx = jnp.arange(times.size)
    # W[i, j] = point_weights[j] for j < i, endpoint_weights[i] for j == i,
    # and 0 for j > i (the kernel is causal, so j > i contributes nothing).
    W = jnp.where(
        idx[None, :] <= idx[:, None],
        jnp.where(idx[None, :] == idx[:, None], endpoint_weights[:, None], point_weights[None, :]),
        0.0,
    )
    flat = values.reshape((times.size, -1))
    convolved = (kernel * W) @ flat
    return convolved.reshape(values.shape)


@dataclass(frozen=True, slots=True)
class DEMSObservationModel:
    """Causal instrument convolution of a product-rate trajectory."""

    rate_field: str | int = "product_rate"
    kernel: str = "exponential"
    time_constant_s: float = 1.0
    gamma_shape: float = 2.0
    gamma_scale_s: float = 1.0
    calibrated_times_s: Array | Sequence[float] | None = None
    calibrated_values: Array | Sequence[float] | None = None
    sensitivity: float = 1.0

    def _kernel_matrix(self, times: Array) -> Array:
        lags = times[:, None] - times[None, :]
        if self.kernel == "exponential":
            return exponential_kernel(lags, self.time_constant_s)
        if self.kernel == "gamma":
            return gamma_kernel(lags, self.gamma_shape, self.gamma_scale_s)
        if self.kernel == "calibrated":
            if self.calibrated_times_s is None or self.calibrated_values is None:
                raise ValueError("calibrated DEMS kernel requires sampled times and values")
            return calibrated_kernel(lags, self.calibrated_times_s, self.calibrated_values)
        raise ValueError(f"unsupported DEMS kernel {self.kernel!r}")

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        source_times = trajectory_times(physical_trajectory)
        rates = trajectory_values(physical_trajectory, self.rate_field)
        response = causal_convolution(source_times, rates, self._kernel_matrix(source_times))
        query = jnp.asarray(measurement_times, dtype=float)
        if response.ndim == 1:
            interpolated = jnp.interp(query, source_times, response)
        else:
            columns = [
                jnp.interp(query, source_times, response[:, i]) for i in range(response.shape[1])
            ]
            interpolated = jnp.stack(columns, axis=1)
        return apply_calibration_affine(
            interpolated,
            parameters,
            scale_key="sensitivity",
            default_scale=self.sensitivity,
            fallback_scale_key="scale",
        )

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


__all__ = [
    "DEMSObservationModel",
    "calibrated_kernel",
    "causal_convolution",
    "exponential_kernel",
    "gamma_kernel",
]
