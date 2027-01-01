"""Current-channel and impedance observation helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from .base import (
    Array,
    Trajectory,
    apply_calibration_affine,
    interpolate_trajectory,
    trajectory_times,
    trajectory_values,
)
from .likelihoods import log_likelihood


def select_current_channel(faradaic: Any, capacitive: Any, channel: str = "total") -> Array:
    """Select Faradaic, capacitive, or total current density in ``A m^-2``."""
    faradaic_array = jnp.asarray(faradaic, dtype=float)
    capacitive_array = jnp.asarray(capacitive, dtype=float)
    if faradaic_array.shape != capacitive_array.shape:
        raise ValueError("Faradaic and capacitive current channels must have identical shapes")
    normalized = channel.strip().lower()
    if normalized == "faradaic":
        return faradaic_array
    if normalized == "capacitive":
        return capacitive_array
    if normalized == "total":
        return faradaic_array + capacitive_array
    raise ValueError("current channel must be faradaic, capacitive, or total")


def low_pass_filter(
    times_s: Any, signal: Any, time_constant_s: float, initial: Any | None = None
) -> Array:
    """Apply a causal first-order instrument response on an arbitrary time grid."""
    times = jnp.asarray(times_s, dtype=float)
    values = jnp.asarray(signal, dtype=float)
    if time_constant_s <= 0.0:
        raise ValueError("low-pass time_constant_s must be positive")
    if times.ndim != 1 or values.shape[0] != times.size:
        raise ValueError("signal time axis must match one-dimensional times_s")
    if not isinstance(times, jax.core.Tracer) and bool(jnp.any(jnp.diff(times) <= 0.0)):
        raise ValueError("times_s must be strictly increasing")
    first = values[0] if initial is None else jnp.asarray(initial, dtype=float)

    def step(previous: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        current, dt = inputs
        alpha = jnp.exp(-dt / time_constant_s)
        filtered = alpha * previous + (1.0 - alpha) * current
        return filtered, filtered

    _, tail = jax.lax.scan(step, first, (values[1:], jnp.diff(times)))
    return jnp.concatenate((first[None, ...], tail), axis=0)


def baseline_drift(times_s: Any, coefficients: Any) -> Array:
    """Evaluate a baseline polynomial with coefficients in ascending order."""
    times = jnp.asarray(times_s, dtype=float)
    values = jnp.asarray(coefficients, dtype=float)
    if times.ndim != 1 or values.ndim != 1 or values.size < 1:
        raise ValueError("baseline drift requires one-dimensional times and coefficients")
    return jnp.sum(jnp.stack([values[i] * times**i for i in range(values.size)]), axis=0)


@dataclass(frozen=True, slots=True)
class CurrentObservationModel:
    """Select and instrument-filter canonical electrochemical current channels."""

    faradaic_field: str | int = "faradaic_current_density_a_m2"
    capacitive_field: str | int = "capacitive_current_density_a_m2"
    channel: str = "total"
    low_pass_time_constant_s: float | None = None
    baseline_coefficients_a_m2: Array | Sequence[float] = (0.0,)
    unit: str = "A m^-2"

    def __post_init__(self) -> None:
        if self.unit != "A m^-2":
            raise ValueError("CurrentObservationModel currently requires unit='A m^-2'")
        if self.channel not in {"faradaic", "capacitive", "total"}:
            raise ValueError("current channel must be faradaic, capacitive, or total")
        if self.low_pass_time_constant_s is not None and self.low_pass_time_constant_s <= 0.0:
            raise ValueError("low_pass_time_constant_s must be positive")

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        times = jnp.asarray(measurement_times, dtype=float)
        if self.low_pass_time_constant_s is None:
            if self.channel == "faradaic":
                selected = interpolate_trajectory(physical_trajectory, times, self.faradaic_field)
            elif self.channel == "capacitive":
                selected = interpolate_trajectory(physical_trajectory, times, self.capacitive_field)
            else:
                faradaic = interpolate_trajectory(physical_trajectory, times, self.faradaic_field)
                capacitive = interpolate_trajectory(
                    physical_trajectory, times, self.capacitive_field
                )
                selected = select_current_channel(faradaic, capacitive, self.channel)
        else:
            source_times = trajectory_times(physical_trajectory)
            if self.channel == "faradaic":
                raw = trajectory_values(physical_trajectory, self.faradaic_field)
            elif self.channel == "capacitive":
                raw = trajectory_values(physical_trajectory, self.capacitive_field)
            else:
                faradaic = trajectory_values(physical_trajectory, self.faradaic_field)
                capacitive = trajectory_values(physical_trajectory, self.capacitive_field)
                raw = select_current_channel(faradaic, capacitive, self.channel)
            filtered = low_pass_filter(source_times, raw, self.low_pass_time_constant_s)
            selected = interpolate_trajectory(
                {"times": source_times, "filtered": filtered}, times, "filtered"
            )
        calibrated = apply_calibration_affine(selected, parameters, offset_key="__no_offset__")
        with_drift = calibrated + baseline_drift(times, self.baseline_coefficients_a_m2)
        return apply_calibration_affine(with_drift, parameters, scale_key="__no_scale__")

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        return log_likelihood(observed, predicted, noise)


def equivalent_circuit_impedance(frequencies_hz: Any, parameters: Mapping[str, Any]) -> Array:
    """Return a simple ``R_s + (R_ct || C_dl)`` spectrum, with optional Warburg term.

    Parameters use SI units: ``series_resistance_ohm``, ``charge_transfer_resistance_ohm``,
    ``double_layer_capacitance_f``, optional ``warburg_ohm_sqrt_s``, and optional
    ``inductance_h``.
    """
    frequencies = jnp.asarray(frequencies_hz, dtype=float)
    if frequencies.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional")
    if not isinstance(frequencies, jax.core.Tracer) and bool(jnp.any(frequencies <= 0.0)):
        raise ValueError("frequencies_hz must be positive")
    required = (
        "series_resistance_ohm",
        "charge_transfer_resistance_ohm",
        "double_layer_capacitance_f",
    )
    missing = tuple(name for name in required if name not in parameters)
    if missing:
        raise KeyError(f"equivalent-circuit parameters are missing {missing}")
    rs = jnp.asarray(parameters[required[0]], dtype=float)
    rct = jnp.asarray(parameters[required[1]], dtype=float)
    capacitance = jnp.asarray(parameters[required[2]], dtype=float)
    if not isinstance(rct, jax.core.Tracer) and bool(jnp.any(rct <= 0.0)):
        raise ValueError("charge-transfer resistance must be positive")
    if not isinstance(capacitance, jax.core.Tracer) and bool(jnp.any(capacitance < 0.0)):
        raise ValueError("double-layer capacitance must be non-negative")
    omega = 2.0 * jnp.pi * frequencies
    impedance = rs + 1.0 / (1.0 / rct + 1j * omega * capacitance)
    if "warburg_ohm_sqrt_s" in parameters:
        sigma = jnp.asarray(parameters["warburg_ohm_sqrt_s"], dtype=float)
        impedance = impedance + sigma / jnp.sqrt(1j * omega)
    if "inductance_h" in parameters:
        impedance = impedance + 1j * omega * jnp.asarray(parameters["inductance_h"], dtype=float)
    return impedance


@dataclass(frozen=True, slots=True)
class EISObservationModel:
    """Equivalent-circuit EIS operator returning complex impedance in ohms."""

    circuit_parameters: Mapping[str, Any]
    output: str = "complex"
    unit: str = "ohm"

    def __post_init__(self) -> None:
        if self.unit != "ohm":
            raise ValueError("EISObservationModel currently requires unit='ohm'")
        if self.output not in {"complex", "real_imag", "magnitude_phase"}:
            raise ValueError("EIS output must be complex, real_imag, or magnitude_phase")

    def predict_spectrum(
        self, frequencies_hz: Array | Sequence[float], parameters: Mapping[str, Any] | None = None
    ) -> Array:
        merged = dict(self.circuit_parameters)
        if parameters is not None:
            merged.update(parameters)
        impedance = equivalent_circuit_impedance(frequencies_hz, merged)
        if self.output == "complex":
            return impedance
        if self.output == "real_imag":
            return jnp.stack((jnp.real(impedance), jnp.imag(impedance)), axis=-1)
        return jnp.stack((jnp.abs(impedance), jnp.angle(impedance)), axis=-1)

    def predict(
        self,
        physical_trajectory: Trajectory,
        parameters: Mapping[str, Any] | None,
        measurement_times: Array | Sequence[float],
    ) -> Array:
        """Evaluate at frequencies supplied through the contract's sampling axis."""
        return self.predict_spectrum(measurement_times, parameters)

    def log_likelihood(self, observed: Any, predicted: Any, noise: Any) -> Array:
        observed_array = jnp.asarray(observed)
        predicted_array = jnp.asarray(predicted)
        if jnp.iscomplexobj(observed_array) or jnp.iscomplexobj(predicted_array):
            observed_array = jnp.stack(
                (jnp.real(observed_array), jnp.imag(observed_array)), axis=-1
            )
            predicted_array = jnp.stack(
                (jnp.real(predicted_array), jnp.imag(predicted_array)), axis=-1
            )
        return log_likelihood(observed_array, predicted_array, noise)


__all__ = [
    "CurrentObservationModel",
    "EISObservationModel",
    "baseline_drift",
    "equivalent_circuit_impedance",
    "low_pass_filter",
    "select_current_channel",
]
