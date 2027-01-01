"""Low-dimensional, schema-compatible waveform parameterizations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class WaveformConstraints:
    """Optional integral, variation, slew-rate, and bound constraints."""

    value_bounds: tuple[float, float] | None = None
    charge_bounds: tuple[float, float] | None = None
    energy_bounds: tuple[float, float] | None = None
    total_variation_max: float | None = None
    slew_rate_max: float | None = None

    def __post_init__(self) -> None:
        for name in ("value_bounds", "charge_bounds", "energy_bounds"):
            bounds = getattr(self, name)
            if bounds is not None and (len(bounds) != 2 or bounds[0] > bounds[1]):
                raise ValueError(f"{name} must be an ordered two-item bound")
        for name in ("total_variation_max", "slew_rate_max"):
            value = getattr(self, name)
            if value is not None and value < 0.0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, slots=True)
class WaveformFeasibility:
    feasible: bool
    violations: Mapping[str, float] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)

    @property
    def is_feasible(self) -> bool:
        return self.feasible


@dataclass(frozen=True, slots=True)
class _LevelWaveform:
    levels: tuple[float, ...]
    durations: tuple[float, ...]
    ramp: float = 0.0

    def __post_init__(self) -> None:
        levels = tuple(float(value) for value in self.levels)
        durations = tuple(float(value) for value in self.durations)
        if len(levels) != len(durations) or not levels:
            raise ValueError("levels and durations must have equal non-zero length")
        if not np.all(np.isfinite(levels + durations)):
            raise ValueError("waveform parameters must be finite")
        if any(value <= 0.0 for value in durations):
            raise ValueError("waveform durations must be positive")
        if self.ramp < 0.0:
            raise ValueError("ramp must be non-negative")
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "durations", durations)
        object.__setattr__(self, "ramp", float(self.ramp))

    @property
    def total_duration(self) -> float:
        return float(sum(self.durations))

    @property
    def boundaries(self) -> tuple[float, ...]:
        return tuple(np.cumsum((0.0,) + self.durations))

    def discontinuities(self) -> tuple[float, ...]:
        """Exact level boundaries; ramps do not hide segmentation points."""
        return self.boundaries[1:-1]

    def amplitudes(self) -> tuple[float, ...]:
        return tuple(self.levels[index] - self.levels[0] for index in range(len(self.levels)))

    @property
    def amplitude(self) -> float:
        return float(max(self.levels) - min(self.levels))

    @property
    def charge(self) -> float:
        return float(np.dot(self.levels, self.durations))

    @property
    def energy(self) -> float:
        return float(np.dot(np.square(self.levels), self.durations))

    @property
    def total_variation(self) -> float:
        return float(np.abs(np.diff(self.levels)).sum())

    @property
    def slew_rate(self) -> float:
        if self.ramp <= 0.0 or len(self.levels) < 2:
            return float("inf") if self.total_variation else 0.0
        return float(np.max(np.abs(np.diff(self.levels))) / self.ramp)

    def values_at(self, times: np.ndarray) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        boundaries = np.asarray(self.boundaries)
        index = np.clip(
            np.searchsorted(boundaries, times, side="right") - 1, 0, len(self.levels) - 1
        )
        values = np.asarray(self.levels)[index]
        if self.ramp > 0.0 and len(self.levels) > 1:
            half = self.ramp / 2.0
            for level_index in range(1, len(self.levels)):
                center = boundaries[level_index]
                mask = (times >= center - half) & (times <= center + half)
                fraction = np.clip((times - center + half) / self.ramp, 0.0, 1.0)
                values = np.where(
                    mask,
                    self.levels[level_index - 1]
                    + fraction * (self.levels[level_index] - self.levels[level_index - 1]),
                    values,
                )
        return values

    def feasibility(self, constraints: WaveformConstraints | None = None) -> WaveformFeasibility:
        if constraints is None:
            return WaveformFeasibility(True, {}, self.metrics())
        metrics = self.metrics()
        violations: dict[str, float] = {}
        if constraints.value_bounds is not None:
            low, high = constraints.value_bounds
            violations["value_lower"] = max(0.0, low - min(self.levels))
            violations["value_upper"] = max(0.0, max(self.levels) - high)
        for key, bound_key in (("charge", "charge_bounds"), ("energy", "energy_bounds")):
            bounds = getattr(constraints, bound_key)
            if bounds is not None:
                violations[f"{key}_lower"] = max(0.0, bounds[0] - metrics[key])
                violations[f"{key}_upper"] = max(0.0, metrics[key] - bounds[1])
        if constraints.total_variation_max is not None:
            violations["total_variation"] = max(
                0.0, metrics["total_variation"] - constraints.total_variation_max
            )
        if constraints.slew_rate_max is not None:
            violations["slew_rate"] = max(0.0, metrics["slew_rate"] - constraints.slew_rate_max)
        violations = {key: value for key, value in violations.items() if value > 1e-12}
        return WaveformFeasibility(not violations, violations, metrics)

    def metrics(self) -> dict[str, float]:
        return {
            "duration": self.total_duration,
            "charge": self.charge,
            "energy": self.energy,
            "total_variation": self.total_variation,
            "slew_rate": self.slew_rate,
            "minimum": min(self.levels),
            "maximum": max(self.levels),
        }

    def to_piecewise_protocol(self, *, metadata: Mapping[str, object] | None = None) -> Any:
        """Convert to :class:`hetkin.schema.PiecewiseConstantProtocol` or ramp."""
        from hetkin.schema import LinearRampProtocol, PiecewiseConstantProtocol

        starts = self.boundaries[:-1]
        payload = dict(metadata or {})
        payload.setdefault("source", "active_experiment_design")
        if self.ramp > 0.0:
            times = [0.0]
            values = [self.levels[0]]
            boundaries = self.boundaries
            for index, boundary in enumerate(boundaries[1:-1], start=1):
                half = min(self.ramp / 2.0, self.durations[index - 1], self.durations[index])
                left = boundary - half
                right = boundary + half
                if left > times[-1]:
                    times.append(left)
                    values.append(self.levels[index - 1])
                times.append(right)
                values.append(self.levels[index])
            if times[-1] < self.total_duration:
                times.append(self.total_duration)
                values.append(self.levels[-1])
            return LinearRampProtocol(tuple(times), tuple(values), payload)
        return PiecewiseConstantProtocol(tuple(starts), tuple(self.levels), payload)

    def to_schema_protocol(self, *, metadata: Mapping[str, object] | None = None) -> Any:
        return self.to_piecewise_protocol(metadata=metadata)

    def as_dict(self) -> dict[str, object]:
        return {"levels": list(self.levels), "durations": list(self.durations), "ramp": self.ramp}


@dataclass(frozen=True, slots=True)
class TwoLevelWaveform(_LevelWaveform):
    """Two-level waveform with optional ramping between levels."""

    def __post_init__(self) -> None:
        _LevelWaveform.__post_init__(self)
        if len(self.levels) != 2:
            raise ValueError("TwoLevelWaveform requires exactly two levels")

    @classmethod
    def from_duty_cycle(
        cls, low: float, high: float, period: float, duty: float, *, ramp: float = 0.0
    ) -> TwoLevelWaveform:
        if not 0.0 < duty < 1.0 or period <= 0.0:
            raise ValueError("period must be positive and duty must lie in (0, 1)")
        return cls((low, high), (period * duty, period * (1.0 - duty)), ramp)

    @classmethod
    def from_frequency(
        cls, low: float, high: float, frequency: float, duty: float = 0.5, *, ramp: float = 0.0
    ) -> TwoLevelWaveform:
        if frequency <= 0.0:
            raise ValueError("frequency must be positive")
        return cls.from_duty_cycle(low, high, 1.0 / frequency, duty, ramp=ramp)


@dataclass(frozen=True, slots=True)
class ThreeLevelWaveform(_LevelWaveform):
    """Three-level waveform suitable for baseline/pulse/recovery designs."""

    def __post_init__(self) -> None:
        _LevelWaveform.__post_init__(self)
        if len(self.levels) != 3:
            raise ValueError("ThreeLevelWaveform requires exactly three levels")

    @classmethod
    def from_duty_cycles(
        cls,
        levels: tuple[float, float, float],
        period: float,
        duties: tuple[float, float, float],
        *,
        ramp: float = 0.0,
    ) -> ThreeLevelWaveform:
        if period <= 0.0 or len(duties) != 3 or any(duty <= 0.0 for duty in duties):
            raise ValueError("period and three positive duty cycles are required")
        total = sum(duties)
        return cls(levels, tuple(period * duty / total for duty in duties), ramp)


__all__ = ["ThreeLevelWaveform", "TwoLevelWaveform", "WaveformConstraints", "WaveformFeasibility"]
