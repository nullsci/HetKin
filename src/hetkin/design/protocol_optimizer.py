"""Constrained multi-start optimization of waveform protocols."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

from .waveforms import ThreeLevelWaveform, TwoLevelWaveform, WaveformConstraints


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    protocol: TwoLevelWaveform | ThreeLevelWaveform
    objective: float
    success: bool
    feasible: bool
    diagnostics: dict[str, object]

    @property
    def waveform(self) -> TwoLevelWaveform | ThreeLevelWaveform:
        return self.protocol


def _make_waveform(
    template: TwoLevelWaveform | ThreeLevelWaveform, vector: np.ndarray
) -> TwoLevelWaveform | ThreeLevelWaveform:
    count = len(template.levels)
    return type(template)(tuple(vector[:count]), tuple(vector[count:]), template.ramp)


def optimize_protocol(
    initial: TwoLevelWaveform | ThreeLevelWaveform,
    objective: Callable[[TwoLevelWaveform | ThreeLevelWaveform], float] | None = None,
    *,
    objective_name: str | None = None,
    predictor: Callable[[TwoLevelWaveform | ThreeLevelWaveform], object] | None = None,
    gradient: Callable[[TwoLevelWaveform | ThreeLevelWaveform], Sequence[float]] | None = None,
    weights: dict[str, float] | None = None,
    constraints: WaveformConstraints | Sequence[Callable[[object], float]] | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    n_starts: int = 8,
    seed: int = 0,
    maxiter: int = 300,
) -> OptimizationResult:
    """Maximize a callable design objective under waveform constraints.

    ``objective`` is preferred and receives a waveform.  When omitted,
    ``predictor`` may return a mapping containing ``target_partial_current``,
    ``performance``, ``faradaic_efficiency``, ``energy`` and
    ``degradation``; the standard weighted performance composition is then
    used.  Duration parameters are bounded away from zero automatically.
    """
    if n_starts <= 0:
        raise ValueError("n_starts must be positive")
    if objective is None and predictor is None:
        raise ValueError("objective or predictor is required")
    objective_fn = objective
    if objective_fn is None:
        assert predictor is not None
        selected_weights = weights or {
            "target_partial_current": 1.0,
            "performance": 1.0,
            "energy": -1.0,
            "degradation": -1.0,
        }

        def composed_objective(protocol: TwoLevelWaveform | ThreeLevelWaveform) -> float:
            values = predictor(protocol)
            if not isinstance(values, Mapping):
                if isinstance(values, (int, float, np.number)):
                    return float(values)
                raise TypeError("predictor must return a scalar or metric mapping")
            return float(
                sum(
                    selected_weights.get(key, 0.0) * float(values.get(key, 0.0))
                    for key in selected_weights
                )
            )

        objective_fn = composed_objective

    count = len(initial.levels)
    x0 = np.asarray(initial.levels + initial.durations, dtype=float)
    if bounds is None:
        if isinstance(constraints, WaveformConstraints) and constraints.value_bounds is not None:
            level_bound: tuple[float | None, float | None] = constraints.value_bounds
        else:
            level_bound = (None, None)
        bounds = [level_bound] * count + [(1e-9, None)] * count
    if len(bounds) != x0.size:
        raise ValueError("bounds must contain one pair per level and duration")
    scipy_bounds = [
        (None if lo is None else float(lo), None if hi is None else float(hi)) for lo, hi in bounds
    ]
    rng = np.random.default_rng(seed)
    starts = [x0]
    for _ in range(n_starts - 1):
        point = x0.copy()
        for index, (lower, upper) in enumerate(scipy_bounds):
            if lower is not None and upper is not None:
                point[index] = rng.uniform(lower, upper)
            else:
                scale = max(1.0, abs(point[index]))
                point[index] += rng.normal(0.0, 0.15 * scale)
                if lower is not None:
                    point[index] = max(point[index], lower + 1e-10)
                if upper is not None:
                    point[index] = min(point[index], upper - 1e-10)
        starts.append(point)

    def _waveform_margins(protocol: TwoLevelWaveform | ThreeLevelWaveform) -> np.ndarray:
        assert isinstance(constraints, WaveformConstraints)
        metrics = protocol.metrics()
        margins: list[float] = []
        if constraints.value_bounds is not None:
            low, high = constraints.value_bounds
            margins.extend(level - low for level in protocol.levels)
            margins.extend(high - level for level in protocol.levels)
        for key, bound_key in (("charge", "charge_bounds"), ("energy", "energy_bounds")):
            bound_pair = getattr(constraints, bound_key)
            if bound_pair is not None:
                margins.append(metrics[key] - bound_pair[0])
                margins.append(bound_pair[1] - metrics[key])
        if constraints.total_variation_max is not None:
            margins.append(constraints.total_variation_max - metrics["total_variation"])
        if constraints.slew_rate_max is not None:
            slew = metrics["slew_rate"]
            if np.isfinite(slew):
                margins.append(constraints.slew_rate_max - slew)
            else:
                margins.append(-1.0 - metrics["total_variation"])
        return np.asarray(margins, dtype=float)

    scipy_constraints: list[dict[str, object]] = []
    if isinstance(constraints, WaveformConstraints):
        scipy_constraints.append(
            {
                "type": "ineq",
                "fun": lambda vector: _waveform_margins(_make_waveform(initial, vector)),
            }
        )
    elif constraints is not None:
        for condition in constraints:
            scipy_constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda vector, cond=condition: float(
                        cond(_make_waveform(initial, vector))
                    ),
                }
            )

    def penalty(protocol: TwoLevelWaveform | ThreeLevelWaveform) -> float:
        if isinstance(constraints, WaveformConstraints):
            violations = protocol.feasibility(constraints).violations.values()
            return 1e6 * sum(float(value) ** 2 for value in violations)
        if constraints is None:
            return 0.0
        return 1e6 * sum(max(0.0, -float(condition(protocol))) ** 2 for condition in constraints)

    records = []
    for start in starts:

        def loss(vector: np.ndarray) -> float:
            try:
                protocol = _make_waveform(initial, vector)
                return -float(objective_fn(protocol))
            except (ValueError, FloatingPointError, OverflowError):
                return 1e20

        result = minimize(
            loss,
            start,
            method="SLSQP",
            jac=(
                None
                if gradient is None
                else lambda vector: -np.asarray(gradient(_make_waveform(initial, vector)))
            ),
            bounds=scipy_bounds,
            constraints=scipy_constraints,
            options={"maxiter": maxiter, "ftol": 1e-10},
        )
        protocol = _make_waveform(initial, result.x)
        feasibility_flag = (
            protocol.feasibility(constraints).feasible
            if isinstance(constraints, WaveformConstraints)
            else all(float(cond(protocol)) >= -1e-9 for cond in (constraints or ()))
        )
        records.append(
            (
                (1 if feasibility_flag else 0, float(objective_fn(protocol)) - penalty(protocol)),
                float(objective_fn(protocol)) - penalty(protocol),
                protocol,
                result,
            )
        )
    _, best_value, best_protocol, best_result = max(records, key=lambda item: item[0])
    feasibility = best_protocol.feasibility(
        constraints if isinstance(constraints, WaveformConstraints) else None
    )
    diagnostics = {
        "objective_name": objective_name or "callable",
        "n_starts": n_starts,
        "seed": seed,
        "optimizer_message": str(best_result.message),
        "n_function_evaluations": int(best_result.nfev),
        "violations": dict(feasibility.violations),
        "metrics": dict(feasibility.metrics),
    }
    return OptimizationResult(
        best_protocol,
        float(best_value),
        bool(best_result.success),
        feasibility.feasible,
        diagnostics,
    )


__all__ = ["OptimizationResult", "optimize_protocol"]
