"""Traced condition sweeps over a canonical mean-field problem.

Runs one compiled model across a grid of (temperature, partial-pressure)
conditions through ``solve_steady_state_condition_batch`` -- one compilation
serves the whole grid -- and reports per-point coverages and convergence
flags, plus optionally the per-reaction net rates at the solved coverages
(``return_net_rates=True`` / CLI ``--net-rates``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp

from hetkin.compile import compile_problem
from hetkin.compile.compiler import CompiledMeanfieldProblem
from hetkin.schema import ProblemDefinition
from hetkin.schema.conditions import ConditionSet

ConditionPoint = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ConditionSweepResult:
    """Per-point results of one traced condition sweep.

    When ``return_net_rates`` is set, each point row carries a
    ``net_rates`` mapping from reaction label to net rate at the solved
    coverages, and ``net_rates_array`` holds the raw ``(n, n_reactions)``
    array for vectorized downstream analysis.
    """

    points: tuple[dict[str, Any], ...]
    n_conditions: int
    n_converged: int
    n_failed: int
    max_iterations: int
    tolerance: float
    net_rates: Any = None
    net_reaction_labels: tuple[str, ...] = ()
    n_guesses: int = 8
    solver_method: str = "multi_guess"
    continuation_chunk: int | None = None


def parse_conditions_payload(payload: Mapping[str, Any]) -> list[ConditionPoint]:
    """Normalize a conditions JSON payload into ordered sweep points."""
    points = payload.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("conditions payload must contain a non-empty 'points' list")
    normalized: list[ConditionPoint] = []
    for index, raw in enumerate(points):
        if not isinstance(raw, Mapping):
            raise TypeError(f"conditions.points[{index}] must be a mapping")
        temperature = raw.get("temperature_k")
        if temperature is None:
            raise ValueError(f"conditions.points[{index}] is missing temperature_k")
        fractions = raw.get("gas_mole_fractions", {})
        if not isinstance(fractions, Mapping):
            raise TypeError(f"conditions.points[{index}].gas_mole_fractions must be a mapping")
        normalized.append(
            {
                "temperature_k": float(temperature),
                "gas_mole_fractions": {str(k): float(v) for k, v in fractions.items()},
                "pressure_bar": (
                    float(raw["pressure_bar"]) if raw.get("pressure_bar") is not None else None
                ),
            }
        )
    return normalized


def load_conditions_file(path: str | Path) -> list[ConditionPoint]:
    """Load sweep points from a JSON/YAML conditions file."""
    import json

    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"conditions file {source} must contain a JSON/YAML mapping")
    return parse_conditions_payload(payload)


def build_conditions_fingerprint(
    conditions_payload: Mapping[str, Any],
    *,
    problem_path: str | Path | None = None,
    hetkin_version: str | None = None,
    solver_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fingerprint the conditions payload, the problem file, and solver knobs.

    ``solver_settings`` (max_iterations, tolerance, solver_method, ...) change
    the numbers a sweep produces; folding them into the hash means two runs
    with identical conditions but different solver knobs can never share a
    fingerprint.
    """

    normalized = {str(key): value for key, value in sorted(conditions_payload.items())}
    if solver_settings:
        normalized["solver_settings"] = {
            str(key): value for key, value in sorted(solver_settings.items())
        }
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    conditions_sha256 = hashlib.sha256(encoded).hexdigest()
    fingerprint: dict[str, Any] = {
        "kind": "condition_sweep_fingerprint",
        "conditions_sha256": conditions_sha256,
    }
    if solver_settings:
        fingerprint["solver_settings"] = dict(solver_settings)
    if hetkin_version:
        fingerprint["hetkin_version"] = hetkin_version
    if problem_path is not None:
        source = Path(problem_path)
        if source.is_file():
            fingerprint["problem_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            fingerprint["problem_name"] = source.name
    return fingerprint


def run_condition_sweep(
    problem: ProblemDefinition,
    points: list[ConditionPoint],
    *,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    return_net_rates: bool = False,
    continuation_chunk: int | None = None,
    solver_method: str = "multi_guess",
    n_guesses: int = 8,
) -> ConditionSweepResult:
    """Execute the traced condition sweep for one canonical problem.

    ``continuation_chunk`` splits the sweep into chunks of at most that many
    points (input order) and warm-starts each chunk from the previous
    chunk's final coverages -- continuation along the sweep direction.
    Points should therefore be ordered along the ramp the caller wants to
    track (e.g. temperature-major). Chunks of equal shape share the same
    compiled kernel, so chunking costs one compilation total; branch
    selection on stiff multi-branch models can differ from the single
    cold batch and rows stay honestly reported either way.

    ``solver_method`` selects the traced kernel per point (``"multi_guess"``,
    ``"newton"``, ``"ptc"``, or ``"scan_continuation"`` for sequential
    compiled branch tracking across ordered points).
    """
    compiled = compile_problem(problem)
    if not isinstance(compiled, CompiledMeanfieldProblem):
        raise TypeError("condition sweep requires a mean-field problem")
    model = compiled.build_model()
    parameters = compiled.build_runtime_parameters()

    temperatures = [point["temperature_k"] for point in points]
    gas_pressures = []
    known_gas = set(model.gas_species)
    conditions = problem.conditions
    if not isinstance(conditions, ConditionSet):
        raise TypeError("condition sweep requires ConditionSet conditions")
    default_total_bar = float(conditions.total_pressure_bar)
    for point_idx, point in enumerate(points):
        unknown_species = set(point["gas_mole_fractions"]) - known_gas
        if unknown_species:
            raise ValueError(
                f"conditions.points[{point_idx}] references unknown gas species: "
                f"{sorted(unknown_species)}"
            )
        raw_pressure = point.get("pressure_bar")
        resolved_pressure = default_total_bar if raw_pressure is None else float(raw_pressure)
        point["pressure_bar"] = resolved_pressure
        point_pressures = {}
        for species, fraction in point["gas_mole_fractions"].items():
            point_pressures[species] = fraction * float(resolved_pressure)
        gas_pressures.append(point_pressures)

    batches: list[Any] = []
    if continuation_chunk is not None:
        chunk = int(continuation_chunk)
        if chunk < 1:
            raise ValueError("continuation_chunk must be a positive integer")
        warm_start: Any | None = None
        for start in range(0, len(points), chunk):
            stop = min(start + chunk, len(points))
            batches.append(
                model.solve_steady_state_condition_batch(
                    temperatures=temperatures[start:stop],
                    gas_partial_pressures=gas_pressures[start:stop],
                    parameters=parameters,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                    return_net_rates=return_net_rates,
                    initial_guess=warm_start,
                    solver_method=solver_method,
                    n_guesses=n_guesses,
                )
            )
            last_cov = batches[-1].coverages[-1]
            if bool(jnp.all(jnp.isfinite(last_cov))) and bool(batches[-1].converged[-1]):
                warm_start = last_cov
            else:
                warm_start = None
        coverages = _concat_or_none([b.coverages for b in batches])
        converged = _concat_or_none([b.converged for b in batches])
        net_rates = _concat_or_none([b.net_rates for b in batches])
    else:
        batch = model.solve_steady_state_condition_batch(
            temperatures=temperatures,
            gas_partial_pressures=gas_pressures,
            parameters=parameters,
            max_iterations=max_iterations,
            tolerance=tolerance,
            return_net_rates=return_net_rates,
            solver_method=solver_method,
            n_guesses=n_guesses,
        )
        coverages = batch.coverages
        converged = batch.converged
        net_rates = batch.net_rates
    adsorbate_names = [model.network.species_names[index] for index in model.adsorbate_indices]
    reaction_labels = tuple(model.network.reaction_labels)

    rows: list[dict[str, Any]] = []
    n_converged = 0
    for index, point in enumerate(points):
        row: dict[str, Any] = {
            "temperature_k": point["temperature_k"],
            "pressure_bar": point.get("pressure_bar"),
            "gas_mole_fractions": dict(point["gas_mole_fractions"]),
            "converged": bool(converged[index]),
            "surface_coverages": {
                name: float(coverages[index, species_index])
                for species_index, name in enumerate(adsorbate_names)
            },
        }
        if net_rates is not None:
            row["net_rates"] = {
                label: float(net_rates[index, reaction_index])
                for reaction_index, label in enumerate(reaction_labels)
            }
        if bool(converged[index]):
            n_converged += 1
        rows.append(row)

    return ConditionSweepResult(
        points=tuple(rows),
        n_conditions=len(points),
        n_converged=n_converged,
        n_failed=len(points) - n_converged,
        max_iterations=max_iterations,
        tolerance=tolerance,
        net_rates=net_rates,
        net_reaction_labels=reaction_labels,
        n_guesses=int(n_guesses),
        solver_method=str(solver_method),
        continuation_chunk=continuation_chunk,
    )


def _concat_or_none(arrays: list[Any]) -> Any:
    """Concatenate per-chunk arrays; None stays None."""
    if arrays and arrays[0] is None:
        return None
    return jnp.concatenate(arrays, axis=0)


__all__ = ["ConditionSweepResult", "run_condition_sweep"]
