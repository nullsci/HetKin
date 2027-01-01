#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Mean-field descriptor metadata helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from hetkin.scaling.thermodynamic import ThermoAxis, ThermoDescriptorScaler
from hetkin.schema import (
    InitialState,
    MeanfieldStateInit,
    ParameterSet,
    ProblemDefinition,
    SpeciesThermo,
)
from hetkin.schema.validation import (
    SchemaValidationError,
    ensure_finite,
    ensure_integer,
)

_DESCRIPTOR_METADATA_PATH = "ProblemDefinition.metadata.import_hints.descriptor_space"


@dataclass(frozen=True, slots=True)
class MeanfieldDescriptorGrid:
    """Validated descriptor-space metadata attached to a mean-field problem."""

    descriptor_names: tuple[str, str]
    descriptor_ranges: tuple[tuple[float, float], tuple[float, float]]
    resolution: tuple[int, int] | None = None
    metadata_path: str = _DESCRIPTOR_METADATA_PATH

    def axis_values(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return the x/y coordinate values implied by the metadata grid."""

        if self.resolution is None:
            raise SchemaValidationError(
                "descriptor_space metadata does not define resolution; "
                "explicit selected_points are required"
            )
        nx, ny = self.resolution
        x_values = tuple(
            ensure_finite(value, field_name="descriptor x coordinate")
            for value in np.linspace(self.descriptor_ranges[0][0], self.descriptor_ranges[0][1], nx)
        )
        y_values = tuple(
            ensure_finite(value, field_name="descriptor y coordinate")
            for value in np.linspace(self.descriptor_ranges[1][0], self.descriptor_ranges[1][1], ny)
        )
        return x_values, y_values

    def canonical_map(self) -> dict[str, object]:
        """Serialize the descriptor grid into a plain canonical mapping."""

        return {
            "descriptor_names": list(self.descriptor_names),
            "descriptor_ranges": [list(bounds) for bounds in self.descriptor_ranges],
            "resolution": None if self.resolution is None else list(self.resolution),
            "metadata_path": self.metadata_path,
        }


def extract_descriptor_grid(
    problem_input: ProblemDefinition,
) -> MeanfieldDescriptorGrid:
    """Extract validated descriptor-space metadata from a canonical problem."""

    problem = _resolve_problem_definition(problem_input)
    import_hints = problem.metadata.get("import_hints")
    if not isinstance(import_hints, Mapping):
        raise SchemaValidationError(
            "mean-field problem is missing import_hints metadata; "
            f"expected {_DESCRIPTOR_METADATA_PATH}"
        )
    descriptor_space = import_hints.get("descriptor_space")
    if not isinstance(descriptor_space, Mapping):
        raise SchemaValidationError(
            "mean-field problem is missing descriptor_space metadata; "
            f"expected {_DESCRIPTOR_METADATA_PATH}"
        )
    return MeanfieldDescriptorGrid(
        descriptor_names=_normalize_descriptor_names(descriptor_space.get("descriptor_names")),
        descriptor_ranges=_normalize_descriptor_ranges(descriptor_space.get("descriptor_ranges")),
        resolution=_normalize_resolution(descriptor_space.get("resolution")),
    )


def descriptor_points_from_metadata(
    problem_input: ProblemDefinition,
    *,
    selected_points: object | None = None,
) -> list[dict[str, object]]:
    """Materialize either the full metadata grid or explicit selected points."""

    grid = extract_descriptor_grid(problem_input)
    if selected_points is None:
        x_values, y_values = grid.axis_values()
        points: list[dict[str, object]] = []
        point_index = 0
        for x_index, x_value in enumerate(x_values):
            for y_index, y_value in enumerate(y_values):
                points.append(
                    _build_point_map(
                        index=point_index,
                        descriptor_names=grid.descriptor_names,
                        descriptor_vector=(x_value, y_value),
                        grid_index=(x_index, y_index),
                    )
                )
                point_index += 1
        return points

    raw_points = _normalize_selected_points_container(
        selected_points,
        descriptor_names=grid.descriptor_names,
    )
    return [
        _normalize_selected_point(
            raw_point,
            descriptor_names=grid.descriptor_names,
            index=index,
        )
        for index, raw_point in enumerate(raw_points)
    ]


def run_descriptor_sweep(
    problem_input: ProblemDefinition,
    runner: Callable[[ProblemDefinition, dict[str, object]], object],
    *,
    selected_points: object | None = None,
) -> dict[str, object]:
    """Execute a caller-supplied runner over descriptor points."""

    problem = _resolve_problem_definition(problem_input)
    grid = extract_descriptor_grid(problem)
    descriptor_points = descriptor_points_from_metadata(problem, selected_points=selected_points)
    result_points: list[dict[str, object]] = []
    for descriptor_point in descriptor_points:
        projected_problem = _project_problem_to_descriptor_point(problem, descriptor_point)
        point_result = runner(projected_problem, dict(descriptor_point))
        result_points.append({**descriptor_point, "result": _normalize_value(point_result)})
    return {
        "problem_name": problem.name,
        "selection_mode": "selected" if selected_points is not None else "grid",
        "point_count": len(result_points),
        "descriptor_space": grid.canonical_map(),
        "points": result_points,
    }


def run_thermo_descriptor_sweep(
    problem_input: ProblemDefinition,
    runner: Callable[[ProblemDefinition, dict[str, object]], object],
    *,
    axes: Sequence[ThermoAxis],
    warm_start: bool = True,
) -> dict[str, object]:
    """Execute a caller-supplied runner over a thermodynamic descriptor grid.

    Thermodynamic-axis analog of ``run_descriptor_sweep``:
    :class:`~hetkin.scaling.thermodynamic.ThermoDescriptorScaler` projects each
    voltage/temperature/pressure/pH/concentration point into a canonical
    ``ProblemDefinition`` with the swept state written into ``ConditionSet``
    (concentration axes write per-species gas partial pressures through
    ``species_activities``); the runner receives the projected problem and the
    descriptor point. Voltage axes dispatch to
    ``ElectrochemicalMicrokineticModel`` and temperature/pressure/concentration
    axes to ``MicrokineticModel`` through the standard compile pipeline
    (barrier shifts ``beta * n * U`` on voltage axes, matching the electrochem
    module).

    With ``warm_start=True`` the converged ``coverages`` mapping returned by the
    runner is seeded into the next point's ``initial_state`` (adjacent-point
    warm start, as in ``DescriptorSweep.run``).
    """

    problem = _resolve_problem_definition(problem_input)
    scaler = ThermoDescriptorScaler(template=problem, axes=axes)
    result_points: list[dict[str, object]] = []
    previous_coverages: dict[str, float] | None = None
    for descriptor_point in scaler.grid_points():
        raw_values = descriptor_point["descriptor_values"]
        if not isinstance(raw_values, Mapping):
            raise SchemaValidationError("thermo descriptor point is missing descriptor_values")
        projected_problem = scaler.project(raw_values)
        if warm_start and previous_coverages is not None:
            projected_problem = _seed_warm_start(projected_problem, previous_coverages)
        point_result = runner(projected_problem, dict(descriptor_point))
        result_points.append({**descriptor_point, "result": _normalize_value(point_result)})
        if warm_start:
            previous_coverages = _warm_start_coverages(point_result)
    return {
        "problem_name": problem.name,
        "selection_mode": "grid",
        "point_count": len(result_points),
        "descriptor_space": scaler.canonical_map(),
        "points": result_points,
    }


def build_thermo_descriptor_batch_map(
    problem_input: ProblemDefinition,
    *,
    axes: Sequence[ThermoAxis],
) -> dict[str, object]:
    """Build a JSON-friendly canonical thermo descriptor batch map without running the solver."""

    problem = _resolve_problem_definition(problem_input)
    scaler = ThermoDescriptorScaler(template=problem, axes=axes)
    cases = []
    for point in scaler.grid_points():
        raw_values = point["descriptor_values"]
        if not isinstance(raw_values, Mapping):
            raise SchemaValidationError("thermo descriptor point is missing descriptor_values")
        point_index = point["index"]
        if not isinstance(point_index, int):
            raise SchemaValidationError("thermo descriptor point index must be an int")
        projected_problem = scaler.project(raw_values)
        cases.append(
            {
                "case_id": f"point_{point_index:04d}",
                "descriptor_point": point,
                "problem": _normalize_value(projected_problem),
            }
        )
    return {
        "map_kind": "meanfield_thermo_descriptor_batch",
        "map_version": 1,
        "problem_name": problem.name,
        "selection_mode": "grid",
        "case_count": len(cases),
        "descriptor_space": scaler.canonical_map(),
        "notes": [
            "Thermodynamic descriptor points are lowered into canonical ConditionSet "
            "overrides (voltage/temperature/pressure/pH/concentration species partial "
            "pressures) so each case is executable through the standard compile and "
            "runtime path."
        ],
        "cases": cases,
    }


def _seed_warm_start(
    problem: ProblemDefinition,
    coverages: Mapping[str, float],
) -> ProblemDefinition:
    """Return a clone whose mean-field initial state carries the given coverages."""

    return dataclasses.replace(
        problem,
        initial_state=InitialState(
            meanfield=MeanfieldStateInit(surface_coverages=dict(coverages)),
        ),
    )


def _warm_start_coverages(result: object) -> dict[str, float] | None:
    """Extract a ``coverages`` mapping from a runner result, if present.

    Returns ``None`` when the result explicitly reports a non-converged or
    failed solve, so adjacent-point warm starts never seed from an unconverged
    coverage vector.
    """

    if _result_reports_non_convergence(result):
        return None
    if not isinstance(result, Mapping):
        return None
    raw = result.get("coverages")
    if not isinstance(raw, Mapping):
        return None
    try:
        return {
            str(name): ensure_finite(value, field_name=f"coverages[{name}]")
            for name, value in raw.items()
        }
    except SchemaValidationError:
        return None


def _result_reports_non_convergence(result: object) -> bool:
    """True when a runner result explicitly reports a non-converged/failed solve."""

    converged = getattr(result, "converged", None)
    if isinstance(converged, bool) and not converged:
        return True
    if not isinstance(result, Mapping):
        return False
    mapped_converged = result.get("converged")
    if isinstance(mapped_converged, bool) and not mapped_converged:
        return True
    status = result.get("status")
    return isinstance(status, str) and status.lower() in {"not_converged", "failed"}


def build_descriptor_batch_map(
    problem_input: ProblemDefinition,
    *,
    selected_points: object | None = None,
) -> dict[str, object]:
    """Build a JSON-friendly canonical descriptor batch map without running the solver."""

    problem = _resolve_problem_definition(problem_input)
    grid = extract_descriptor_grid(problem)
    points = descriptor_points_from_metadata(problem, selected_points=selected_points)
    cases = []
    for point in points:
        projected_problem = _project_problem_to_descriptor_point(problem, point)
        cases.append(
            {
                "case_id": _descriptor_case_id(point),
                "descriptor_point": point,
                "problem": _normalize_value(projected_problem),
            }
        )
    return {
        "map_kind": "meanfield_descriptor_batch",
        "map_version": 1,
        "problem_name": problem.name,
        "selection_mode": "selected" if selected_points is not None else "grid",
        "case_count": len(cases),
        "descriptor_space": grid.canonical_map(),
        "notes": [
            "Descriptor points are lowered into canonical species thermo overrides so each case "
            "is executable through the standard compile and runtime path."
        ],
        "cases": cases,
    }


def _project_problem_to_descriptor_point(
    problem: ProblemDefinition,
    descriptor_point: Mapping[str, object],
) -> ProblemDefinition:
    descriptor_values = descriptor_point.get("descriptor_values")
    if not isinstance(descriptor_values, Mapping):
        raise SchemaValidationError("descriptor point is missing descriptor_values mapping")
    chemistry_species = problem.chemistry.species_by_name
    overrides = {str(name): _coerce_float(value) for name, value in descriptor_values.items()}
    missing = [name for name in overrides if name not in chemistry_species]
    if missing:
        raise SchemaValidationError(
            f"descriptor runtime projection requires canonical species entries for {missing!r}"
        )

    thermo = _project_descriptor_species_thermo(problem.thermo, overrides)
    case_metadata = dict(problem.metadata)
    case_metadata["descriptor_batch"] = {
        "point": _normalize_value(descriptor_point),
        "runtime_projection": "canonical_species_thermo_override",
        "target_species": list(overrides),
    }
    return dataclasses.replace(problem, thermo=thermo, metadata=case_metadata)


def _project_descriptor_species_thermo(
    parameter_set: ParameterSet,
    overrides: Mapping[str, float],
) -> ParameterSet:
    new_species_thermo: list[SpeciesThermo] = []
    seen: set[str] = set()
    for item in parameter_set.species_thermo:
        if item.species in overrides:
            seen.add(item.species)
            new_species_thermo.append(
                dataclasses.replace(item, formation_energy_ev=overrides[item.species])
            )
        else:
            new_species_thermo.append(item)
    for species_name, formation_energy_ev in overrides.items():
        if species_name in seen:
            continue
        new_species_thermo.append(
            SpeciesThermo(
                species=species_name,
                formation_energy_ev=formation_energy_ev,
                metadata={
                    "descriptor_projection": {
                        "source": _DESCRIPTOR_METADATA_PATH,
                        "runtime_projection": "canonical_species_thermo_override",
                    }
                },
            )
        )
    return dataclasses.replace(parameter_set, species_thermo=tuple(new_species_thermo))


def _resolve_problem_definition(problem_input: ProblemDefinition) -> ProblemDefinition:
    if isinstance(problem_input, ProblemDefinition):
        return problem_input
    raise TypeError("descriptor sweep helpers require a ProblemDefinition")


def _normalize_descriptor_names(raw_names: object) -> tuple[str, str]:
    if not isinstance(raw_names, Sequence) or isinstance(raw_names, (str, bytes, bytearray)):
        raise SchemaValidationError("descriptor_names must be a two-item sequence of strings")
    normalized = tuple(str(item).strip() for item in raw_names)
    if len(normalized) != 2 or any(not item for item in normalized):
        raise SchemaValidationError("descriptor_names must contain exactly two non-empty strings")
    return normalized


def _normalize_descriptor_ranges(
    raw_ranges: object,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not isinstance(raw_ranges, Sequence) or isinstance(raw_ranges, (str, bytes, bytearray)):
        raise SchemaValidationError("descriptor_ranges must be a two-item sequence of [min, max]")
    if len(raw_ranges) != 2:
        raise SchemaValidationError("descriptor_ranges must define exactly two descriptor axes")
    normalized_bounds: list[tuple[float, float]] = []
    for index, bounds in enumerate(raw_ranges):
        if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes, bytearray)):
            raise SchemaValidationError(
                f"descriptor_ranges[{index}] must be a two-item numeric sequence"
            )
        if len(bounds) != 2:
            raise SchemaValidationError(
                f"descriptor_ranges[{index}] must contain exactly [min, max]"
            )
        normalized_bounds.append((_coerce_float(bounds[0]), _coerce_float(bounds[1])))
    return tuple(normalized_bounds)  # type: ignore[return-value]


def _normalize_resolution(raw_resolution: object) -> tuple[int, int] | None:
    if raw_resolution is None:
        return None
    if isinstance(raw_resolution, int):
        if raw_resolution <= 0:
            raise SchemaValidationError("resolution must be > 0")
        return raw_resolution, raw_resolution
    if not isinstance(raw_resolution, Sequence) or isinstance(
        raw_resolution, (str, bytes, bytearray)
    ):
        raise SchemaValidationError("resolution must be an int or a two-item integer sequence")
    if len(raw_resolution) != 2:
        raise SchemaValidationError("resolution sequence must contain exactly two integers")
    resolution = tuple(_coerce_int(value) for value in raw_resolution)
    if resolution[0] <= 0 or resolution[1] <= 0:
        raise SchemaValidationError("resolution values must be > 0")
    return resolution  # type: ignore[return-value]


def _normalize_selected_points_container(
    selected_points: object,
    *,
    descriptor_names: tuple[str, str],
) -> list[object]:
    if _looks_like_single_point(selected_points, descriptor_names=descriptor_names):
        return [selected_points]
    if not isinstance(selected_points, Sequence) or isinstance(
        selected_points, (str, bytes, bytearray)
    ):
        raise TypeError("selected_points must be one point or a sequence of points")
    return list(selected_points)


def _looks_like_single_point(
    value: object,
    *,
    descriptor_names: tuple[str, str],
) -> bool:
    if isinstance(value, Mapping):
        return True
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return False
    if len(value) in {2, 3} and all(_is_number(item) for item in value[:2]):
        return len(value) == 2 or isinstance(value[2], str)
    if len(value) == 0:
        return False
    if isinstance(value[0], Mapping):
        return False
    return all(name in value for name in descriptor_names)


def _normalize_selected_point(
    raw_point: object,
    *,
    descriptor_names: tuple[str, str],
    index: int,
) -> dict[str, object]:
    label: str | None = None
    if isinstance(raw_point, Mapping):
        label_value = raw_point.get("label")
        if label_value is not None:
            label = str(label_value)
        if "descriptor_values" in raw_point:
            descriptor_values = raw_point["descriptor_values"]
            if not isinstance(descriptor_values, Mapping):
                raise TypeError("selected point descriptor_values must be a mapping")
            descriptor_vector = (
                _coerce_float(descriptor_values[descriptor_names[0]]),
                _coerce_float(descriptor_values[descriptor_names[1]]),
            )
        elif "descriptor_vector" in raw_point or "values" in raw_point:
            raw_vector = raw_point.get("descriptor_vector", raw_point.get("values"))
            descriptor_vector = _normalize_point_vector(raw_vector)
        else:
            descriptor_vector = (
                _coerce_float(raw_point[descriptor_names[0]]),
                _coerce_float(raw_point[descriptor_names[1]]),
            )
    else:
        if not isinstance(raw_point, Sequence) or isinstance(raw_point, (str, bytes, bytearray)):
            raise TypeError("selected point must be a mapping or a numeric pair")
        if len(raw_point) not in {2, 3}:
            raise TypeError("selected point sequence must have length 2 or 3")
        descriptor_vector = _normalize_point_vector(raw_point[:2])
        if len(raw_point) == 3:
            label = str(raw_point[2])
    return _build_point_map(
        index=index,
        descriptor_names=descriptor_names,
        descriptor_vector=descriptor_vector,
        grid_index=None,
        label=label,
    )


def _normalize_point_vector(raw_vector: object) -> tuple[float, float]:
    if not isinstance(raw_vector, Sequence) or isinstance(raw_vector, (str, bytes, bytearray)):
        raise TypeError("descriptor point vector must be a two-item numeric sequence")
    if len(raw_vector) != 2:
        raise TypeError("descriptor point vector must contain exactly two numeric values")
    return _coerce_float(raw_vector[0]), _coerce_float(raw_vector[1])


def _build_point_map(
    *,
    index: int,
    descriptor_names: tuple[str, str],
    descriptor_vector: tuple[float, float],
    grid_index: tuple[int, int] | None,
    label: str | None = None,
) -> dict[str, object]:
    return {
        "index": index,
        "grid_index": None if grid_index is None else [grid_index[0], grid_index[1]],
        "label": label,
        "descriptor_vector": [descriptor_vector[0], descriptor_vector[1]],
        "descriptor_values": {
            descriptor_names[0]: descriptor_vector[0],
            descriptor_names[1]: descriptor_vector[1],
        },
    }


def _descriptor_case_id(point: Mapping[str, object]) -> str:
    label = point.get("label")
    if label:
        return str(label)
    return f"point_{ensure_integer(point['index'], field_name='descriptor point index'):04d}"


def _normalize_value(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return _normalize_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return {
            field.name: _normalize_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _normalize_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_normalize_value(item) for item in value.tolist()]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _normalize_value(tolist())
    raise TypeError(f"runner result contains unsupported value of type {type(value).__name__!r}")


def _coerce_float(value: object) -> float:
    return ensure_finite(value, field_name="descriptor value")


def _coerce_int(value: object) -> int:
    return ensure_integer(value, field_name="descriptor resolution")


def _is_number(value: object) -> bool:
    try:
        ensure_finite(value, field_name="descriptor value")
    except SchemaValidationError:
        return False
    return True


__all__ = [
    "MeanfieldDescriptorGrid",
    "build_descriptor_batch_map",
    "build_thermo_descriptor_batch_map",
    "descriptor_points_from_metadata",
    "extract_descriptor_grid",
    "run_descriptor_sweep",
    "run_thermo_descriptor_sweep",
]
