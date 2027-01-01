#!/usr/bin/env python3
"""
Description: runtime.yaml overrides for canonical HetKin problems.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Literal, cast

from hetkin.schema import (
    ConditionSet,
    ExperimentGrid,
    LatticeNumerics,
    MeanfieldNumerics,
    ProblemDefinition,
    SolveMode,
    SolverFamily,
    SolverRequest,
)

DEFAULT_RUNTIME_YAML_NAME = "runtime.yaml"


class HetkinCarError(ValueError):
    """Raised when a runtime.yaml file cannot be parsed or merged."""


@dataclass(frozen=True, slots=True)
class HetkinCarOverrides:
    """Parsed runtime overrides from one runtime.yaml file."""

    condition_updates: dict[str, object] = field(default_factory=dict)
    solver_family: SolverFamily | None = None
    mode: SolveMode | None = None
    meanfield_updates: dict[str, object] = field(default_factory=dict)
    lattice_updates: dict[str, object] = field(default_factory=dict)
    sample_steps: tuple[int, ...] | None = None
    write_canonical_output: bool | None = None
    write_summary: bool | None = None
    write_artifacts: bool | None = None
    output_format: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimeOverrideLocation:
    """Resolved runtime override location and source type."""

    path: Path
    source_kind: str


def load_runtime_yaml(path: str | Path) -> HetkinCarOverrides:
    """Parse one runtime.yaml file into structured override groups."""

    source_path = Path(path)
    import yaml  # type: ignore[import-untyped]

    payload = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise HetkinCarError(f"{source_path} must contain a mapping payload")
    return _group_runtime_yaml_payload(payload, source_path=source_path)


def load_runtime_overrides(path: str | Path) -> HetkinCarOverrides:
    """Load runtime overrides from a runtime.yaml file."""

    return load_runtime_yaml(path)


def merge_problem_with_runtime_overrides(
    problem: ProblemDefinition,
    overrides: HetkinCarOverrides,
) -> ProblemDefinition:
    """Return a problem definition with runtime overrides applied."""

    conditions = _merge_conditions(problem.conditions, overrides.condition_updates)
    solver = _merge_solver(problem.solver, overrides)
    return replace(problem, conditions=conditions, solver=solver)


def resolve_runtime_override_path(
    problem_path: str | Path,
    *,
    explicit_runtime_path: str | Path | None = None,
) -> RuntimeOverrideLocation | None:
    """Resolve the runtime.yaml override path for one problem file or case directory."""

    if explicit_runtime_path is not None:
        return RuntimeOverrideLocation(
            path=Path(explicit_runtime_path),
            source_kind="runtime_yaml",
        )

    base_path = Path(problem_path)
    case_root = base_path if base_path.is_dir() else base_path.parent
    runtime_candidate = case_root / DEFAULT_RUNTIME_YAML_NAME
    if runtime_candidate.is_file():
        return RuntimeOverrideLocation(
            path=runtime_candidate,
            source_kind="runtime_yaml",
        )
    return None


def runtime_overrides_to_mapping(overrides: HetkinCarOverrides) -> dict[str, object]:
    """Convert runtime overrides into the runtime.yaml mapping surface."""

    payload: dict[str, object] = {}
    if overrides.condition_updates:
        payload["conditions"] = dict(overrides.condition_updates)

    solver_payload: dict[str, object] = {}
    if overrides.solver_family is not None:
        solver_payload["family"] = overrides.solver_family.value
    if overrides.mode is not None:
        solver_payload["mode"] = overrides.mode.value
    if overrides.meanfield_updates:
        solver_payload["meanfield"] = dict(overrides.meanfield_updates)
    if overrides.lattice_updates:
        solver_payload["lattice"] = dict(overrides.lattice_updates)
    if solver_payload:
        payload["solver"] = solver_payload

    if overrides.sample_steps is not None:
        payload["sample_steps"] = list(overrides.sample_steps)

    output_payload: dict[str, object] = {}
    if overrides.write_canonical_output is not None:
        output_payload["write_canonical_output"] = overrides.write_canonical_output
    if overrides.write_summary is not None:
        output_payload["write_summary"] = overrides.write_summary
    if overrides.write_artifacts is not None:
        output_payload["write_artifacts"] = overrides.write_artifacts
    if overrides.output_format is not None:
        output_payload["output_format"] = overrides.output_format
    if output_payload:
        payload["output"] = output_payload

    return payload


def write_runtime_yaml(
    path: str | Path,
    overrides: HetkinCarOverrides,
) -> Path:
    """Write one runtime.yaml payload from the shared override structure."""

    target_path = Path(path)
    import yaml

    payload = runtime_overrides_to_mapping(overrides)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return target_path


def _parse_output_format(
    raw_value: str,
    *,
    source_path: Path,
    line_number: int,
) -> str:
    normalized = raw_value.strip().lower()
    if normalized in {"json", "yaml", "yml"}:
        return "yaml" if normalized == "yml" else normalized
    raise HetkinCarError(
        f"{source_path}:{line_number} expected output format json|yaml, got {raw_value!r}"
    )


def _group_runtime_yaml_payload(
    payload: Mapping[str, object],
    *,
    source_path: Path,
) -> HetkinCarOverrides:
    _raise_on_unknown_keys(
        payload,
        supported_keys={"conditions", "solver", "sample_steps", "output"},
        source_path=source_path,
        section="runtime.yaml",
    )

    condition_updates: dict[str, object] = {}
    if "conditions" in payload:
        raw_conditions = _require_mapping(
            payload["conditions"],
            source_path=source_path,
            section="conditions",
        )
        _raise_on_unknown_keys(
            raw_conditions,
            supported_keys={
                "temperature_k",
                "total_pressure_bar",
                "potential_v",
                "ph",
                "gas_mole_fractions",
                "species_activities",
            },
            source_path=source_path,
            section="conditions",
        )
        if "temperature_k" in raw_conditions:
            condition_updates["temperature_k"] = _coerce_float_value(
                raw_conditions["temperature_k"],
                source_path=source_path,
                section="conditions.temperature_k",
            )
        if "total_pressure_bar" in raw_conditions:
            condition_updates["total_pressure_bar"] = _coerce_float_value(
                raw_conditions["total_pressure_bar"],
                source_path=source_path,
                section="conditions.total_pressure_bar",
            )
        if "potential_v" in raw_conditions:
            condition_updates["potential_v"] = _coerce_float_value(
                raw_conditions["potential_v"],
                source_path=source_path,
                section="conditions.potential_v",
            )
        if "ph" in raw_conditions:
            condition_updates["ph"] = _coerce_float_value(
                raw_conditions["ph"],
                source_path=source_path,
                section="conditions.ph",
            )
        if "gas_mole_fractions" in raw_conditions:
            condition_updates["gas_mole_fractions"] = _coerce_float_mapping(
                raw_conditions["gas_mole_fractions"],
                source_path=source_path,
                section="conditions.gas_mole_fractions",
            )
        if "species_activities" in raw_conditions:
            condition_updates["species_activities"] = _coerce_float_mapping(
                raw_conditions["species_activities"],
                source_path=source_path,
                section="conditions.species_activities",
            )

    solver_family: SolverFamily | None = None
    mode: SolveMode | None = None
    meanfield_updates: dict[str, object] = {}
    lattice_updates: dict[str, object] = {}
    if "solver" in payload:
        raw_solver = _require_mapping(
            payload["solver"],
            source_path=source_path,
            section="solver",
        )
        _raise_on_unknown_keys(
            raw_solver,
            supported_keys={"family", "mode", "meanfield", "lattice"},
            source_path=source_path,
            section="solver",
        )
        if "family" in raw_solver:
            solver_family = SolverFamily(str(raw_solver["family"]).strip().lower())
        if "mode" in raw_solver:
            mode = SolveMode(str(raw_solver["mode"]).strip().lower())
        if "meanfield" in raw_solver:
            raw_meanfield = _require_mapping(
                raw_solver["meanfield"],
                source_path=source_path,
                section="solver.meanfield",
            )
            _raise_on_unknown_keys(
                raw_meanfield,
                supported_keys={
                    "steady_state_tolerance",
                    "max_newton_iterations",
                    "transient_end_time_s",
                    "transient_time_points",
                    "solver_method",
                },
                source_path=source_path,
                section="solver.meanfield",
            )
            if "steady_state_tolerance" in raw_meanfield:
                meanfield_updates["steady_state_tolerance"] = _coerce_float_value(
                    raw_meanfield["steady_state_tolerance"],
                    source_path=source_path,
                    section="solver.meanfield.steady_state_tolerance",
                )
            if "max_newton_iterations" in raw_meanfield:
                meanfield_updates["max_newton_iterations"] = _coerce_int_value(
                    raw_meanfield["max_newton_iterations"],
                    source_path=source_path,
                    section="solver.meanfield.max_newton_iterations",
                )
            if "transient_end_time_s" in raw_meanfield:
                meanfield_updates["transient_end_time_s"] = _coerce_float_value(
                    raw_meanfield["transient_end_time_s"],
                    source_path=source_path,
                    section="solver.meanfield.transient_end_time_s",
                )
            if "transient_time_points" in raw_meanfield:
                meanfield_updates["transient_time_points"] = _coerce_int_value(
                    raw_meanfield["transient_time_points"],
                    source_path=source_path,
                    section="solver.meanfield.transient_time_points",
                )
            if "solver_method" in raw_meanfield:
                meanfield_updates["solver_method"] = _coerce_string_value(
                    raw_meanfield["solver_method"],
                    source_path=source_path,
                    section="solver.meanfield.solver_method",
                )
        if "lattice" in raw_solver:
            raw_lattice = _require_mapping(
                raw_solver["lattice"],
                source_path=source_path,
                section="solver.lattice",
            )
            _raise_on_unknown_keys(
                raw_lattice,
                supported_keys={
                    "max_events",
                    "random_seed",
                    "sampling_interval",
                    "warmup_events",
                    "backend",
                },
                source_path=source_path,
                section="solver.lattice",
            )
            if "max_events" in raw_lattice:
                lattice_updates["max_events"] = _coerce_int_value(
                    raw_lattice["max_events"],
                    source_path=source_path,
                    section="solver.lattice.max_events",
                )
            if "random_seed" in raw_lattice:
                lattice_updates["random_seed"] = _coerce_int_value(
                    raw_lattice["random_seed"],
                    source_path=source_path,
                    section="solver.lattice.random_seed",
                )
            if "sampling_interval" in raw_lattice:
                lattice_updates["sampling_interval"] = _coerce_int_value(
                    raw_lattice["sampling_interval"],
                    source_path=source_path,
                    section="solver.lattice.sampling_interval",
                )
            if "warmup_events" in raw_lattice:
                lattice_updates["warmup_events"] = _coerce_int_value(
                    raw_lattice["warmup_events"],
                    source_path=source_path,
                    section="solver.lattice.warmup_events",
                )
            if "backend" in raw_lattice:
                lattice_updates["backend"] = _coerce_string_value(
                    raw_lattice["backend"],
                    source_path=source_path,
                    section="solver.lattice.backend",
                )

    sample_steps: tuple[int, ...] | None = None
    if "sample_steps" in payload:
        sample_steps = _coerce_int_sequence(
            payload["sample_steps"],
            source_path=source_path,
            section="sample_steps",
        )

    write_canonical_output: bool | None = None
    write_summary: bool | None = None
    write_artifacts: bool | None = None
    output_format: str | None = None
    if "output" in payload:
        raw_output = _require_mapping(
            payload["output"],
            source_path=source_path,
            section="output",
        )
        _raise_on_unknown_keys(
            raw_output,
            supported_keys={
                "write_canonical_output",
                "write_summary",
                "write_artifacts",
                "output_format",
            },
            source_path=source_path,
            section="output",
        )
        if "write_canonical_output" in raw_output:
            write_canonical_output = _coerce_bool_value(
                raw_output["write_canonical_output"],
                source_path=source_path,
                section="output.write_canonical_output",
            )
        if "write_summary" in raw_output:
            write_summary = _coerce_bool_value(
                raw_output["write_summary"],
                source_path=source_path,
                section="output.write_summary",
            )
        if "write_artifacts" in raw_output:
            write_artifacts = _coerce_bool_value(
                raw_output["write_artifacts"],
                source_path=source_path,
                section="output.write_artifacts",
            )
        if "output_format" in raw_output:
            output_format = _parse_output_format(
                str(raw_output["output_format"]).strip(),
                source_path=source_path,
                line_number=1,
            )

    return HetkinCarOverrides(
        condition_updates=condition_updates,
        solver_family=solver_family,
        mode=mode,
        meanfield_updates=meanfield_updates,
        lattice_updates=lattice_updates,
        sample_steps=sample_steps,
        write_canonical_output=write_canonical_output,
        write_summary=write_summary,
        write_artifacts=write_artifacts,
        output_format=output_format,
    )


def _require_mapping(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise HetkinCarError(f"{source_path} section {section!r} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _raise_on_unknown_keys(
    mapping: Mapping[str, object],
    *,
    supported_keys: set[str],
    source_path: Path,
    section: str,
) -> None:
    unknown_keys = sorted(str(key) for key in mapping if str(key) not in supported_keys)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        raise HetkinCarError(f"{source_path} section {section!r} does not support keys: {joined}")


def _coerce_float_value(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise HetkinCarError(f"{source_path} section {section!r} requires a float value")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HetkinCarError(f"{source_path} section {section!r} requires a float value") from exc
    if not math.isfinite(numeric):
        raise HetkinCarError(f"{source_path} section {section!r} requires a finite float value")
    return numeric


def _coerce_int_value(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> int:
    if isinstance(value, bool):
        raise HetkinCarError(f"{source_path} section {section!r} requires an integer value")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise HetkinCarError(
                f"{source_path} section {section!r} requires an integer value; got {value!r}"
            )
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HetkinCarError(
                f"{source_path} section {section!r} requires an integer value"
            ) from exc
    if isinstance(value, str):
        try:
            numeric = float(value.strip())
        except (TypeError, ValueError, OverflowError) as exc:
            raise HetkinCarError(
                f"{source_path} section {section!r} requires an integer value"
            ) from exc
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise HetkinCarError(
                f"{source_path} section {section!r} requires an integer value; got {value!r}"
            )
        try:
            return int(numeric)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HetkinCarError(
                f"{source_path} section {section!r} requires an integer value"
            ) from exc
    raise HetkinCarError(f"{source_path} section {section!r} requires an integer value")


def _coerce_string_value(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HetkinCarError(f"{source_path} section {section!r} requires a non-empty string")
    return value.strip()


def _coerce_backend_value(value: object) -> Literal["python_baseline", "numba"]:
    normalized = str(value).strip()
    if normalized == "python_baseline":
        return "python_baseline"
    if normalized == "numba":
        return "numba"
    raise HetkinCarError(
        "runtime.yaml section 'solver.lattice.backend' requires python_baseline or numba"
    )


def _coerce_bool_value(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise HetkinCarError(f"{source_path} section {section!r} requires a boolean value")


def _coerce_float_mapping(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> dict[str, float]:
    raw_mapping = _require_mapping(value, source_path=source_path, section=section)
    return {
        str(name): _coerce_float_value(
            item,
            source_path=source_path,
            section=f"{section}.{name}",
        )
        for name, item in raw_mapping.items()
    }


def _coerce_int_sequence(
    value: object,
    *,
    source_path: Path,
    section: str,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise HetkinCarError(f"{source_path} section {section!r} must be a list of integers")
    values = tuple(
        _coerce_int_value(item, source_path=source_path, section=section) for item in value
    )
    if not values:
        raise HetkinCarError(f"{source_path} section {section!r} must not be empty")
    return values


def _merge_conditions(
    conditions: ConditionSet | ExperimentGrid,
    updates: dict[str, object],
) -> ConditionSet | ExperimentGrid:
    if not updates:
        return conditions
    if isinstance(conditions, ConditionSet):
        return replace(conditions, **cast(Any, updates))
    return replace(
        conditions,
        base_conditions=replace(conditions.base_conditions, **cast(Any, updates)),
    )


def _merge_solver(solver: SolverRequest, overrides: HetkinCarOverrides) -> SolverRequest:
    resolved_family = solver.family if overrides.solver_family is None else overrides.solver_family
    resolved_mode = solver.mode if overrides.mode is None else overrides.mode

    if overrides.meanfield_updates and resolved_family is not SolverFamily.MEANFIELD:
        raise HetkinCarError("meanfield runtime keys require solver family 'meanfield'")
    if overrides.lattice_updates and resolved_family is not SolverFamily.LATTICE_KMC:
        raise HetkinCarError("lattice runtime keys require solver family 'lattice_kmc'")

    meanfield = solver.meanfield
    lattice = solver.lattice

    if resolved_family is SolverFamily.MEANFIELD:
        meanfield = replace(
            meanfield or MeanfieldNumerics(), **cast(Any, overrides.meanfield_updates)
        )
        lattice = None
    else:
        lattice = _merge_lattice_numerics(lattice, overrides.lattice_updates)
        meanfield = None

    return replace(
        solver,
        family=resolved_family,
        mode=resolved_mode,
        meanfield=meanfield,
        lattice=lattice,
    )


def _merge_lattice_numerics(
    base: LatticeNumerics | None,
    updates: dict[str, object],
) -> LatticeNumerics | None:
    if base is not None:
        return replace(base, **cast(Any, updates))
    if not updates:
        return None
    missing = [
        field_name for field_name in ("max_events", "random_seed") if field_name not in updates
    ]
    if missing:
        raise HetkinCarError(
            "lattice runtime overrides require both max_events and random_seed "
            f"when the base problem does not already define lattice numerics; missing {missing}"
        )
    return LatticeNumerics(
        max_events=_coerce_int_value(
            updates["max_events"],
            source_path=Path("runtime.yaml"),
            section="solver.lattice.max_events",
        ),
        random_seed=_coerce_int_value(
            updates["random_seed"],
            source_path=Path("runtime.yaml"),
            section="solver.lattice.random_seed",
        ),
        sampling_interval=_coerce_int_value(
            updates.get("sampling_interval", 1),
            source_path=Path("runtime.yaml"),
            section="solver.lattice.sampling_interval",
        ),
        warmup_events=_coerce_int_value(
            updates.get("warmup_events", 0),
            source_path=Path("runtime.yaml"),
            section="solver.lattice.warmup_events",
        ),
        backend=_coerce_backend_value(updates.get("backend", "python_baseline")),
    )


__all__ = [
    "DEFAULT_RUNTIME_YAML_NAME",
    "HetkinCarError",
    "HetkinCarOverrides",
    "RuntimeOverrideLocation",
    "load_runtime_overrides",
    "load_runtime_yaml",
    "merge_problem_with_runtime_overrides",
    "resolve_runtime_override_path",
    "runtime_overrides_to_mapping",
    "write_runtime_yaml",
]
