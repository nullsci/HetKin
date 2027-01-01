#!/usr/bin/env python3
"""Strict JSON/YAML helpers for canonical schema payloads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from difflib import get_close_matches
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin, get_type_hints
import warnings

from .validation import (
    CURRENT_SCHEMA_VERSION,
    SchemaMigrationReport,
    SchemaValidationError,
    ValidationPolicy,
    ensure_integer,
    migrate_problem_payload,
    normalize_validation_policy,
)

if TYPE_CHECKING:
    from . import ProblemDefinition


_PROBLEM_NAMES = ("problem.json", "problem.yaml", "problem.yml")
_RUNTIME_ALIASES = {
    "pressure_bar": "total_pressure_bar",
    "gas_composition": "gas_mole_fractions",
}
_RUNTIME_CONDITION_KEYS = {
    "temperature_k",
    "total_pressure_bar",
    "potential_v",
    "ph",
    "gas_mole_fractions",
    "species_activities",
}


@dataclass(frozen=True, slots=True)
class CaseMigrationReport:
    """Audit record for one dual-read/single-write case migration."""

    source: str
    destination: str
    problem_file: str
    source_version: str
    target_version: str
    changed: bool
    field_mappings: tuple[dict[str, object], ...]
    copied_files: tuple[str, ...]
    preserved_output_files: tuple[str, ...]
    semantic_changes: tuple[dict[str, object], ...]
    warnings: tuple[str, ...]
    mapping_report: str
    semantic_diff_report: str

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


def load_problem_definition(
    data: Mapping[str, object],
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
    migrate: bool = True,
) -> ProblemDefinition:
    """Build a canonical ``ProblemDefinition`` from a plain mapping.

    Strict mode is the public default: unknown fields, lossy integer coercion,
    invalid scalar types, and unsupported schema versions are rejected.  Warn
    and permissive modes exist for explicit legacy/import workflows only.
    """

    from . import ProblemDefinition

    if not isinstance(data, Mapping):
        raise TypeError("canonical problem payload must be a mapping")
    normalized_policy = normalize_validation_policy(policy)
    raw_payload = dict(data)
    if migrate:
        raw_payload, _ = migrate_problem_payload(raw_payload)
    else:
        version = str(raw_payload.get("schema_version", CURRENT_SCHEMA_VERSION)).strip()
        if version != CURRENT_SCHEMA_VERSION:
            raise SchemaValidationError(
                f"canonical schema_version must be {CURRENT_SCHEMA_VERSION!r}; got {version!r}. "
                "Run `hetkin migrate` first."
            )
        raw_payload.setdefault("schema_version", CURRENT_SCHEMA_VERSION)
    return cast(
        "ProblemDefinition",
        _coerce_value(
            raw_payload,
            ProblemDefinition,
            policy=normalized_policy,
            path="problem",
        ),
    )


def load_problem_definition_json(
    path: str | Path,
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
    migrate: bool = True,
) -> ProblemDefinition:
    """Load one canonical problem definition from JSON."""

    return load_problem_definition(
        _load_mapping(path, expected_format="json"), policy=policy, migrate=migrate
    )


def load_problem_definition_yaml(
    path: str | Path,
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
    migrate: bool = True,
) -> ProblemDefinition:
    """Load one canonical problem definition from YAML."""

    return load_problem_definition(
        _load_mapping(path, expected_format="yaml"), policy=policy, migrate=migrate
    )


def load_problem_definition_path(
    path: str | Path,
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
    migrate: bool = True,
) -> ProblemDefinition:
    """Load one canonical problem definition from a JSON/YAML file."""

    return load_problem_definition(
        _load_mapping(path, expected_format="auto"), policy=policy, migrate=migrate
    )


def _prepare_problem_definition_migration(
    source: str | Path,
) -> tuple[ProblemDefinition, SchemaMigrationReport]:
    source_path = Path(source)
    payload = _load_mapping(source_path, expected_format="auto")
    migrated, report = migrate_problem_payload(payload)
    problem = load_problem_definition(migrated, policy=ValidationPolicy.STRICT, migrate=False)
    return problem, report


def migrate_problem_definition_path(
    source: str | Path,
    destination: str | Path,
    *,
    fmt: str | None = None,
) -> SchemaMigrationReport:
    """Migrate a canonical problem file and write the normalized payload."""

    problem, report = _prepare_problem_definition_migration(source)
    write_schema_payload(problem, destination, fmt=fmt)
    return report


def _case_paths_overlap(source_root: Path, destination_root: Path) -> bool:
    return (
        source_root == destination_root
        or source_root in destination_root.parents
        or destination_root in source_root.parents
    )


def migrate_case_directory(source: str | Path, destination: str | Path) -> CaseMigrationReport:
    """Copy and migrate a case directory with atomic, retry-safe publication."""

    source_root = Path(source).resolve()
    destination_root = Path(destination).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"case migration source is not a directory: {source_root}")
    if _case_paths_overlap(source_root, destination_root):
        raise ValueError(
            "case migration source and destination must be disjoint after path resolution: "
            f"{source_root} and {destination_root}"
        )
    if destination_root.exists():
        raise FileExistsError(
            f"case migration destination already exists; choose a new path: {destination_root}"
        )

    problem_candidates = [
        source_root / name for name in _PROBLEM_NAMES if (source_root / name).is_file()
    ]
    if len(problem_candidates) != 1:
        names = ", ".join(_PROBLEM_NAMES)
        raise ValueError(
            f"case directory must contain exactly one canonical problem file ({names}); "
            f"found {len(problem_candidates)}"
        )

    source_problem = problem_candidates[0]
    problem, problem_report = _prepare_problem_definition_migration(source_problem)
    source_tree_sha256 = _tree_digest(source_root)

    destination_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=f".{destination_root.name}.migration-",
            dir=destination_root.parent,
        )
    )
    published = False
    try:
        shutil.copytree(source_root, temporary_root, dirs_exist_ok=True)
        temporary_problem = temporary_root / source_problem.name
        write_schema_payload(problem, temporary_problem)

        field_mappings = _problem_field_mappings(problem_report)
        runtime_path = temporary_root / "runtime.yaml"
        if runtime_path.is_file():
            field_mappings.extend(_migrate_runtime_yaml(runtime_path))

        copied_files = tuple(
            sorted(
                path.relative_to(temporary_root).as_posix()
                for path in temporary_root.rglob("*")
                if path.is_file()
            )
        )
        preserved_outputs = tuple(
            relative
            for relative in copied_files
            if relative in {"result.json", "trajectory.json"}
            or relative.startswith("OUT/")
            or relative.startswith("artifacts/")
        )
        warnings_list = list(problem_report.warnings)
        if (temporary_root / "HETKINCAR").is_file():
            warnings_list.append(
                "legacy HETKINCAR was preserved byte-for-byte; runtime.yaml is the canonical "
                "v0.2 override surface"
            )

        mapping_report_path = temporary_root / "migration_report.json"
        semantic_diff_path = temporary_root / "semantic_diff.json"
        report = CaseMigrationReport(
            source=source_root.as_posix(),
            destination=destination_root.as_posix(),
            problem_file=source_problem.name,
            source_version=problem_report.source_version,
            target_version=problem_report.target_version,
            changed=problem_report.changed or bool(field_mappings),
            field_mappings=tuple(field_mappings),
            copied_files=copied_files,
            preserved_output_files=preserved_outputs,
            semantic_changes=(),
            warnings=tuple(warnings_list),
            mapping_report=mapping_report_path.name,
            semantic_diff_report=semantic_diff_path.name,
        )
        mapping_report_path.write_text(
            json.dumps(report.to_mapping(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        semantic_diff_path.write_text(
            json.dumps(
                {
                    "report_version": 1,
                    "source": source_root.as_posix(),
                    "destination": destination_root.as_posix(),
                    "scientific_values_invented": False,
                    "semantic_changes": [],
                    "field_mappings": field_mappings,
                    "preserved_output_files": list(preserved_outputs),
                    "source_tree_sha256": source_tree_sha256,
                    "note": (
                        "Canonical aliases were renamed and files were normalized. No scientific "
                        "value was synthesized; historical outputs were preserved unchanged."
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary_root.replace(destination_root)
        published = True
        return report
    finally:
        if not published:
            shutil.rmtree(temporary_root, ignore_errors=True)


def _problem_field_mappings(report: SchemaMigrationReport) -> list[dict[str, object]]:
    mappings: list[dict[str, object]] = []
    for step in report.steps:
        if step.startswith("rename ") and " -> " in step:
            old_path, new_path = step.removeprefix("rename ").split(" -> ", maxsplit=1)
            mappings.append(
                {
                    "kind": "rename",
                    "source_path": old_path,
                    "target_path": new_path,
                    "value_preserved": True,
                }
            )
        elif step == "set missing schema_version":
            mappings.append(
                {
                    "kind": "default_contract_marker",
                    "source_path": None,
                    "target_path": "schema_version",
                    "value": report.target_version,
                    "scientific_value": False,
                }
            )
        elif step.startswith("upgrade schema_version"):
            mappings.append(
                {
                    "kind": "version_upgrade",
                    "source_path": "schema_version",
                    "target_path": "schema_version",
                    "source_value": report.source_version,
                    "target_value": report.target_version,
                    "scientific_value": False,
                }
            )
    return mappings


def _migrate_runtime_yaml(path: Path) -> list[dict[str, object]]:
    import yaml  # type: ignore[import-untyped]

    raw_payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw_payload is None:
        raw_payload = {}
    if not isinstance(raw_payload, Mapping):
        raise TypeError(f"{path} must contain a mapping payload")
    payload = {str(key): value for key, value in raw_payload.items()}
    raw_conditions = payload.get("conditions")
    if raw_conditions is None:
        conditions: dict[str, object] = {}
    elif isinstance(raw_conditions, Mapping):
        conditions = {str(key): value for key, value in raw_conditions.items()}
    else:
        raise TypeError(f"{path} section 'conditions' must be a mapping")

    mappings: list[dict[str, object]] = []
    for old, new in _RUNTIME_ALIASES.items():
        if old in conditions:
            if new in conditions:
                raise ValueError(f"{path} contains both conditions.{old} and conditions.{new}")
            conditions[new] = conditions.pop(old)
            mappings.append(
                _rename_mapping(f"runtime.conditions.{old}", f"runtime.conditions.{new}")
            )
        if old in payload:
            if new in conditions:
                raise ValueError(f"{path} contains both top-level {old} and conditions.{new}")
            conditions[new] = payload.pop(old)
            mappings.append(_rename_mapping(f"runtime.{old}", f"runtime.conditions.{new}"))

    for key in tuple(payload):
        if key in _RUNTIME_CONDITION_KEYS:
            if key in conditions:
                raise ValueError(f"{path} contains both top-level {key} and conditions.{key}")
            conditions[key] = payload.pop(key)
            mappings.append(_rename_mapping(f"runtime.{key}", f"runtime.conditions.{key}"))
    if conditions:
        payload["conditions"] = conditions

    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    from hetkin.io.runtime_overrides import load_runtime_yaml

    load_runtime_yaml(path)
    return mappings


def _rename_mapping(source_path: str, target_path: str) -> dict[str, object]:
    return {
        "kind": "rename",
        "source_path": source_path,
        "target_path": target_path,
        "value_preserved": True,
    }


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dump_schema_payload(payload: object) -> object:
    """Convert schema dataclasses and enums into plain JSON/YAML-safe objects."""

    return _dump_value(payload)


def write_schema_payload(
    payload: object,
    path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Write one schema payload to JSON or YAML based on extension or ``fmt``."""

    output_path = Path(path)
    normalized_format = _normalize_format(output_path, explicit_format=fmt)
    plain_payload = dump_schema_payload(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if normalized_format == "json":
        output_path.write_text(
            json.dumps(plain_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return output_path

    if normalized_format == "yaml":
        import yaml

        output_path.write_text(
            yaml.safe_dump(plain_payload, sort_keys=False),
            encoding="utf-8",
        )
        return output_path

    raise ValueError(f"unsupported schema payload format: {normalized_format!r}")


def _load_mapping(path: str | Path, *, expected_format: str) -> dict[str, object]:
    payload_path = Path(path)
    text = payload_path.read_text(encoding="utf-8")
    resolved_format = _normalize_format(payload_path, explicit_format=expected_format)
    if resolved_format == "json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON schema payload at {payload_path}: {exc}") from exc
    elif resolved_format == "yaml":
        import yaml

        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML schema payload at {payload_path}: {exc}") from exc
    else:
        raise ValueError(f"unsupported schema payload format: {resolved_format!r}")
    if not isinstance(payload, dict):
        raise TypeError(f"schema payload at {payload_path} must be a mapping")
    return {str(key): value for key, value in payload.items()}


def _normalize_format(path: Path, *, explicit_format: str | None) -> str:
    if explicit_format is not None and explicit_format != "auto":
        normalized = explicit_format.strip().lower()
        if normalized in {"json", "yaml", "yml"}:
            return "yaml" if normalized == "yml" else normalized
        raise ValueError(f"unsupported explicit format: {explicit_format!r}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    raise ValueError(
        f"cannot infer payload format from path {path}; expected .json, .yaml, or .yml"
    )


def _coerce_value(
    raw: object,
    annotation: Any,
    *,
    policy: ValidationPolicy,
    path: str,
) -> Any:
    if annotation in {Any, object}:
        return raw

    origin = get_origin(annotation)
    if origin in {UnionType, Union}:
        return _coerce_union(raw, annotation, policy=policy, path=path)

    if annotation is NoneType:
        if raw is not None:
            raise TypeError(f"{path}: expected null, got {type(raw).__name__}")
        return None

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        if isinstance(raw, annotation):
            return raw
        try:
            return annotation(raw)
        except (TypeError, ValueError) as exc:
            choices = ", ".join(repr(item.value) for item in annotation)
            raise TypeError(f"{path}: expected one of {choices}; got {raw!r}") from exc

    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(raw, Mapping):
            raise TypeError(f"{path}: expected mapping, got {type(raw).__name__}")
        normalized_raw = {str(key): value for key, value in raw.items()}
        dataclass_fields = tuple(fields(annotation))
        known_names = {item.name for item in dataclass_fields}
        unknown = sorted(set(normalized_raw) - known_names)
        if unknown:
            _handle_unknown_fields(
                unknown,
                known=known_names,
                policy=policy,
                path=path,
            )
        type_hints = get_type_hints(annotation)
        kwargs: dict[str, object] = {}
        for item in dataclass_fields:
            field_annotation = type_hints.get(item.name, item.type)
            field_path = f"{path}.{item.name}"
            if item.name in normalized_raw:
                kwargs[item.name] = _coerce_value(
                    normalized_raw[item.name],
                    field_annotation,
                    policy=policy,
                    path=field_path,
                )
                continue
            if item.default is not MISSING or item.default_factory is not MISSING:
                continue
            raise TypeError(f"{field_path}: missing required field")
        try:
            return annotation(**kwargs)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, SchemaValidationError):
                raise
            raise TypeError(f"{path}: {exc}") from exc

    if origin is tuple:
        if not isinstance(raw, (list, tuple)):
            raise TypeError(f"{path}: expected sequence, got {type(raw).__name__}")
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(
                _coerce_value(item, args[0], policy=policy, path=f"{path}[{index}]")
                for index, item in enumerate(raw)
            )
        if len(raw) != len(args):
            raise TypeError(f"{path}: expected tuple length {len(args)}, got {len(raw)}")
        return tuple(
            _coerce_value(item, item_type, policy=policy, path=f"{path}[{index}]")
            for index, (item, item_type) in enumerate(zip(raw, args, strict=True))
        )

    if origin is list:
        if not isinstance(raw, (list, tuple)):
            raise TypeError(f"{path}: expected sequence, got {type(raw).__name__}")
        (item_type,) = get_args(annotation)
        return [
            _coerce_value(item, item_type, policy=policy, path=f"{path}[{index}]")
            for index, item in enumerate(raw)
        ]

    if origin is dict:
        if not isinstance(raw, Mapping):
            raise TypeError(f"{path}: expected mapping, got {type(raw).__name__}")
        key_type, value_type = get_args(annotation)
        return {
            _coerce_value(key, key_type, policy=policy, path=f"{path}.<key>"): _coerce_value(
                value,
                value_type,
                policy=policy,
                path=f"{path}.{key}",
            )
            for key, value in raw.items()
        }

    if origin is Literal:
        literal_values = get_args(annotation)
        if raw not in literal_values:
            raise TypeError(f"{path}: expected one of {literal_values!r}; got {raw!r}")
        return raw

    if annotation is bool:
        if isinstance(raw, bool):
            return raw
        if policy is not ValidationPolicy.STRICT and isinstance(raw, str):
            normalized = raw.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off"}:
                return False
        raise TypeError(f"{path}: expected boolean, got {raw!r}")

    if annotation is int:
        try:
            return ensure_integer(raw, field_name=path)
        except SchemaValidationError as exc:
            raise TypeError(str(exc)) from exc

    if annotation is float:
        if isinstance(raw, bool) or raw is None:
            raise TypeError(f"{path}: expected finite number, got {raw!r}")
        if not isinstance(raw, (int, float, str)):
            raise TypeError(f"{path}: expected finite number, got {type(raw).__name__}")
        try:
            numeric = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{path}: expected finite number, got {raw!r}") from exc
        if not math.isfinite(numeric):
            raise TypeError(f"{path}: expected finite number, got {raw!r}")
        return numeric

    if annotation is str:
        if isinstance(raw, str):
            return raw
        if policy is not ValidationPolicy.STRICT and raw is not None:
            return str(raw)
        raise TypeError(f"{path}: expected string, got {type(raw).__name__}")

    return raw


def _coerce_union(
    raw: object,
    annotation: Any,
    *,
    policy: ValidationPolicy,
    path: str,
) -> Any:
    errors: list[str] = []
    validation_errors: list[SchemaValidationError] = []
    for branch in get_args(annotation):
        try:
            return _coerce_value(raw, branch, policy=policy, path=path)
        except SchemaValidationError as exc:
            validation_errors.append(exc)
            errors.append(str(exc))
        except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as exc:
            errors.append(str(exc))
    if validation_errors:
        # Preserve the first branch's precise field-path/suggestion instead of
        # burying it inside a generic union conversion failure.
        raise validation_errors[0]
    joined = "; ".join(errors)
    raise TypeError(f"{path}: value {raw!r} did not match any allowed type: {joined}")


def _handle_unknown_fields(
    unknown: list[str],
    *,
    known: set[str],
    policy: ValidationPolicy,
    path: str,
) -> None:
    details: list[str] = []
    for name in unknown:
        matches = get_close_matches(name, known, n=1, cutoff=0.72)
        details.append(f"{name!r}" + (f" (did you mean {matches[0]!r}?)" if matches else ""))
    message = f"{path}: unknown field(s): " + ", ".join(details)
    if policy is ValidationPolicy.STRICT:
        raise SchemaValidationError(message)
    if policy is ValidationPolicy.WARN:
        warnings.warn(message + "; ignored by explicit warn policy", UserWarning, stacklevel=3)


def _dump_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {item.name: _dump_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _dump_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump_value(item) for item in value]
    return value


__all__ = [
    "dump_schema_payload",
    "load_problem_definition",
    "load_problem_definition_json",
    "load_problem_definition_path",
    "load_problem_definition_yaml",
    "migrate_problem_definition_path",
    "write_schema_payload",
]
