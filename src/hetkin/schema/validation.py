#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Validation helpers for canonical schema objects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
import math
import os
import warnings

from hetkin.core.errors import HetKinError
from hetkin.core.versions import CURRENT_SCHEMA_VERSION


class SchemaValidationError(HetKinError, ValueError):
    """Raised when a canonical schema object is internally inconsistent.

    Rooted in :class:`~hetkin.core.errors.HetKinError` (single domain
    base) while remaining a ``ValueError`` for backward compatibility with
    existing except clauses.
    """


SUPPORTED_INPUT_SCHEMA_VERSIONS = ("0.1", CURRENT_SCHEMA_VERSION)


def ensure_current_schema_version(value: object) -> str:
    """Require the exact current schema version for constructed typed objects."""

    if not isinstance(value, str):
        raise SchemaValidationError(
            f"schema_version must be a string equal to {CURRENT_SCHEMA_VERSION!r}; got {value!r}"
        )
    normalized = value.strip()
    if normalized != CURRENT_SCHEMA_VERSION:
        raise SchemaValidationError(
            f"typed ProblemDefinition schema_version must be {CURRENT_SCHEMA_VERSION!r}; "
            f"got {normalized!r}. Run `hetkin migrate` for legacy payloads."
        )
    return normalized


class SchemaMigrationError(ValueError):
    """Raised when a canonical payload cannot be migrated safely."""


@dataclass(frozen=True, slots=True)
class SchemaMigrationReport:
    """Machine-readable summary of one canonical problem migration."""

    source_version: str
    target_version: str
    steps: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return self.source_version != self.target_version or bool(self.steps)


def migrate_problem_payload(
    payload: Mapping[str, object],
    *,
    target_version: str = CURRENT_SCHEMA_VERSION,
) -> tuple[dict[str, object], SchemaMigrationReport]:
    """Migrate a canonical problem mapping without inventing scientific values."""

    if target_version != CURRENT_SCHEMA_VERSION:
        raise SchemaMigrationError(
            f"unsupported migration target {target_version!r}; "
            f"current schema version is {CURRENT_SCHEMA_VERSION!r}"
        )
    migrated = deepcopy(dict(payload))
    raw_version = migrated.get("schema_version")
    if raw_version is not None and not isinstance(raw_version, str):
        raise SchemaMigrationError(
            "canonical schema_version must be a string such as "
            f"{CURRENT_SCHEMA_VERSION!r}; got {raw_version!r}"
        )
    source_version = CURRENT_SCHEMA_VERSION if raw_version is None else raw_version.strip()
    if raw_version is not None and not source_version:
        raise SchemaMigrationError("canonical schema_version must not be empty")
    report_warnings: list[str] = []
    steps: list[str] = []
    if raw_version is None:
        report_warnings.append(
            f"unversioned canonical payload was interpreted as schema {CURRENT_SCHEMA_VERSION}"
        )
        migrated["schema_version"] = CURRENT_SCHEMA_VERSION
        steps.append("set missing schema_version")
        source_version = CURRENT_SCHEMA_VERSION
    if source_version not in SUPPORTED_INPUT_SCHEMA_VERSIONS:
        supported = ", ".join(SUPPORTED_INPUT_SCHEMA_VERSIONS)
        raise SchemaMigrationError(
            f"unsupported canonical schema_version {source_version!r}; supported inputs: {supported}"
        )
    if source_version == "0.1":
        migrated.setdefault("physics_policy", "warn")
        conditions_payload = migrated.get("conditions")
        if isinstance(conditions_payload, dict):
            _rename_migrated_key(
                conditions_payload,
                old="pressure_bar",
                new="total_pressure_bar",
                path="conditions",
                steps=steps,
            )
            _rename_migrated_key(
                conditions_payload,
                old="gas_composition",
                new="gas_mole_fractions",
                path="conditions",
                steps=steps,
            )
        migrated["schema_version"] = CURRENT_SCHEMA_VERSION
        steps.append("upgrade schema_version 0.1 -> 0.2")
    else:
        migrated.setdefault("physics_policy", "strict")
    return migrated, SchemaMigrationReport(
        source_version=source_version,
        target_version=CURRENT_SCHEMA_VERSION,
        steps=tuple(steps),
        warnings=tuple(report_warnings),
    )


def _rename_migrated_key(
    mapping: dict[str, object],
    *,
    old: str,
    new: str,
    path: str,
    steps: list[str],
) -> None:
    if old not in mapping:
        return
    if new in mapping:
        raise SchemaMigrationError(
            f"cannot migrate {path}: both legacy field {old!r} and canonical field {new!r} exist"
        )
    mapping[new] = mapping.pop(old)
    steps.append(f"rename {path}.{old} -> {path}.{new}")


class ValidationPolicy(str, Enum):
    """How recoverable input or physics losses are handled."""

    STRICT = "strict"
    WARN = "warn"
    PERMISSIVE = "permissive"


def normalize_validation_policy(value: ValidationPolicy | str) -> ValidationPolicy:
    if isinstance(value, ValidationPolicy):
        return value
    try:
        return ValidationPolicy(str(value).strip().lower())
    except ValueError as exc:
        choices = ", ".join(item.value for item in ValidationPolicy)
        raise SchemaValidationError(
            f"validation policy must be one of {choices}; got {value!r}"
        ) from exc


def ensure_integer(value: object, *, field_name: str) -> int:
    """Return an integer without silently truncating fractional or boolean values."""

    if isinstance(value, bool):
        raise SchemaValidationError(f"{field_name} must be an integer, not a boolean")
    if isinstance(value, int):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as exc:  # defensive for int subclasses
            raise SchemaValidationError(f"{field_name} must be an integer") from exc
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise SchemaValidationError(f"{field_name} must be an integer; got {value!r}")
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SchemaValidationError(f"{field_name} must be an integer; got {value!r}") from exc
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise SchemaValidationError(f"{field_name} must be an integer")
        try:
            numeric = float(normalized)
        except ValueError as exc:
            raise SchemaValidationError(f"{field_name} must be an integer; got {value!r}") from exc
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise SchemaValidationError(f"{field_name} must be an integer; got {value!r}")
        try:
            return int(numeric)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SchemaValidationError(f"{field_name} must be an integer; got {value!r}") from exc
    raise SchemaValidationError(f"{field_name} must be an integer; got {type(value).__name__}")


def ensure_non_empty_name(kind: str, value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise SchemaValidationError(f"{kind} name must be non-empty")
    return normalized


def ensure_unique_names(kind: str, names: Iterable[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for raw_name in names:
        name = ensure_non_empty_name(kind, raw_name)
        normalized.append(name)
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates))
        raise SchemaValidationError(f"duplicate {kind} names: {duplicate_list}")
    return tuple(normalized)


def copy_mapping_str_float(
    mapping: Mapping[str, float] | None,
    *,
    field_name: str,
) -> dict[str, float]:
    if mapping is None:
        return {}
    copied: dict[str, float] = {}
    for raw_key, raw_value in mapping.items():
        key = ensure_non_empty_name(field_name, str(raw_key))
        try:
            copied[key] = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SchemaValidationError(
                f"{field_name}[{key}] must be a finite numeric value"
            ) from exc
        if not math.isfinite(copied[key]):
            raise SchemaValidationError(f"{field_name}[{key}] must be finite")
    return copied


def copy_mapping_str_int(
    mapping: Mapping[str, int] | None,
    *,
    field_name: str,
) -> dict[str, int]:
    if mapping is None:
        return {}
    copied: dict[str, int] = {}
    for raw_key, raw_value in mapping.items():
        key = ensure_non_empty_name(field_name, str(raw_key))
        copied[key] = ensure_integer(raw_value, field_name=f"{field_name}[{key}]")
    return copied


def copy_string_mapping(
    mapping: Mapping[str, str] | None,
    *,
    field_name: str,
) -> dict[str, str]:
    if mapping is None:
        return {}
    copied: dict[str, str] = {}
    for raw_key, raw_value in mapping.items():
        key = ensure_non_empty_name(field_name, str(raw_key))
        copied[key] = str(raw_value)
    return copied


def copy_metadata(
    mapping: Mapping[str, object] | None,
    *,
    field_name: str,
) -> dict[str, object]:
    if mapping is None:
        return {}
    copied: dict[str, object] = {}
    for raw_key, raw_value in mapping.items():
        key = ensure_non_empty_name(field_name, str(raw_key))
        copied[key] = raw_value
    return copied


def ensure_known_refs(
    kind: str,
    references: Iterable[str],
    known: Iterable[str],
) -> tuple[str, ...]:
    known_set = set(known)
    normalized: list[str] = []
    unknown: list[str] = []
    for reference in references:
        normalized_reference = ensure_non_empty_name(kind, reference)
        normalized.append(normalized_reference)
        if normalized_reference not in known_set:
            unknown.append(normalized_reference)
    if unknown:
        missing = ", ".join(sorted(set(unknown)))
        raise SchemaValidationError(f"unknown {kind} references: {missing}")
    return tuple(normalized)


def ensure_finite(value: object, *, field_name: str) -> float:
    """Return a finite float with a field-aware validation error."""

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SchemaValidationError(f"{field_name} must be a finite numeric value")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SchemaValidationError(f"{field_name} must be a finite numeric value") from exc
    if not math.isfinite(numeric):
        raise SchemaValidationError(f"{field_name} must be finite")
    return numeric


def ensure_positive(value: float, *, field_name: str) -> float:
    numeric = ensure_finite(value, field_name=field_name)
    if numeric <= 0.0:
        raise SchemaValidationError(f"{field_name} must be > 0")
    return numeric


def ensure_non_negative(value: float, *, field_name: str) -> float:
    numeric = ensure_finite(value, field_name=field_name)
    if numeric < 0.0:
        raise SchemaValidationError(f"{field_name} must be >= 0")
    return numeric


def ensure_closed_interval(
    value: float,
    *,
    field_name: str,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    numeric = ensure_finite(value, field_name=field_name)
    if numeric < lower or numeric > upper:
        raise SchemaValidationError(f"{field_name} must be between {lower} and {upper}")
    return numeric


def ensure_fraction_mapping(
    mapping: Mapping[str, float] | None,
    *,
    field_name: str,
    require_sum_to_one: bool,
    tolerance: float = 1.0e-8,
) -> dict[str, float]:
    copied = copy_mapping_str_float(mapping, field_name=field_name)
    total = 0.0
    for key, value in copied.items():
        copied[key] = ensure_non_negative(value, field_name=f"{field_name}[{key}]")
        total += copied[key]
    if require_sum_to_one and copied and total > 1.0 + tolerance:
        raise SchemaValidationError(f"{field_name} must not exceed a total of 1.0; got {total:.8f}")
    return copied


_STRICT_KINETICS_ENV = "HETKIN_STRICT_KINETICS"


def missing_kinetics_message(reaction_name: str) -> str:
    """Warning text for a reaction that will fail canonical compile validation."""
    return (
        f"reaction {reaction_name!r} has no kinetics entry; "
        "canonical compilation requires explicit kinetics"
    )


def ensure_kinetics_complete(
    reaction_names: Iterable[str],
    kinetics_reactions: Iterable[str],
    *,
    strict: bool | None = None,
) -> tuple[str, ...]:
    """Reject reactions lacking kinetics unless compatibility mode is explicit.

    New canonical inputs are strict by default.  ``strict=False`` is retained
    only for legacy migration/import workflows and emits one warning per
    fallback so degraded physics is never silent.
    """
    kinetics_names = set(kinetics_reactions)
    missing = tuple(name for name in reaction_names if name not in kinetics_names)
    if not missing:
        return missing
    if _strict_kinetics_enabled(strict):
        raise SchemaValidationError(
            "reactions missing kinetics entries: " + ", ".join(sorted(missing))
        )
    for name in missing:
        warnings.warn(missing_kinetics_message(name), UserWarning, stacklevel=2)
    return missing


def _strict_kinetics_enabled(strict: bool | None) -> bool:
    if strict is not None:
        return strict
    value = os.environ.get(_STRICT_KINETICS_ENV)
    if value is None:
        return True
    return value.strip().lower() not in {"", "0", "false", "no", "off"}
