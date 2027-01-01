#!/usr/bin/env python3
"""KMC ensemble-summary contracts for bounded HetKin ML workflows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from .features import coerce_finite_float, coerce_integer, is_numeric_scalar
from .schema import ML_KMC_ENSEMBLE_SCHEMA_VERSION


def build_kmc_ensemble_row(
    case_id: str,
    replicates: Iterable[Mapping[str, object]],
    *,
    features: Mapping[str, object] | None = None,
    reference_status: str = "no-reference",
) -> dict[str, Any]:
    """Build one KMC ensemble-summary row from multiple stochastic replicates."""

    normalized = [_normalize_replicate(row) for row in replicates]
    if len(normalized) < 2:
        raise ValueError("KMC ensemble rows require at least two replicates")
    seed_manifest = [coerce_integer(row.get("seed"), default=-1) for row in normalized]
    if len(set(seed_manifest)) != len(seed_manifest):
        raise ValueError("KMC replicate seeds must be unique")
    targets, uncertainty = _ensemble_statistics(normalized)
    return {
        "kind": "hetkin_ml_kmc_ensemble_row",
        "schema_version": ML_KMC_ENSEMBLE_SCHEMA_VERSION,
        "contract": "kmc-ensemble-summary",
        "case_id": str(case_id),
        "status": "provisional",
        "reference_status": str(reference_status),
        "features": _numeric_mapping(features or {}),
        "replicate_count": len(normalized),
        "seed_manifest": seed_manifest,
        "replicates": normalized,
        "ensemble_targets": targets,
        "ensemble_uncertainty": uncertainty,
        "single_trajectory_truth": False,
        "boundary": (
            "KMC ML targets are ensemble summaries with replicate metadata, not a single "
            "stochastic trajectory truth."
        ),
    }


def build_kmc_ensemble_dataset(
    rows: Iterable[Mapping[str, object]],
    *,
    dataset_id: str = "kmc_ensemble_dataset_v1",
) -> dict[str, Any]:
    """Build a small JSON dataset payload for KMC ensemble-summary fixtures."""

    normalized_rows = [dict(row) for row in rows]
    replicate_counts: list[int] = []
    for row in normalized_rows:
        value = row.get("replicate_count")
        if isinstance(value, int) and not isinstance(value, bool):
            replicate_counts.append(value)
    return {
        "kind": "hetkin_ml_kmc_ensemble_dataset",
        "schema_version": ML_KMC_ENSEMBLE_SCHEMA_VERSION,
        "dataset_id": str(dataset_id),
        "status": "provisional",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": len(normalized_rows),
        "min_replicates": min(replicate_counts) if replicate_counts else 0,
        "target_family": "kmc_ensemble_summary",
        "single_trajectory_truth_allowed": False,
        "rows": normalized_rows,
        "boundary": "Toy/provisional fixture for KMC ensemble-summary validators.",
    }


def build_kmc_ensemble_dataset_summary(rows: Iterable[Mapping[str, object]]) -> dict[str, Any]:
    """Build only the summary portion for a KMC ensemble dataset."""

    dataset = build_kmc_ensemble_dataset(rows)
    return {key: value for key, value in dataset.items() if key != "rows"}


def load_kmc_ensemble_dataset(path: str | Path) -> dict[str, Any]:
    """Load a KMC ensemble dataset directory, JSON payload, or JSONL rows."""

    source = Path(path)
    dataset_path = source / "dataset.json" if source.is_dir() else source
    if dataset_path.suffix.lower() == ".jsonl":
        rows = []
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise TypeError(f"{dataset_path} must contain JSON object rows")
                rows.append(payload)
        return build_kmc_ensemble_dataset(rows)
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{dataset_path} must contain a JSON object")
    return payload


def load_kmc_ensemble_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load KMC ensemble rows from a dataset payload."""

    payload = load_kmc_ensemble_dataset(path)
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise TypeError(f"{path} must contain rows")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def validate_kmc_ensemble_dataset(payload: Mapping[str, object]) -> dict[str, Any]:
    """Validate one KMC ensemble-summary dataset payload."""

    issues = find_kmc_ensemble_dataset_issues(payload)
    return {
        "kind": "hetkin_ml_kmc_ensemble_dataset_validation_report",
        "status": "passed" if not issues else "failed",
        "issues": issues,
    }


def find_kmc_ensemble_dataset_issues(payload: Mapping[str, object]) -> list[str]:
    """Return contract issues for one KMC ensemble-summary dataset."""

    issues: list[str] = []
    if payload.get("kind") != "hetkin_ml_kmc_ensemble_dataset":
        issues.append("kind must be hetkin_ml_kmc_ensemble_dataset")
    if payload.get("schema_version") != ML_KMC_ENSEMBLE_SCHEMA_VERSION:
        issues.append(f"schema_version must be {ML_KMC_ENSEMBLE_SCHEMA_VERSION}")
    if payload.get("status") != "provisional":
        issues.append("status must be provisional")
    if payload.get("single_trajectory_truth_allowed") is not False:
        issues.append("single_trajectory_truth_allowed must be false")
    if "production" in str(payload.get("boundary", "")).lower():
        issues.append("boundary must not make production claims")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        issues.append("rows must be a non-empty list")
        return issues
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            issues.append(f"rows[{index}] must be an object")
            continue
        issues.extend(_row_issues(index, row))
    return issues


def _normalize_replicate(row: Mapping[str, object]) -> dict[str, Any]:
    seed = row.get("seed", row.get("random_seed"))
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("replicate seed must be an integer")
    event_counts = row.get("event_counts")
    coverages_final = row.get("coverages_final", row.get("coverages"))
    if not isinstance(event_counts, Mapping):
        raise ValueError("replicate event_counts must be an object")
    if not isinstance(coverages_final, Mapping):
        raise ValueError("replicate coverages_final must be an object")
    return {
        "seed": int(seed),
        "duration_s": _optional_float(row.get("duration_s"), default=1.0),
        "event_counts": {
            str(key): int(value)
            for key, value in event_counts.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        },
        "coverages_final": _numeric_mapping(coverages_final),
    }


def _ensemble_statistics(
    replicates: Sequence[Mapping[str, object]],
) -> tuple[dict[str, float], dict[str, float]]:
    event_names: set[str] = set()
    coverage_names: set[str] = set()
    for replicate in replicates:
        event_counts = replicate.get("event_counts")
        if isinstance(event_counts, Mapping):
            event_names.update(str(name) for name in event_counts)
        coverages = replicate.get("coverages_final")
        if isinstance(coverages, Mapping):
            coverage_names.update(str(name) for name in coverages)
    targets: dict[str, float] = {}
    uncertainty: dict[str, float] = {}
    for name in sorted(event_names):
        values = []
        for replicate in replicates:
            event_counts = replicate.get("event_counts")
            raw_value = event_counts.get(name, 0.0) if isinstance(event_counts, Mapping) else 0.0
            values.append(coerce_finite_float(raw_value, default=0.0))
        targets[f"event_counts.{name}.mean"] = _mean(values)
        uncertainty[f"event_counts.{name}.std"] = _std(values)
    for name in sorted(coverage_names):
        values = []
        for replicate in replicates:
            coverages = replicate.get("coverages_final")
            raw_value = coverages.get(name, 0.0) if isinstance(coverages, Mapping) else 0.0
            values.append(coerce_finite_float(raw_value, default=0.0))
        targets[f"coverages_final.{name}.mean"] = _mean(values)
        uncertainty[f"coverages_final.{name}.std"] = _std(values)
    return targets, uncertainty


def _row_issues(index: int, row: Mapping[str, object]) -> list[str]:
    issues: list[str] = []
    if row.get("kind") != "hetkin_ml_kmc_ensemble_row":
        issues.append(f"rows[{index}].kind must be hetkin_ml_kmc_ensemble_row")
    if row.get("schema_version") != ML_KMC_ENSEMBLE_SCHEMA_VERSION:
        issues.append(f"rows[{index}].schema_version must be {ML_KMC_ENSEMBLE_SCHEMA_VERSION}")
    if row.get("single_trajectory_truth") is not False:
        issues.append(f"rows[{index}].single_trajectory_truth must be false")
    replicate_count = row.get("replicate_count")
    seeds = row.get("seed_manifest")
    if not isinstance(replicate_count, int) or replicate_count < 2:
        issues.append(f"rows[{index}].replicate_count must be >= 2")
    if (
        not isinstance(seeds, list)
        or len(seeds) != replicate_count
        or len(set(seeds)) != len(seeds)
    ):
        issues.append(f"rows[{index}].seed_manifest must contain unique seeds per replicate")
    ensemble_targets = row.get("ensemble_targets")
    if not isinstance(ensemble_targets, Mapping) or not ensemble_targets:
        issues.append(f"rows[{index}].ensemble_targets must be a non-empty object")
    ensemble_uncertainty = row.get("ensemble_uncertainty")
    if not isinstance(ensemble_uncertainty, Mapping) or not ensemble_uncertainty:
        issues.append(f"rows[{index}].ensemble_uncertainty must be a non-empty object")
    if row.get("status") != "provisional":
        issues.append(f"rows[{index}].status must be provisional")
    if "ensemble" not in str(row.get("boundary", "")).lower():
        issues.append(f"rows[{index}].boundary must state ensemble scope")
    return issues


def _numeric_mapping(value: Mapping[str, object]) -> dict[str, float]:
    return {str(key): float(item) for key, item in value.items() if is_numeric_scalar(item)}


def _optional_float(value: object, *, default: float) -> float:
    return coerce_finite_float(value, default=default)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return float(math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)))


__all__ = [
    "build_kmc_ensemble_dataset",
    "build_kmc_ensemble_dataset_summary",
    "build_kmc_ensemble_row",
    "find_kmc_ensemble_dataset_issues",
    "load_kmc_ensemble_dataset",
    "load_kmc_ensemble_rows",
    "validate_kmc_ensemble_dataset",
]
