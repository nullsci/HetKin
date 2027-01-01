#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Build reproducible ML datasets from HetKin batch result artifacts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from .artifacts import write_dataset_summary_figures
from .features import (
    DATASET_ROW_CONTRACTS,
    DEFAULT_TARGET_PREFIXES,
    NON_FEATURE_RECORD_FIELDS,
    infer_dataset_contract,
    infer_feature_names,
    infer_target_names,
    is_numeric_scalar,
    is_target_name,
    numeric_sequence_values,
)
from .schema import ML_DATASET_SCHEMA_VERSION
from .split import SUPPORTED_SPLIT_STRATEGIES, split_case_ids


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    """Paths and summary for one dataset build."""

    output_dir: Path
    dataset_path: Path
    schema_path: Path
    summary_path: Path
    dataset_card_path: Path
    split_paths: dict[str, Path]
    dataset_hash: str
    row_count: int
    parquet_path: Path | None = None
    figure_paths: dict[str, Path] | None = None


def build_dataset_from_batch(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    target_prefixes: tuple[str, ...] = DEFAULT_TARGET_PREFIXES,
    include_failed: bool = True,
    split_strategy: str = "random",
    seed: int = 0,
) -> DatasetBuildResult:
    """Build an ML dataset directory from ``batch.results.jsonl`` or batch status files."""

    source = Path(source_path)
    output = Path(output_dir)
    raw_records = _load_source_records(source)
    excluded_cases = _excluded_cases(raw_records, include_failed=include_failed)
    rows = _build_dataset_rows(
        raw_records,
        target_prefixes=target_prefixes,
        include_failed=include_failed,
    )
    feature_names = infer_feature_names([row["features"] for row in rows])
    target_names = _infer_dataset_target_names(rows)
    vector_target_names = _infer_dataset_vector_target_names(rows)
    for row in rows:
        row["features"] = {
            name: float(row["features"][name])
            for name in feature_names
            if name in row["features"] and is_numeric_scalar(row["features"][name])
        }
        row["targets"] = {
            name: float(row["targets"][name])
            for name in target_names
            if name in row["targets"] and is_numeric_scalar(row["targets"][name])
        }
        row["vector_targets"] = {
            name: list(row["vector_targets"][name])
            for name in vector_target_names
            if name in row["vector_targets"]
        }
        for metadata_name in (
            "surface_id",
            "mechanism_id",
            "descriptor_region",
            "temperature_k",
            "generated_at",
        ):
            if metadata_name in row:
                continue
            if metadata_name in row["features"]:
                row[metadata_name] = row["features"][metadata_name]
        row["row_hash"] = _row_hash(row)

    output.mkdir(parents=True, exist_ok=True)
    dataset_path = output / "dataset.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    dataset_hash = _sha256_path(dataset_path)
    parquet_path, parquet_warning = _write_dataset_parquet(rows, output)
    split_payload = split_case_ids(
        rows,
        strategy=split_strategy,
        seed=seed,
    )
    split_paths = _write_split_payload(split_payload, output / "splits")
    figure_paths = write_dataset_summary_figures(
        rows,
        output / "figures",
        target_names=target_names,
        feature_names=feature_names,
        split_payload=split_payload,
    )

    summary = _build_dataset_summary(
        rows,
        source_path=source,
        output_dir=output,
        feature_names=feature_names,
        target_names=target_names,
        vector_target_names=vector_target_names,
        dataset_hash=dataset_hash,
        split_strategy=split_strategy,
        split_payload=split_payload,
        parquet_path=parquet_path,
        figure_paths=figure_paths,
        excluded_cases=excluded_cases,
        extra_warnings=([parquet_warning] if parquet_warning else []),
    )
    schema = _build_dataset_schema(
        rows,
        feature_names=feature_names,
        target_names=target_names,
        vector_target_names=vector_target_names,
        dataset_hash=dataset_hash,
        split_payload=split_payload,
        excluded_cases=excluded_cases,
    )
    schema_path = output / "dataset.schema.json"
    summary_path = output / "dataset.summary.json"
    dataset_card_path = output / "dataset_card.md"
    schema_path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    dataset_card_path.write_text(_render_dataset_card(summary), encoding="utf-8")
    return DatasetBuildResult(
        output_dir=output,
        dataset_path=dataset_path,
        schema_path=schema_path,
        summary_path=summary_path,
        dataset_card_path=dataset_card_path,
        split_paths=split_paths,
        dataset_hash=dataset_hash,
        row_count=len(rows),
        parquet_path=parquet_path,
        figure_paths=figure_paths,
    )


def load_dataset(dataset_dir_or_file: str | Path) -> list[dict[str, Any]]:
    """Load a HetKin ML ``dataset.jsonl`` file or dataset directory."""

    path = Path(dataset_dir_or_file)
    dataset_path = path / "dataset.jsonl" if path.is_dir() else path
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise TypeError(f"dataset row in {dataset_path} must be a mapping")
            rows.append(payload)
    return rows


def summarize_dataset(dataset_dir_or_file: str | Path) -> dict[str, Any]:
    """Return a deterministic summary for one dataset directory or JSONL file."""

    path = Path(dataset_dir_or_file)
    summary_path = path / "dataset.summary.json" if path.is_dir() else None
    if summary_path is not None and summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
    rows = load_dataset(path)
    feature_names = infer_feature_names([row.get("features", {}) for row in rows])
    target_names = _infer_dataset_target_names(rows)
    vector_target_names = _infer_dataset_vector_target_names(rows)
    dataset_path = path / "dataset.jsonl" if path.is_dir() else path
    return _build_dataset_summary(
        rows,
        source_path=dataset_path,
        output_dir=path if path.is_dir() else path.parent,
        feature_names=feature_names,
        target_names=target_names,
        vector_target_names=vector_target_names,
        dataset_hash=_sha256_path(dataset_path),
        split_strategy="unknown",
        split_payload={},
        parquet_path=None,
        figure_paths={},
        excluded_cases=[],
    )


def write_dataset_splits(
    dataset_dir_or_file: str | Path,
    *,
    strategy: str,
    seed: int = 0,
    output_dir: str | Path | None = None,
    holdout_value: str | None = None,
) -> dict[str, Path]:
    """Write deterministic split files for an existing dataset."""

    rows = load_dataset(dataset_dir_or_file)
    split_payload = split_case_ids(
        rows,
        strategy=strategy,
        seed=seed,
        holdout_value=holdout_value,
    )
    base = Path(dataset_dir_or_file)
    split_root = (
        Path(output_dir) if output_dir is not None else (base if base.is_dir() else base.parent)
    )
    paths = _write_split_payload(split_payload, split_root / "splits")
    _refresh_summary_split_fields(base, split_payload, paths["manifest"])
    return paths


def append_dataset_rows_from_runs(
    dataset_dir_or_file: str | Path,
    run_records: Iterable[Mapping[str, object]],
    *,
    target_prefixes: tuple[str, ...] = DEFAULT_TARGET_PREFIXES,
    include_failed: bool = False,
) -> list[dict[str, Any]]:
    """Return dataset rows with canonical physical run records appended.

    This pure helper does not write files and intentionally accepts only run-like records.
    Active-learning plans can use it after selected cases are rerun through HetKin physics;
    ML-only predictions should not be appended as supervised rows.
    """

    existing_rows = load_dataset(dataset_dir_or_file)
    new_rows = _build_dataset_rows(
        list(run_records),
        target_prefixes=target_prefixes,
        include_failed=include_failed,
    )
    seen_case_ids = {str(row.get("case_id")) for row in existing_rows}
    appended: list[dict[str, Any]] = []
    for row in new_rows:
        case_id = str(row.get("case_id"))
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate case_id cannot be appended: {case_id}")
        row["row_hash"] = _row_hash(row)
        appended.append(row)
        seen_case_ids.add(case_id)
    return [*existing_rows, *appended]


def _load_source_records(source: Path) -> list[dict[str, object]]:
    if source.is_dir():
        results_jsonl = source / "batch.results.jsonl"
        if results_jsonl.is_file():
            return _load_jsonl_records(results_jsonl)
        from hetkin.execution import build_batch_result_records, load_batch_status

        status = load_batch_status(source)
        return build_batch_result_records(status)
    if source.name == "batch.results.jsonl" or source.suffix == ".jsonl":
        return _load_jsonl_records(source)
    from hetkin.execution import build_batch_result_records, load_batch_status

    status = load_batch_status(source)
    return build_batch_result_records(status)


def _load_jsonl_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError(f"record in {path} must be a mapping")
        records.append(payload)
    return records


def _build_dataset_rows(
    records: Sequence[Mapping[str, object]],
    *,
    target_prefixes: tuple[str, ...],
    include_failed: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        status = str(record.get("status", "unknown"))
        if not include_failed and status not in {"passed", "succeeded"}:
            continue
        flattened = _flatten_known_record_mappings(record)
        targets: dict[str, float] = {}
        vector_targets: dict[str, list[float]] = {}
        target_keys: set[str] = set()
        for key, value in flattened.items():
            key_text = str(key)
            if not _target_requested(key_text, target_prefixes):
                continue
            if is_numeric_scalar(value):
                targets[key_text] = float(value)
                target_keys.add(key_text)
                continue
            vector_values = numeric_sequence_values(value)
            if vector_values is not None:
                vector_targets[key_text] = vector_values
                target_keys.add(key_text)
        features = {
            str(key): float(value)
            for key, value in flattened.items()
            if is_numeric_scalar(value)
            and str(key) not in target_keys
            and not is_target_name(str(key))
            and str(key) not in _NON_FEATURE_FIELDS
        }
        contract = infer_dataset_contract(
            record,
            target_names=targets,
            vector_target_names=vector_targets,
        )
        case_id = str(record.get("case_id", f"case_{index:04d}"))
        row: dict[str, Any] = {
            "kind": "hetkin_ml_dataset_row",
            "schema_version": ML_DATASET_SCHEMA_VERSION,
            "contract": contract,
            "case_id": case_id,
            "features": features,
            "targets": targets,
            "vector_targets": vector_targets,
            "source_status": status,
            "execution_status": record.get("execution_status"),
            "reference_status": record.get("reference_status", "no-reference"),
            "provenance": {
                "batch_id": record.get("batch_id"),
                "summary_path": record.get("summary_path"),
                "result_path": record.get("result_path"),
                "failure_payload_path": record.get("failure_payload_path"),
            },
        }
        row.update(_contract_payload(record, contract))
        for metadata_name in (
            "surface_id",
            "mechanism_id",
            "descriptor_region",
            "generated_at",
        ):
            value = _metadata_string(record, metadata_name)
            if value is not None:
                row[metadata_name] = value
        temperature_value = record.get("temperature_k")
        if is_numeric_scalar(temperature_value):
            row["temperature_k"] = float(temperature_value)
        rows.append(row)
    return rows


def _infer_dataset_target_names(rows: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    target_mappings: list[Mapping[str, object]] = []
    for row in rows:
        targets = row.get("targets")
        if isinstance(targets, Mapping):
            target_mappings.append(targets)
    inferred = infer_target_names(target_mappings)
    if inferred:
        return inferred
    names: set[str] = set()
    for targets in target_mappings:
        assert isinstance(targets, Mapping)
        names.update(str(key) for key, value in targets.items() if is_numeric_scalar(value))
    return tuple(sorted(names))


def _infer_dataset_vector_target_names(rows: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    names: set[str] = set()
    for row in rows:
        vector_targets = row.get("vector_targets", {})
        if not isinstance(vector_targets, Mapping):
            continue
        for key, value in vector_targets.items():
            if numeric_sequence_values(value) is not None:
                names.add(str(key))
    return tuple(sorted(names))


def _flatten_known_record_mappings(record: Mapping[str, object]) -> dict[str, object]:
    flattened = dict(record)
    for field_name in (
        "gas_mole_fractions",
        "descriptors",
        "initial_coverages",
        "surface_coverages",
        "net_rates",
        "turnover_frequencies",
        "selectivity",
        "product_selectivity",
        "event_counts",
        "rate_constants",
        "barriers",
        "prefactors",
    ):
        value = record.get(field_name)
        if not isinstance(value, Mapping):
            continue
        for nested_key, nested_value in value.items():
            flattened[f"{field_name}.{nested_key}"] = nested_value
    return flattened


def _excluded_cases(records: Sequence[Mapping[str, object]], *, include_failed: bool) -> list[str]:
    if include_failed:
        return []
    excluded: list[str] = []
    for index, record in enumerate(records):
        status = str(record.get("status", "unknown"))
        if status not in {"passed", "succeeded"}:
            excluded.append(str(record.get("case_id", f"case_{index:04d}")))
    return excluded


def _contract_payload(record: Mapping[str, object], contract: str) -> dict[str, Any]:
    if contract == "trajectory":
        return _trajectory_payload(record)
    if contract == "reaction-parameter":
        return _reaction_parameter_payload(record)
    return {}


def _trajectory_payload(record: Mapping[str, object]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field_name in (
        "trajectory_id",
        "event",
        "lattice_shape",
    ):
        value = record.get(field_name)
        if value is not None:
            payload[field_name] = value
    for field_name in (
        "step",
        "time_s",
        "random_seed",
        "sampling_interval",
    ):
        value = record.get(field_name)
        if is_numeric_scalar(value):
            payload[field_name] = float(value)
    for field_name in ("coverages", "event_counts"):
        value = record.get(field_name)
        if isinstance(value, Mapping):
            payload[field_name] = dict(value)
    return payload


def _reaction_parameter_payload(record: Mapping[str, object]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field_name in (
        "reaction_id",
        "reaction_smiles_or_stoich",
        "site_type",
        "source",
        "reference_level",
    ):
        value = record.get(field_name)
        if value is not None:
            payload[field_name] = value
    for field_name in (
        "surface_descriptor",
        "barrier_ev",
        "prefactor",
        "reverse_barrier_ev",
        "delta_g_ev",
        "uncertainty",
    ):
        value = record.get(field_name)
        if is_numeric_scalar(value):
            payload[field_name] = float(value)
        elif value is not None:
            payload[field_name] = value
    return payload


def _build_dataset_schema(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    vector_target_names: tuple[str, ...],
    dataset_hash: str,
    split_payload: Mapping[str, object],
    excluded_cases: list[str],
) -> dict[str, Any]:
    return {
        "kind": "hetkin_ml_dataset_schema",
        "schema_version": ML_DATASET_SCHEMA_VERSION,
        "dataset_hash": dataset_hash,
        "excluded_cases": excluded_cases,
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "vector_target_names": list(vector_target_names),
        "contracts_present": dict(
            sorted(Counter(str(row.get("contract", "unknown")) for row in rows).items())
        ),
        "row_contracts": _row_contract_schema(),
        "metadata_fields": [
            "surface_id",
            "mechanism_id",
            "descriptor_region",
            "temperature_k",
            "generated_at",
        ],
        "split_strategies": list(SUPPORTED_SPLIT_STRATEGIES),
        "split_manifest": {
            "strategy": split_payload.get("strategy"),
            "split_counts": split_payload.get("split_counts", {}),
            "warnings": split_payload.get("warnings", []),
            "leakage_checks": split_payload.get("leakage_checks", {}),
        },
    }


def _build_dataset_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_path: Path,
    output_dir: Path,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    vector_target_names: tuple[str, ...],
    dataset_hash: str,
    split_strategy: str,
    split_payload: Mapping[str, object],
    parquet_path: Path | None,
    figure_paths: Mapping[str, Path],
    excluded_cases: list[str] | None = None,
    extra_warnings: list[str] | None = None,
) -> dict[str, Any]:
    status_counts = Counter(str(row.get("source_status", "unknown")) for row in rows)
    reference_counts = Counter(str(row.get("reference_status", "unknown")) for row in rows)
    contract_counts = Counter(str(row.get("contract", "unknown")) for row in rows)
    raw_split_warnings = split_payload.get("warnings")
    split_warnings = (
        [str(value) for value in raw_split_warnings if isinstance(value, str)]
        if isinstance(raw_split_warnings, list)
        else []
    )
    warnings = _dataset_warnings(
        rows, target_names=target_names, vector_target_names=vector_target_names
    )
    warnings.extend(split_warnings)
    warnings.extend(extra_warnings or [])
    return {
        "kind": "hetkin_ml_dataset_summary",
        "schema_version": ML_DATASET_SCHEMA_VERSION,
        "dataset_hash": dataset_hash,
        "hetkin_version": _hetkin_version(),
        "git_commit": _git_commit(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path),
        "output_dir": str(output_dir),
        "dataset_jsonl_path": str(output_dir / "dataset.jsonl"),
        "dataset_parquet_path": str(parquet_path) if parquet_path is not None else None,
        "source_case_count": len(rows),
        "source_cases": [
            str(row.get("case_id", f"case_{index:04d}")) for index, row in enumerate(rows)
        ],
        "excluded_cases": list(excluded_cases or []),
        "row_count": len(rows),
        "feature_count": len(feature_names),
        "target_count": len(target_names),
        "vector_target_count": len(vector_target_names),
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "vector_target_names": list(vector_target_names),
        "contract_counts": dict(sorted(contract_counts.items())),
        "supported_contracts": list(DATASET_ROW_CONTRACTS),
        "status_counts": dict(sorted(status_counts.items())),
        "reference_status_counts": dict(sorted(reference_counts.items())),
        "feature_ranges": _numeric_ranges(rows, mapping_name="features", names=feature_names),
        "target_ranges": _numeric_ranges(rows, mapping_name="targets", names=target_names),
        "target_histograms": _histograms(rows, mapping_name="targets", names=target_names),
        "metadata_counts": _metadata_counts(rows),
        "split_strategy": split_strategy,
        "split_counts": {
            name: len(value) if isinstance(value, list) else 0
            for name, value in split_payload.items()
            if name in {"train", "val", "test"}
        },
        "split_warnings": split_warnings,
        "leakage_checks": split_payload.get("leakage_checks", {}),
        "summary_figures": {name: str(path) for name, path in sorted(figure_paths.items())},
        "warnings": _dedupe_preserve_order(warnings),
    }


def _dataset_warnings(
    rows: Sequence[Mapping[str, Any]],
    *,
    target_names: tuple[str, ...],
    vector_target_names: tuple[str, ...],
) -> list[str]:
    warnings: list[str] = []
    if not rows:
        warnings.append("dataset has no rows")
    if not target_names and not vector_target_names:
        warnings.append("dataset has no numeric supervised targets")
    blocked = sum(1 for row in rows if row.get("reference_status") == "blocked")
    if blocked:
        warnings.append(
            f"{blocked} row(s) have reference_status=blocked; keep this provenance in training reports"
        )
    missing_contracts = sorted(
        {
            str(row.get("contract"))
            for row in rows
            if row.get("contract") not in DATASET_ROW_CONTRACTS
        }
    )
    if missing_contracts:
        warnings.append(f"unknown row contract(s): {', '.join(missing_contracts)}")
    return warnings


def _render_dataset_card(summary: Mapping[str, Any]) -> str:
    feature_names = _bullet_list(summary.get("feature_names", []))
    target_names = _bullet_list(summary.get("target_names", []))
    vector_target_names = _bullet_list(summary.get("vector_target_names", []))
    contract_counts = _bullet_mapping(summary.get("contract_counts", {}))
    split_warnings = _bullet_list(summary.get("split_warnings", []))
    figures = _bullet_mapping(summary.get("summary_figures", {}))
    warnings = _bullet_list(summary.get("warnings", []))
    return (
        "# HetKin ML Dataset Card\n\n"
        f"- Dataset hash: `{summary.get('dataset_hash')}`\n"
        f"- Schema version: `{summary.get('schema_version')}`\n"
        f"- Rows: `{summary.get('row_count')}`\n"
        f"- Source: `{summary.get('source_path')}`\n"
        f"- Split strategy: `{summary.get('split_strategy')}`\n\n"
        "This dataset is a bounded ML artifact for HetKin post-processing, surrogate, "
        "or assistant workflows. Random splits are interpolation sanity checks and do not "
        "support catalyst-ranking claims.\n\n"
        "## Row Contracts\n\n"
        f"{contract_counts}\n\n"
        "## Features\n\n"
        f"{feature_names}\n\n"
        "## Scalar Targets\n\n"
        f"{target_names}\n\n"
        "## Vector Targets\n\n"
        f"{vector_target_names}\n\n"
        "## Split Warnings\n\n"
        f"{split_warnings}\n\n"
        "## Summary Figures\n\n"
        f"{figures}\n\n"
        "## Warnings\n\n"
        f"{warnings}\n"
    )


def _write_split_payload(split_payload: Mapping[str, Any], split_dir: Path) -> dict[str, Path]:
    split_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name in ("train", "val", "test"):
        path = split_dir / f"{split_name}.txt"
        values = split_payload.get(split_name, [])
        if not isinstance(values, list):
            values = []
        path.write_text("\n".join(str(value) for value in values) + "\n", encoding="utf-8")
        paths[split_name] = path
    metadata_path = split_dir / "split_manifest.json"
    manifest = {
        "kind": "hetkin_ml_split_manifest",
        "schema_version": ML_DATASET_SCHEMA_VERSION,
        **dict(split_payload),
    }
    metadata_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["manifest"] = metadata_path
    return paths


def _write_dataset_parquet(
    rows: Sequence[Mapping[str, Any]], output: Path
) -> tuple[Path | None, str | None]:
    parquet_path = output / "dataset.parquet"
    try:
        from hetkin._optional_deps import require_optional_module

        pd = require_optional_module("pandas", extra="ml", feature="Parquet dataset export")

        table_rows = [_flatten_dataset_row(row) for row in rows]
        pd.DataFrame(table_rows).to_parquet(parquet_path, index=False)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as exc:
        return None, f"dataset.parquet was not written: {type(exc).__name__}: {exc}"
    return parquet_path, None


def _flatten_dataset_row(row: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, Mapping):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, (Mapping, list, tuple)):
                    flat[f"{key}.{nested_key}"] = json.dumps(nested_value, sort_keys=True)
                else:
                    flat[f"{key}.{nested_key}"] = nested_value
        elif isinstance(value, (list, tuple)):
            flat[str(key)] = json.dumps(value, sort_keys=True)
        else:
            flat[str(key)] = value
    return flat


def _refresh_summary_split_fields(
    dataset_dir_or_file: Path,
    split_payload: Mapping[str, Any],
    manifest_path: Path,
) -> None:
    if not dataset_dir_or_file.is_dir():
        return
    summary_path = dataset_dir_or_file / "dataset.summary.json"
    if not summary_path.is_file():
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return
    payload["split_strategy"] = split_payload.get("strategy")
    payload["split_counts"] = split_payload.get("split_counts", {})
    payload["split_manifest_path"] = str(manifest_path)
    payload["split_warnings"] = split_payload.get("warnings", [])
    payload["leakage_checks"] = split_payload.get("leakage_checks", {})
    warnings = [str(value) for value in payload.get("warnings", [])]
    warnings.extend(str(value) for value in split_payload.get("warnings", []))
    payload["warnings"] = _dedupe_preserve_order(warnings)
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _row_contract_schema() -> dict[str, Any]:
    return {
        "steady-state": {
            "description": "Scalar conditions and descriptors mapped to final coverages/rates.",
            "required": ["case_id", "features", "targets", "source_status", "provenance"],
            "target_container": "targets",
        },
        "trajectory": {
            "description": "Scalar conditions and descriptors mapped to time-series or KMC ensemble vectors.",
            "required": ["case_id", "features", "vector_targets", "source_status", "provenance"],
            "target_container": "vector_targets",
        },
        "reaction-parameter": {
            "description": "Reaction/site/catalyst features mapped to kinetic or thermo parameters.",
            "required": ["case_id", "features", "targets", "source_status", "provenance"],
            "target_container": "targets",
        },
    }


def _target_requested(name: str, target_prefixes: tuple[str, ...]) -> bool:
    if name.startswith(target_prefixes):
        return True
    return target_prefixes == DEFAULT_TARGET_PREFIXES and is_target_name(name)


def _metadata_string(record: Mapping[str, object], name: str) -> str | None:
    value = record.get(name)
    if isinstance(value, str) and value.strip():
        return value
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping):
        nested = metadata.get(name)
        if isinstance(nested, str) and nested.strip():
            return nested
    return None


def _numeric_ranges(
    rows: Sequence[Mapping[str, Any]],
    *,
    mapping_name: str,
    names: Iterable[str],
) -> dict[str, dict[str, float]]:
    ranges: dict[str, dict[str, float]] = {}
    for name in names:
        values: list[float] = []
        for row in rows:
            mapping = row.get(mapping_name)
            if not isinstance(mapping, Mapping):
                continue
            raw_value = mapping.get(name)
            if is_numeric_scalar(raw_value):
                values.append(float(raw_value))
        if values:
            ranges[str(name)] = {"min": min(values), "max": max(values)}
    return ranges


def _histograms(
    rows: Sequence[Mapping[str, Any]],
    *,
    mapping_name: str,
    names: Iterable[str],
) -> dict[str, dict[str, Any]]:
    histograms: dict[str, dict[str, Any]] = {}
    for name in names:
        values: list[float] = []
        for row in rows:
            mapping = row.get(mapping_name)
            if not isinstance(mapping, Mapping):
                continue
            raw_value = mapping.get(name)
            if is_numeric_scalar(raw_value):
                values.append(float(raw_value))
        if not values:
            continue
        minimum = min(values)
        maximum = max(values)
        if minimum == maximum:
            histograms[str(name)] = {
                "bins": [{"lower": minimum, "upper": maximum, "count": len(values)}]
            }
            continue
        bin_count = min(10, max(1, len(values)))
        width = (maximum - minimum) / bin_count
        bins = []
        for index in range(bin_count):
            lower = minimum + index * width
            upper = maximum if index == bin_count - 1 else minimum + (index + 1) * width
            if index == bin_count - 1:
                count = sum(1 for value in values if lower <= value <= upper)
            else:
                count = sum(1 for value in values if lower <= value < upper)
            bins.append({"lower": lower, "upper": upper, "count": count})
        histograms[str(name)] = {"bins": bins}
    return histograms


def _metadata_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for field_name in ("surface_id", "mechanism_id", "descriptor_region", "reference_status"):
        counter = Counter(str(row.get(field_name, "missing")) for row in rows)
        counts[field_name] = dict(sorted(counter.items()))
    return counts


def _row_hash(row: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in row.items() if key != "row_hash"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def _hetkin_version() -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("hetkin")
    except (PackageNotFoundError, OSError):
        return None


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _bullet_list(values: object) -> str:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes)):
        return "- none"
    rendered = [f"- `{value}`" for value in values]
    return "\n".join(rendered) if rendered else "- none"


def _bullet_mapping(value: object) -> str:
    if not isinstance(value, Mapping):
        return "- none"
    rendered = [f"- `{key}`: `{item}`" for key, item in sorted(value.items())]
    return "\n".join(rendered) if rendered else "- none"


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


_NON_FEATURE_FIELDS = set(NON_FEATURE_RECORD_FIELDS)


__all__ = [
    "DatasetBuildResult",
    "append_dataset_rows_from_runs",
    "build_dataset_from_batch",
    "load_dataset",
    "summarize_dataset",
    "write_dataset_splits",
]
