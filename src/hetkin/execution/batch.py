#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Recoverable batch-map orchestration helpers for CLI-facing workflows.

This module is intentionally narrow:

- validate and normalize batch-map payloads
- manage recoverable lock/result-index/summary files for local batch runs
- keep state transitions explicit and machine-readable

It does not implement a distributed scheduler or a hidden alternate solver path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
from typing import Any

from hetkin.core.payload import load_mapping_payload, summarize_import_losses

_SUPPORTED_BATCH_MAP_KINDS = frozenset(
    {
        "meanfield_descriptor_batch",
        "meanfield_thermo_descriptor_batch",
        "electrochem_polarization_batch",
        "explicit_case_batch",
        "parameter_sweep_batch",
        "sensitivity_batch",
    }
)


class BatchCaseStatus(str, Enum):
    """Stable case-level states used by recoverable batch runs."""

    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class BatchPaths:
    """Resolved filesystem locations for one batch run."""

    output_dir: Path
    lock_path: Path
    result_index_path: Path
    summary_path: Path
    input_snapshot_path: Path
    results_jsonl_path: Path
    table_csv_path: Path


def load_batch_map(path: str | Path) -> dict[str, object]:
    """Load and normalize one batch-map payload from JSON/YAML."""

    return normalize_batch_map(load_mapping_payload(path))


def normalize_batch_map(payload: Mapping[str, object]) -> dict[str, object]:
    """Validate one batch-map payload into a stable plain mapping."""

    map_kind = str(payload.get("map_kind", "")).strip()
    if map_kind not in _SUPPORTED_BATCH_MAP_KINDS:
        supported = ", ".join(sorted(_SUPPORTED_BATCH_MAP_KINDS))
        raise ValueError(f"unsupported batch map kind {map_kind!r}; expected one of: {supported}")

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("batch map requires a non-empty `cases` list")

    normalized_cases: list[dict[str, object]] = []
    seen_case_ids: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping):
            raise TypeError(f"batch case at index {index} must be a mapping")
        normalized_case = dict(raw_case)
        case_id = str(normalized_case.get("case_id", f"case_{index:04d}")).strip()
        if not case_id:
            raise ValueError(f"batch case at index {index} resolves to an empty case_id")
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate batch case_id {case_id!r}")
        seen_case_ids.add(case_id)
        normalized_case["case_id"] = case_id
        _validate_case_shape(map_kind, normalized_case, index=index)
        normalized_cases.append(normalized_case)

    normalized: dict[str, object] = dict(payload)
    normalized["map_kind"] = map_kind
    normalized["map_version"] = _require_int(
        payload.get("map_version", 1), field_name="batch map_version"
    )
    normalized["case_count"] = len(normalized_cases)
    normalized["cases"] = normalized_cases
    return normalized


def build_batch_input_fingerprint(
    batch_map: Mapping[str, object],
    *,
    input_path: str | Path,
) -> dict[str, object]:
    """Fingerprint a normalized batch map and its file-backed case inputs."""

    normalized_map = normalize_batch_map(batch_map)
    batch_input_path = Path(input_path)
    map_sha256 = _json_sha256(normalized_map)
    case_fingerprints: list[dict[str, object]] = []
    for case in _case_list(normalized_map):
        case_id = str(case.get("case_id"))
        assets: list[dict[str, object]] = []
        digest_assets: list[dict[str, object]] = []
        for field_name in ("problem_path", "path", "runtime_path"):
            raw_path = case.get(field_name)
            if not isinstance(raw_path, str) or not raw_path.strip():
                continue
            candidate = Path(raw_path)
            resolved_path = (
                candidate if candidate.is_absolute() else batch_input_path.parent / candidate
            ).resolve()
            asset = _fingerprint_input_asset(
                field_name=field_name,
                raw_path=raw_path,
                resolved_path=resolved_path,
            )
            assets.append(asset)
            digest_assets.append(
                {key: value for key, value in asset.items() if key != "resolved_path"}
            )
        case_sha256 = _json_sha256({"case": case, "assets": digest_assets})
        case_fingerprints.append(
            {
                "case_id": case_id,
                "sha256": case_sha256,
                "assets": assets,
            }
        )
    overall_sha256 = _json_sha256(
        {
            "map_sha256": map_sha256,
            "cases": [
                {"case_id": case["case_id"], "sha256": case["sha256"]} for case in case_fingerprints
            ],
        }
    )
    return {
        "kind": "batch_input_fingerprint",
        "version": 1,
        "algorithm": "sha256",
        "sha256": overall_sha256,
        "map_sha256": map_sha256,
        "cases": case_fingerprints,
    }


def write_batch_input_snapshot(batch_map: Mapping[str, object], path: str | Path) -> Path:
    """Atomically write the normalized batch-map snapshot used for recovery."""

    snapshot_path = Path(path)
    _write_json_atomic(normalize_batch_map(batch_map), snapshot_path)
    return snapshot_path


def _fingerprint_input_asset(
    *,
    field_name: str,
    raw_path: str,
    resolved_path: Path,
) -> dict[str, object]:
    asset: dict[str, object] = {
        "field": field_name,
        "path": raw_path,
        "resolved_path": str(resolved_path),
    }
    if not resolved_path.exists():
        asset["state"] = "missing"
        return asset
    if not resolved_path.is_file():
        asset["state"] = "not_file"
        return asset
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        with resolved_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size_bytes += len(chunk)
    except OSError as exc:
        raise ValueError(f"could not fingerprint batch input asset {resolved_path}: {exc}") from exc
    asset.update(
        {
            "state": "file",
            "size_bytes": size_bytes,
            "sha256": digest.hexdigest(),
        }
    )
    return asset


def _json_sha256(payload: object) -> str:
    try:
        encoded = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"batch input must be finite JSON data: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def _validate_existing_input_fingerprint(
    existing_state: Mapping[str, object],
    *,
    current_fingerprint: Mapping[str, object],
    current_input_path: str,
    fallback_snapshot_path: Path,
) -> None:
    existing_fingerprint = existing_state.get("input_fingerprint")
    if not isinstance(existing_fingerprint, Mapping):
        existing_fingerprint = _build_legacy_input_fingerprint(
            existing_state,
            current_input_path=current_input_path,
            fallback_snapshot_path=fallback_snapshot_path,
        )
    if existing_fingerprint.get("algorithm") != "sha256":
        raise ValueError(
            "existing batch state has an unsupported input fingerprint and cannot be resumed "
            "safely; use a new output directory or materialize a rerun map"
        )
    existing_sha256 = existing_fingerprint.get("sha256")
    current_sha256 = current_fingerprint.get("sha256")
    if not isinstance(existing_sha256, str) or not existing_sha256:
        raise ValueError(
            "existing batch state has an invalid input fingerprint and cannot be resumed safely; "
            "use a new output directory or materialize a rerun map"
        )
    if existing_sha256 != current_sha256:
        raise ValueError(
            "batch inputs changed since the durable checkpoint; refusing to mix results from "
            "different scientific inputs in one output directory. Use a new output directory "
            "or materialize a rerun map."
        )


def _build_legacy_input_fingerprint(
    existing_state: Mapping[str, object],
    *,
    current_input_path: str,
    fallback_snapshot_path: Path,
) -> dict[str, object]:
    """Reconstruct a pre-fingerprint checkpoint from its immutable input snapshot."""

    snapshot_path = _existing_input_snapshot_path(
        existing_state,
        fallback_snapshot_path=fallback_snapshot_path,
    )
    if snapshot_path is None:
        raise ValueError(
            "existing batch state lacks an input fingerprint and a readable batch.input.json "
            "snapshot, so it cannot be resumed safely; use a new output directory or "
            "materialize a rerun map"
        )
    try:
        snapshot_map = load_batch_map(snapshot_path)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"could not validate legacy batch input snapshot {snapshot_path}: {exc}"
        ) from exc
    file_backed_case_ids = [
        str(case.get("case_id"))
        for case in _case_list(snapshot_map)
        if _extract_case_input_paths(case)
    ]
    if file_backed_case_ids:
        preview = ", ".join(file_backed_case_ids[:3])
        suffix = "" if len(file_backed_case_ids) <= 3 else ", ..."
        raise ValueError(
            "existing pre-fingerprint batch state references external input files and cannot be "
            f"resumed safely because their original content hashes are unavailable ({preview}{suffix}); "
            "use a new output directory or materialize a rerun map"
        )
    existing_input_path = existing_state.get("input_path")
    fingerprint_input_path = (
        existing_input_path
        if isinstance(existing_input_path, str) and existing_input_path.strip()
        else current_input_path
    )
    return build_batch_input_fingerprint(
        snapshot_map,
        input_path=fingerprint_input_path,
    )


def _existing_input_snapshot_path(
    existing_state: Mapping[str, object],
    *,
    fallback_snapshot_path: Path,
) -> Path | None:
    candidates: list[Path] = []
    raw_snapshot_path = existing_state.get("input_snapshot_path")
    if isinstance(raw_snapshot_path, str) and raw_snapshot_path.strip():
        candidates.append(Path(raw_snapshot_path))
    candidates.append(fallback_snapshot_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _write_json_atomic(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"batch state must be finite JSON data: {exc}") from exc

    try:
        existing_mode = path.stat().st_mode & 0o7777
    except FileNotFoundError:
        existing_mode = None

    temporary_path: Path | None = None
    file_descriptor: int | None = None
    try:
        temporary_path, file_descriptor = _create_atomic_temp_file(path)
        with os.fdopen(file_descriptor, mode="w", encoding="utf-8") as stream:
            file_descriptor = None
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if existing_mode is not None:
            temporary_path.chmod(existing_mode)
        os.replace(temporary_path, path)
    except OSError:
        if file_descriptor is not None:
            os.close(file_descriptor)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _create_atomic_temp_file(path: Path) -> tuple[Path, int]:
    """Create a same-directory temp file with normal umask-derived permissions."""

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    for _ in range(100):
        candidate = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            return candidate, os.open(candidate, flags, 0o666)
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate an atomic temporary file for {path}")


def resolve_batch_paths(
    input_path: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> BatchPaths:
    """Resolve batch output locations from one input batch-map path."""

    input_path = Path(input_path)
    resolved_output_dir = (
        input_path.parent / f"{input_path.stem}.batch" if output_dir is None else Path(output_dir)
    )
    return BatchPaths(
        output_dir=resolved_output_dir,
        lock_path=resolved_output_dir / "batch.lock.json",
        result_index_path=resolved_output_dir / "batch.result_index.json",
        summary_path=resolved_output_dir / "batch.summary.json",
        input_snapshot_path=resolved_output_dir / "batch.input.json",
        results_jsonl_path=resolved_output_dir / "batch.results.jsonl",
        table_csv_path=resolved_output_dir / "batch.table.csv",
    )


def load_existing_batch_lock(path: str | Path) -> dict[str, object] | None:
    """Load one previous batch lock if it exists."""

    lock_path = Path(path)
    if not lock_path.is_file():
        return None
    return _decode_json_mapping(
        lock_path.read_text(encoding="utf-8"), source=f"batch lock at {lock_path}"
    )


def load_existing_batch_result_index(path: str | Path) -> dict[str, object] | None:
    """Load one previous durable batch result index if it exists."""

    result_index_path = Path(path)
    if not result_index_path.is_file():
        return None
    payload = _load_json_mapping(result_index_path)
    kind = payload.get("kind")
    if kind not in {None, "batch_result_index"}:
        raise TypeError(
            f"batch result index at {result_index_path} must declare kind=batch_result_index"
        )
    return payload


def initialize_batch_lock(
    batch_map: Mapping[str, object],
    *,
    input_path: str | Path,
    paths: BatchPaths,
    existing_lock: Mapping[str, object] | None = None,
    existing_result_index: Mapping[str, object] | None = None,
    resume: bool = False,
    retry_failed: bool = False,
) -> dict[str, object]:
    """Create or resume one recoverable batch lock payload."""

    normalized_map = normalize_batch_map(batch_map)
    normalized_input_path = str(Path(input_path))
    input_fingerprint = build_batch_input_fingerprint(
        normalized_map,
        input_path=normalized_input_path,
    )
    if resume or retry_failed:
        existing_state = (
            existing_result_index if existing_result_index is not None else existing_lock
        )
        if existing_state is not None:
            _validate_existing_input_fingerprint(
                existing_state,
                current_fingerprint=input_fingerprint,
                current_input_path=normalized_input_path,
                fallback_snapshot_path=paths.input_snapshot_path,
            )
        if existing_result_index is not None:
            lock = _normalize_existing_result_index(
                existing_result_index,
                batch_map=normalized_map,
                input_path=normalized_input_path,
                paths=paths,
                input_fingerprint=input_fingerprint,
            )
            return reconcile_running_cases(lock)
        if existing_lock is not None:
            lock = _normalize_existing_lock(
                existing_lock,
                batch_map=normalized_map,
                input_path=normalized_input_path,
                paths=paths,
                input_fingerprint=input_fingerprint,
            )
            return reconcile_running_cases(lock)
    return _new_batch_lock(
        normalized_map,
        input_path=normalized_input_path,
        paths=paths,
        input_fingerprint=input_fingerprint,
    )


def reconcile_running_cases(lock_payload: Mapping[str, object]) -> dict[str, object]:
    """Mark stale `running` cases as `incomplete` when the owning PID is gone."""

    lock = _copy_lock(lock_payload)
    now = _utc_now()
    changed = False
    for case in _mutable_case_list(lock):
        if case.get("status") != BatchCaseStatus.RUNNING.value:
            continue
        pid_value = case.get("pid")
        if isinstance(pid_value, int) and _pid_is_alive(pid_value):
            continue
        case["status"] = BatchCaseStatus.INCOMPLETE.value
        case["pid"] = None
        case["last_finished_at"] = now
        case["failure"] = {
            "error_type": "InterruptedBatchRun",
            "message": "previous batch execution ended before this case finished",
            "status_code": "batch.case.incomplete",
            "failure_stage": "batch",
            "recoverable": True,
            "remediation_hint": (
                "Resume the batch to continue pending work or use --retry-failed "
                "to rerun failed and incomplete cases."
            ),
        }
        changed = True
    if changed:
        lock["updated_at"] = now
    return lock


def runnable_case_indices(
    lock_payload: Mapping[str, object],
    *,
    resume: bool = False,
    retry_failed: bool = False,
    selected_case_ids: tuple[str, ...] | None = None,
) -> list[int]:
    """Return case indices that should execute for this invocation."""

    selected_case_id_set: set[str] | None = None
    if selected_case_ids is not None:
        normalized_selected_case_ids = _normalize_selected_case_ids(selected_case_ids)
        index_by_case_id = {
            str(case.get("case_id", f"case_{index:04d}")): index
            for index, case in enumerate(_case_list(lock_payload))
        }
        unknown_case_ids = [
            case_id for case_id in normalized_selected_case_ids if case_id not in index_by_case_id
        ]
        if unknown_case_ids:
            unknown_list = ", ".join(repr(case_id) for case_id in unknown_case_ids)
            raise ValueError(f"unknown batch case_id(s): {unknown_list}")
        selected_case_id_set = set(normalized_selected_case_ids)

    indices: list[int] = []
    for index, case in enumerate(_case_list(lock_payload)):
        case_id = str(case.get("case_id", f"case_{index:04d}"))
        if selected_case_id_set is not None and case_id not in selected_case_id_set:
            continue
        status = str(case.get("status", BatchCaseStatus.PENDING.value))
        if retry_failed:
            if status in {
                BatchCaseStatus.PENDING.value,
                BatchCaseStatus.FAILED.value,
                BatchCaseStatus.INCOMPLETE.value,
            }:
                indices.append(index)
            continue
        if resume:
            if status in {
                BatchCaseStatus.PENDING.value,
                BatchCaseStatus.INCOMPLETE.value,
            }:
                indices.append(index)
            continue
        indices.append(index)
    return indices


def mark_case_running(
    lock_payload: Mapping[str, object],
    case_index: int,
    *,
    pid: int | None = None,
) -> dict[str, object]:
    """Advance one case into `running` and bump its attempt counter."""

    lock = _copy_lock(lock_payload)
    case = _mutable_case_list(lock)[case_index]
    case["status"] = BatchCaseStatus.RUNNING.value
    case["attempts"] = _safe_int(case.get("attempts")) + 1
    case["pid"] = os.getpid() if pid is None else int(pid)
    case["last_started_at"] = _utc_now()
    case["failure"] = None
    lock["updated_at"] = case["last_started_at"]
    return lock


def finalize_case(
    lock_payload: Mapping[str, object],
    case_index: int,
    *,
    status: BatchCaseStatus,
    execution_status: str | None,
    summary_path: str | None,
    result_path: str | None,
    artifacts_dir: str | None = None,
    failure: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Advance one case into a terminal batch state."""

    if status is BatchCaseStatus.RUNNING:
        raise ValueError("finalize_case requires a terminal status")
    lock = _copy_lock(lock_payload)
    case = _mutable_case_list(lock)[case_index]
    now = _utc_now()
    case["status"] = status.value
    case["pid"] = None
    case["last_finished_at"] = now
    case["execution_status"] = execution_status
    case["summary_path"] = summary_path
    case["result_path"] = result_path
    case["artifacts_dir"] = artifacts_dir
    case["failure"] = None if failure is None else dict(failure)
    lock["updated_at"] = now
    return lock


def write_batch_lock(lock_payload: Mapping[str, object], path: str | Path) -> Path:
    """Atomically write one stable batch lock payload to disk."""

    lock_path = Path(path)
    _write_json_atomic(lock_payload, lock_path)
    return lock_path


def write_batch_result_index(lock_payload: Mapping[str, object], path: str | Path) -> Path:
    """Atomically write one durable batch result index and failure sidecars."""

    result_index = build_batch_result_index(lock_payload)
    _sync_failure_payloads(result_index)
    result_index_path = Path(path)
    _write_json_atomic(result_index, result_index_path)
    return result_index_path


def write_batch_summary(batch_payload: Mapping[str, object], path: str | Path) -> Path:
    """Atomically write one machine-readable summary from durable batch state."""

    summary_path = Path(path)
    _write_json_atomic(build_batch_summary(batch_payload), summary_path)
    return summary_path


def write_batch_result_collation(
    batch_payload: Mapping[str, object],
    *,
    jsonl_path: str | Path,
    table_csv_path: str | Path,
) -> tuple[Path, Path]:
    """Write flat batch result records for downstream analysis.

    The durable result index remains the state truth surface. These collation
    files are derived convenience artifacts that can be regenerated from the
    result index plus case-local summaries/results.
    """

    records = build_batch_result_records(batch_payload)
    resolved_jsonl_path = Path(jsonl_path)
    resolved_csv_path = Path(table_csv_path)
    resolved_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_csv_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_jsonl_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    _write_batch_table_csv(records, resolved_csv_path)
    return resolved_jsonl_path, resolved_csv_path


def build_batch_result_records(batch_payload: Mapping[str, object]) -> list[dict[str, object]]:
    """Build one flat, JSON-serializable record per batch case."""

    result_index = _coerce_batch_result_index(batch_payload)
    records: list[dict[str, object]] = []
    for raw_case in _case_list(result_index):
        case = dict(raw_case)
        record: dict[str, object] = {
            "batch_id": result_index.get("batch_id"),
            "map_kind": result_index.get("map_kind"),
            "case_id": case.get("case_id"),
            "status": case.get("status"),
            "execution_status": case.get("execution_status"),
            "retry_count": case.get("retry_count"),
            "summary_path": case.get("summary_path"),
            "result_path": case.get("result_path"),
            "failure_payload_path": case.get("failure_payload_path"),
        }
        _merge_case_summary_record(record, case)
        _merge_case_result_record(record, case)
        failure = _case_failure_payload(case, record)
        if failure is not None:
            record["failure_error_type"] = failure.get("error_type")
            record["failure_status_code"] = failure.get("status_code")
            record["failure_stage"] = failure.get("failure_stage")
            record["failure_message"] = failure.get("message")
        records.append(record)
    return records


def build_batch_result_index(lock_payload: Mapping[str, object]) -> dict[str, object]:
    """Project one recoverable lock payload into a durable batch result index."""

    cases = _case_list(lock_payload)
    result_cases = [_build_result_index_case_entry(case) for case in cases]
    result_index = {
        "kind": "batch_result_index",
        "result_index_version": 1,
        "batch_id": lock_payload.get("batch_id"),
        "map_kind": lock_payload.get("map_kind"),
        "map_version": lock_payload.get("map_version"),
        "input_path": lock_payload.get("input_path"),
        "input_snapshot_path": lock_payload.get("input_snapshot_path"),
        "input_fingerprint": lock_payload.get("input_fingerprint"),
        "output_dir": lock_payload.get("output_dir"),
        "lock_path": lock_payload.get("lock_path"),
        "result_index_path": lock_payload.get("result_index_path"),
        "summary_path": lock_payload.get("summary_path"),
        "results_jsonl_path": lock_payload.get("results_jsonl_path"),
        "table_csv_path": lock_payload.get("table_csv_path"),
        "case_count": len(result_cases),
        "selected_case_count": lock_payload.get("selected_case_count"),
        "selected_case_ids": lock_payload.get("selected_case_ids"),
        "rerun_reason": lock_payload.get("rerun_reason"),
        "worker_count": lock_payload.get("worker_count"),
        "case_timeout_s": lock_payload.get("case_timeout_s"),
        "fail_fast": lock_payload.get("fail_fast"),
        "stopped_early": lock_payload.get("stopped_early", False),
        "resume_supported": True,
        "retry_failed_supported": True,
        "created_at": lock_payload.get("created_at"),
        "updated_at": lock_payload.get("updated_at"),
        "cases": result_cases,
    }
    _copy_source_import_fields(lock_payload, result_index)
    return result_index


def build_batch_summary(batch_payload: Mapping[str, object]) -> dict[str, object]:
    """Project one recoverable batch state into a stable batch summary."""

    result_index = _coerce_batch_result_index(batch_payload)
    cases = _case_list(result_index)
    status_counts = {status.value: 0 for status in BatchCaseStatus}
    failed_case_ids: list[str] = []
    incomplete_case_ids: list[str] = []
    pending_case_ids: list[str] = []
    running_case_ids: list[str] = []
    passed_case_ids: list[str] = []
    failed_case_import_loss_counts: Counter[str] = Counter()
    failed_case_import_fallback_counts: Counter[str] = Counter()
    failed_case_import_equivalence_counts: Counter[str] = Counter()
    failed_case_compile_probe_status_counts: Counter[str] = Counter()
    failed_import_case_ids: list[str] = []
    for case in cases:
        status = str(case.get("status", BatchCaseStatus.PENDING.value))
        if status not in status_counts:
            status_counts[status] = 0
        status_counts[status] += 1
        case_id = str(case.get("case_id"))
        if status == BatchCaseStatus.FAILED.value:
            failed_case_ids.append(case_id)
            failure = case.get("failure")
            if isinstance(failure, Mapping):
                import_summary = failure.get("source_import_loss_summary")
                if isinstance(import_summary, Mapping):
                    failed_import_case_ids.append(case_id)
                    for name, count in _mapping_counter(
                        import_summary.get("loss_class_counts")
                    ).items():
                        failed_case_import_loss_counts[name] += count
                    for name, count in _mapping_counter(
                        import_summary.get("fallback_counts")
                    ).items():
                        failed_case_import_fallback_counts[name] += count
                    for name, count in _mapping_counter(
                        import_summary.get("executable_equivalence_counts")
                    ).items():
                        failed_case_import_equivalence_counts[name] += count
                compile_probe = failure.get("source_compile_probe")
                if isinstance(compile_probe, Mapping):
                    probe_status = compile_probe.get("status")
                    if isinstance(probe_status, str) and probe_status:
                        failed_case_compile_probe_status_counts[probe_status] += 1
        elif status == BatchCaseStatus.INCOMPLETE.value:
            incomplete_case_ids.append(case_id)
        elif status == BatchCaseStatus.PENDING.value:
            pending_case_ids.append(case_id)
        elif status == BatchCaseStatus.RUNNING.value:
            running_case_ids.append(case_id)
        elif status == BatchCaseStatus.PASSED.value:
            passed_case_ids.append(case_id)

    completed_case_count = status_counts.get(BatchCaseStatus.PASSED.value, 0)
    terminal_case_count = sum(
        status_counts.get(status.value, 0)
        for status in (
            BatchCaseStatus.PASSED,
            BatchCaseStatus.FAILED,
            BatchCaseStatus.INCOMPLETE,
            BatchCaseStatus.SKIPPED,
        )
    )
    summary = {
        "kind": "batch_summary",
        "batch_id": result_index.get("batch_id"),
        "map_kind": result_index.get("map_kind"),
        "map_version": result_index.get("map_version"),
        "input_path": result_index.get("input_path"),
        "input_snapshot_path": result_index.get("input_snapshot_path"),
        "input_fingerprint": result_index.get("input_fingerprint"),
        "output_dir": result_index.get("output_dir"),
        "lock_path": result_index.get("lock_path"),
        "result_index_path": result_index.get("result_index_path"),
        "summary_path": result_index.get("summary_path"),
        "results_jsonl_path": result_index.get("results_jsonl_path"),
        "table_csv_path": result_index.get("table_csv_path"),
        "case_count": len(cases),
        "selected_case_count": result_index.get("selected_case_count"),
        "selected_case_ids": result_index.get("selected_case_ids"),
        "rerun_reason": result_index.get("rerun_reason"),
        "worker_count": result_index.get("worker_count"),
        "case_timeout_s": result_index.get("case_timeout_s"),
        "fail_fast": result_index.get("fail_fast"),
        "stopped_early": result_index.get("stopped_early", False),
        "completed_case_count": completed_case_count,
        "terminal_case_count": terminal_case_count,
        "status_counts": status_counts,
        "passed_case_ids": passed_case_ids,
        "failed_case_ids": failed_case_ids,
        "incomplete_case_ids": incomplete_case_ids,
        "pending_case_ids": pending_case_ids,
        "running_case_ids": running_case_ids,
        "resume_supported": True,
        "retry_failed_supported": True,
        "cases": [dict(case) for case in cases],
        "created_at": result_index.get("created_at"),
        "updated_at": result_index.get("updated_at"),
    }
    _copy_source_import_fields(result_index, summary)
    if failed_import_case_ids or failed_case_compile_probe_status_counts:
        loss_class_counts = dict(failed_case_import_loss_counts)
        fallback_counts = dict(failed_case_import_fallback_counts)
        executable_equivalence_counts = dict(failed_case_import_equivalence_counts)
        diag: dict[str, object] = {
            "failed_import_case_count": len(failed_import_case_ids),
            "failed_import_case_ids": failed_import_case_ids,
            "loss_class_counts": loss_class_counts,
            "fallback_counts": fallback_counts,
            "executable_equivalence_counts": executable_equivalence_counts,
            "compile_probe_status_counts": dict(failed_case_compile_probe_status_counts),
        }
        headline_bits: list[str] = []
        if loss_class_counts:
            headline_bits.append(
                "loss_classes: "
                + ", ".join(f"{k}={v}" for k, v in sorted(loss_class_counts.items()))
            )
        if fallback_counts:
            headline_bits.append(
                "fallbacks: " + ", ".join(f"{k}={v}" for k, v in sorted(fallback_counts.items()))
            )
        if executable_equivalence_counts:
            headline_bits.append(
                "executable_equivalence: "
                + ", ".join(f"{k}={v}" for k, v in sorted(executable_equivalence_counts.items()))
            )
        diag["headline"] = (
            f"{len(failed_import_case_ids)} failed case(s) with import-loss telemetry — "
            + ("; ".join(headline_bits) if headline_bits else "see per-case failure payloads")
        )
        summary["failed_case_import_diagnostics"] = diag
    return summary


def load_batch_status(path: str | Path) -> dict[str, object]:
    """Load one batch status payload from the durable result index when available."""

    resolved_path = Path(path)
    if resolved_path.is_dir():
        result_index_path = resolved_path / "batch.result_index.json"
        if result_index_path.is_file():
            return build_batch_summary(_load_json_mapping(result_index_path))
        summary_path = resolved_path / "batch.summary.json"
        if summary_path.is_file():
            return _load_json_mapping(summary_path)
        lock_path = resolved_path / "batch.lock.json"
        if lock_path.is_file():
            return build_batch_summary(_load_json_mapping(lock_path))
        raise FileNotFoundError(
            "batch directory "
            f"{resolved_path} does not contain batch.result_index.json, "
            "batch.summary.json, or batch.lock.json"
        )
    sibling_result_index_path = resolved_path.with_name("batch.result_index.json")
    if resolved_path.name in {"batch.result_index.json", "batch.summary.json", "batch.lock.json"}:
        if sibling_result_index_path.is_file():
            return build_batch_summary(_load_json_mapping(sibling_result_index_path))
        if resolved_path.name == "batch.result_index.json":
            return build_batch_summary(_load_json_mapping(resolved_path))
    if resolved_path.name == "batch.lock.json":
        return build_batch_summary(_load_json_mapping(resolved_path))
    return _load_json_mapping(resolved_path)


def _validate_case_shape(map_kind: str, case: Mapping[str, object], *, index: int) -> None:
    if map_kind in {"meanfield_descriptor_batch", "meanfield_thermo_descriptor_batch"}:
        if not isinstance(case.get("problem"), Mapping):
            raise ValueError(
                f"descriptor batch case {index} requires inline canonical `problem` payload"
            )
        return
    if map_kind == "electrochem_polarization_batch":
        if not _has_problem_locator(case):
            raise ValueError(
                f"polarization batch case {index} requires `problem` or `problem_path`"
            )
        if not isinstance(case.get("polarization"), Mapping):
            raise ValueError(f"polarization batch case {index} requires a `polarization` mapping")
        return
    if map_kind in {"explicit_case_batch", "parameter_sweep_batch", "sensitivity_batch"}:
        if not _has_problem_locator(case):
            raise ValueError(f"{map_kind} case {index} requires `problem` or `problem_path`")
        return
    raise ValueError(f"unsupported batch map kind {map_kind!r}")


def _has_problem_locator(case: Mapping[str, object]) -> bool:
    return isinstance(case.get("problem"), Mapping) or any(
        isinstance(case.get(field), str) and str(case.get(field)).strip()
        for field in ("problem_path", "path")
    )


def _new_batch_lock(
    batch_map: Mapping[str, object],
    *,
    input_path: str,
    paths: BatchPaths,
    input_fingerprint: Mapping[str, object],
) -> dict[str, object]:
    now = _utc_now()
    cases = [
        _build_lock_case_entry(
            batch_map=str(batch_map.get("map_kind")),
            case=case,
            case_index=index,
            output_dir=paths.output_dir,
        )
        for index, case in enumerate(_case_list(batch_map))
    ]
    return {
        "batch_id": _build_batch_id(batch_map=batch_map),
        "map_kind": batch_map.get("map_kind"),
        "map_version": batch_map.get("map_version", 1),
        "input_path": input_path,
        "input_snapshot_path": str(paths.input_snapshot_path),
        "input_fingerprint": dict(input_fingerprint),
        "output_dir": str(paths.output_dir),
        "lock_path": str(paths.lock_path),
        "result_index_path": str(paths.result_index_path),
        "summary_path": str(paths.summary_path),
        "results_jsonl_path": str(paths.results_jsonl_path),
        "table_csv_path": str(paths.table_csv_path),
        **_source_import_fields_from_batch_map(batch_map),
        "created_at": now,
        "updated_at": now,
        "cases": cases,
    }


def _normalize_existing_lock(
    existing_lock: Mapping[str, object],
    *,
    batch_map: Mapping[str, object],
    input_path: str,
    paths: BatchPaths,
    input_fingerprint: Mapping[str, object],
) -> dict[str, object]:
    cases_by_id = {str(case.get("case_id")): dict(case) for case in _case_list(existing_lock)}
    normalized_cases: list[dict[str, object]] = []
    for index, case in enumerate(_case_list(batch_map)):
        case_id = str(case.get("case_id"))
        existing_case = cases_by_id.get(case_id)
        if existing_case is None:
            normalized_cases.append(
                _build_lock_case_entry(
                    batch_map=str(batch_map.get("map_kind")),
                    case=case,
                    case_index=index,
                    output_dir=paths.output_dir,
                )
            )
            continue
        merged_case = _build_lock_case_entry(
            batch_map=str(batch_map.get("map_kind")),
            case=case,
            case_index=index,
            output_dir=paths.output_dir,
        )
        for field_name in (
            "status",
            "attempts",
            "last_started_at",
            "last_finished_at",
            "execution_status",
            "failure",
            "pid",
        ):
            if field_name in existing_case:
                merged_case[field_name] = existing_case[field_name]
        for path_field_name in (
            "summary_path",
            "result_path",
            "artifacts_dir",
            "failure_payload_path",
        ):
            existing_path = existing_case.get(path_field_name)
            if isinstance(existing_path, str) and existing_path:
                merged_case[path_field_name] = existing_path
        normalized_cases.append(merged_case)
    return {
        "batch_id": existing_lock.get("batch_id", _build_batch_id(batch_map=batch_map)),
        "map_kind": batch_map.get("map_kind"),
        "map_version": batch_map.get("map_version", 1),
        "input_path": input_path,
        "input_snapshot_path": str(paths.input_snapshot_path),
        "input_fingerprint": dict(input_fingerprint),
        "output_dir": str(paths.output_dir),
        "lock_path": str(paths.lock_path),
        "result_index_path": str(paths.result_index_path),
        "summary_path": str(paths.summary_path),
        "results_jsonl_path": str(paths.results_jsonl_path),
        "table_csv_path": str(paths.table_csv_path),
        **_source_import_fields_from_batch_map(batch_map),
        "created_at": existing_lock.get("created_at", _utc_now()),
        "updated_at": _utc_now(),
        "cases": normalized_cases,
    }


def _normalize_existing_result_index(
    existing_result_index: Mapping[str, object],
    *,
    batch_map: Mapping[str, object],
    input_path: str,
    paths: BatchPaths,
    input_fingerprint: Mapping[str, object],
) -> dict[str, object]:
    cases_by_id = {
        str(case.get("case_id")): dict(case) for case in _case_list(existing_result_index)
    }
    normalized_cases: list[dict[str, object]] = []
    for index, case in enumerate(_case_list(batch_map)):
        case_id = str(case.get("case_id"))
        existing_case = cases_by_id.get(case_id)
        merged_case = _build_lock_case_entry(
            batch_map=str(batch_map.get("map_kind")),
            case=case,
            case_index=index,
            output_dir=paths.output_dir,
        )
        if existing_case is not None:
            merged_case["status"] = str(existing_case.get("status", merged_case["status"]))
            merged_case["attempts"] = _attempts_from_result_index_case(existing_case)
            merged_case["last_started_at"] = existing_case.get("started_at")
            merged_case["last_finished_at"] = existing_case.get("ended_at")
            merged_case["execution_status"] = existing_case.get("execution_status")
            for path_field_name in (
                "summary_path",
                "result_path",
                "artifacts_dir",
                "failure_payload_path",
            ):
                existing_path = existing_case.get(path_field_name)
                if isinstance(existing_path, str) and existing_path:
                    merged_case[path_field_name] = existing_path
            failure = existing_case.get("failure")
            merged_case["failure"] = None if not isinstance(failure, Mapping) else dict(failure)
        normalized_cases.append(merged_case)
    return {
        "batch_id": existing_result_index.get("batch_id", _build_batch_id(batch_map=batch_map)),
        "map_kind": batch_map.get("map_kind"),
        "map_version": batch_map.get("map_version", 1),
        "input_path": input_path,
        "input_snapshot_path": str(paths.input_snapshot_path),
        "input_fingerprint": dict(input_fingerprint),
        "output_dir": str(paths.output_dir),
        "lock_path": str(paths.lock_path),
        "result_index_path": str(paths.result_index_path),
        "summary_path": str(paths.summary_path),
        "results_jsonl_path": str(paths.results_jsonl_path),
        "table_csv_path": str(paths.table_csv_path),
        **_source_import_fields_from_batch_map(batch_map),
        "created_at": existing_result_index.get("created_at", _utc_now()),
        "updated_at": _utc_now(),
        "cases": normalized_cases,
    }


def _build_lock_case_entry(
    *,
    batch_map: str,
    case: Mapping[str, object],
    case_index: int,
    output_dir: Path,
) -> dict[str, object]:
    case_id = str(case.get("case_id", f"case_{case_index:04d}"))
    case_dir = output_dir / "cases" / _slugify_case_id(case_id)
    is_polarization = batch_map == "electrochem_polarization_batch"
    entry: dict[str, object] = {
        "case_id": case_id,
        "status": BatchCaseStatus.PENDING.value,
        "attempts": 0,
        "case_dir": str(case_dir),
        "input_paths": _extract_case_input_paths(case),
        "result_path": str(
            case_dir / ("polarization.json" if is_polarization else "canonical_output.json")
        ),
        "summary_path": str(case_dir / "summary.json"),
        "artifacts_dir": str(case_dir / "artifacts"),
        "failure_payload_path": str(case_dir / "failure.json"),
        "execution_status": None,
        "failure": None,
        "last_started_at": None,
        "last_finished_at": None,
        "pid": None,
    }
    descriptor_point = case.get("descriptor_point")
    if isinstance(descriptor_point, Mapping):
        entry["descriptor_point"] = dict(descriptor_point)
    polarization = case.get("polarization")
    if isinstance(polarization, Mapping):
        entry["polarization"] = dict(polarization)
    return entry


def _extract_case_input_paths(case: Mapping[str, object]) -> dict[str, str]:
    input_paths: dict[str, str] = {}
    for field_name in ("problem_path", "path", "runtime_path"):
        raw_value = case.get(field_name)
        if isinstance(raw_value, str) and raw_value.strip():
            input_paths[field_name] = str(raw_value)
    return input_paths


def _build_result_index_case_entry(case: Mapping[str, object]) -> dict[str, object]:
    attempts = _safe_int(case.get("attempts"))
    retry_count = max(attempts - 1, 0)
    raw_input_paths = case.get("input_paths")
    raw_failure = case.get("failure")
    return {
        "case_id": case.get("case_id"),
        "input_paths": dict(raw_input_paths) if isinstance(raw_input_paths, Mapping) else {},
        "status": case.get("status"),
        "summary_path": case.get("summary_path"),
        "result_path": case.get("result_path"),
        "failure_payload_path": case.get("failure_payload_path"),
        "started_at": case.get("last_started_at"),
        "ended_at": case.get("last_finished_at"),
        "retry_count": retry_count,
        "execution_status": case.get("execution_status"),
        "artifacts_dir": case.get("artifacts_dir"),
        "failure": None if not isinstance(raw_failure, Mapping) else dict(raw_failure),
    }


def _merge_case_summary_record(record: dict[str, object], case: Mapping[str, object]) -> None:
    summary_path = case.get("summary_path")
    if not isinstance(summary_path, str) or not summary_path:
        return
    summary_file = Path(summary_path)
    if not summary_file.is_file():
        return
    try:
        summary = _load_json_mapping(summary_file)
    except Exception as exc:  # pragma: no cover - defensive corrupt-artifact path.
        record["summary_read_error"] = f"{type(exc).__name__}: {exc}"
        return

    for field_name in ("problem_name", "solver_family", "mode", "run_label", "converged"):
        if field_name in summary and summary[field_name] is not None:
            record[field_name] = summary[field_name]
    diagnostics = summary.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        for field_name in (
            "iterations",
            "residual_norm",
            "final_time_s",
            "sample_count",
            "wall_time_s",
        ):
            if field_name in diagnostics and diagnostics[field_name] is not None:
                record[f"diagnostics_{field_name}"] = diagnostics[field_name]
    canonical_output_type = summary.get("canonical_output_type")
    if isinstance(canonical_output_type, str) and canonical_output_type:
        record["canonical_output_type"] = canonical_output_type
    output_error = summary.get("canonical_output_error")
    if isinstance(output_error, str) and output_error:
        record["canonical_output_error"] = output_error
    failure = summary.get("failure")
    if isinstance(failure, Mapping):
        record["_summary_failure"] = dict(failure)


def _merge_case_result_record(record: dict[str, object], case: Mapping[str, object]) -> None:
    result_path = case.get("result_path")
    if not isinstance(result_path, str) or not result_path:
        return
    result_file = Path(result_path)
    if not result_file.is_file():
        return
    try:
        payload = _load_json_mapping(result_file)
    except Exception as exc:  # pragma: no cover - defensive corrupt-artifact path.
        record["result_read_error"] = f"{type(exc).__name__}: {exc}"
        return

    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        record.setdefault("problem_name", metadata.get("problem_name"))
        record.setdefault("solver_family", metadata.get("solver_family"))
        record.setdefault("mode", metadata.get("solve_mode"))

    if "converged" in payload and payload["converged"] is not None:
        record["converged"] = payload["converged"]
    if "residual_norm" in payload and payload["residual_norm"] is not None:
        record["residual_norm"] = payload["residual_norm"]
    if "iterations" in payload and payload["iterations"] is not None:
        record["iterations"] = payload["iterations"]

    surface_coverages = payload.get("surface_coverages")
    if isinstance(surface_coverages, Mapping):
        for species_name, value in surface_coverages.items():
            scalar = _series_terminal_or_scalar(value)
            if scalar is not None:
                record[f"surface_coverages.{species_name}"] = scalar

    net_rates = payload.get("net_rates")
    if isinstance(net_rates, Mapping):
        for reaction_name, value in net_rates.items():
            scalar = _series_terminal_or_scalar(value)
            if scalar is not None:
                record[f"net_rates.{reaction_name}"] = scalar

    gas_mole_fractions = payload.get("gas_mole_fractions")
    if isinstance(gas_mole_fractions, Mapping):
        for species_name, value in gas_mole_fractions.items():
            scalar = _series_terminal_or_scalar(value)
            if scalar is not None:
                record[f"gas_mole_fractions.{species_name}"] = scalar

    potentials = payload.get("potentials_V")
    if isinstance(potentials, list) and potentials:
        record["potential_final_V"] = potentials[-1]
    current_densities = payload.get("current_densities_A_per_cm2")
    if isinstance(current_densities, list) and current_densities:
        record["current_density_final_A_per_cm2"] = current_densities[-1]
    tafel_fit = payload.get("tafel_fit")
    if isinstance(tafel_fit, Mapping):
        for field_name in ("tafel_slope_mV_per_dec", "exchange_current_density", "r_squared"):
            if field_name in tafel_fit and tafel_fit[field_name] is not None:
                record[f"tafel_fit.{field_name}"] = tafel_fit[field_name]


def _case_failure_payload(
    case: Mapping[str, object],
    record: Mapping[str, object],
) -> dict[str, object] | None:
    failure = case.get("failure")
    if isinstance(failure, Mapping):
        return dict(failure)
    summary_failure = record.get("_summary_failure")
    if isinstance(summary_failure, Mapping):
        return dict(summary_failure)
    return None


def _series_terminal_or_scalar(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _require_float(value, field_name="batch result scalar")
    if isinstance(value, list) and value:
        tail = value[-1]
        if isinstance(tail, bool):
            return None
        if isinstance(tail, (int, float)):
            return _require_float(tail, field_name="batch result series terminal")
    return None


def _write_batch_table_csv(records: list[dict[str, object]], path: Path) -> None:
    base_fields = [
        "batch_id",
        "map_kind",
        "case_id",
        "status",
        "execution_status",
        "problem_name",
        "solver_family",
        "mode",
        "converged",
        "retry_count",
        "diagnostics_wall_time_s",
        "diagnostics_iterations",
        "diagnostics_residual_norm",
        "diagnostics_final_time_s",
        "diagnostics_sample_count",
        "residual_norm",
        "iterations",
        "canonical_output_type",
        "failure_status_code",
        "failure_error_type",
        "failure_stage",
        "failure_message",
        "summary_path",
        "result_path",
        "failure_payload_path",
    ]
    extra_fields = sorted(
        {
            field_name
            for record in records
            for field_name in record
            if field_name not in base_fields and not field_name.startswith("_")
        }
    )
    fieldnames = base_fields + extra_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for raw_record in records:
            record = {
                key: _csv_cell(value)
                for key, value in raw_record.items()
                if not key.startswith("_")
            }
            writer.writerow(record)


def _csv_cell(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, sort_keys=True)


def _coerce_batch_result_index(batch_payload: Mapping[str, object]) -> dict[str, object]:
    if str(batch_payload.get("kind", "")) == "batch_result_index":
        return dict(batch_payload)
    return build_batch_result_index(batch_payload)


def _source_import_fields_from_batch_map(batch_map: Mapping[str, object]) -> dict[str, object]:
    source = batch_map.get("source")
    if not isinstance(source, Mapping):
        return {}
    source_import = {
        "input_path": source.get("input_path"),
        "source_format": source.get("source_format"),
        "source_files": source.get("source_files"),
        "compile_probe": source.get("compile_probe"),
        "loss_report": source.get("loss_report"),
    }
    summary = summarize_import_losses(source_import)
    if _safe_int(summary.get("entry_count")) == 0 and not isinstance(
        source_import.get("compile_probe"), Mapping
    ):
        return {}
    return {
        "source_import": {key: value for key, value in source_import.items() if value is not None},
        "source_import_loss_summary": summary,
    }


def _copy_source_import_fields(
    source_payload: Mapping[str, object],
    target_payload: dict[str, object],
) -> None:
    source_import = source_payload.get("source_import")
    if isinstance(source_import, Mapping):
        target_payload["source_import"] = dict(source_import)
    loss_summary = source_payload.get("source_import_loss_summary")
    if isinstance(loss_summary, Mapping):
        target_payload["source_import_loss_summary"] = dict(loss_summary)


def _mapping_counter(value: object) -> Counter[str]:
    counter: Counter[str] = Counter()
    if not isinstance(value, Mapping):
        return counter
    for key, raw_count in value.items():
        if not isinstance(key, str) or not key:
            continue
        try:
            counter[key] += _require_int(raw_count, field_name=f"counter[{key}]")
        except (TypeError, ValueError):
            continue
    return counter


def _attempts_from_result_index_case(case: Mapping[str, object]) -> int:
    retry_count = _safe_int(case.get("retry_count"))
    if case.get("started_at") is None and case.get("ended_at") is None and retry_count == 0:
        return 0
    return retry_count + 1


def _sync_failure_payloads(result_index: Mapping[str, object]) -> None:
    for case in _case_list(result_index):
        failure_payload_path = case.get("failure_payload_path")
        if not isinstance(failure_payload_path, str) or not failure_payload_path:
            continue
        payload_path = Path(failure_payload_path)
        failure = case.get("failure")
        if isinstance(failure, Mapping):
            _write_json_atomic(dict(failure), payload_path)
            continue
        if payload_path.exists():
            payload_path.unlink()


def _copy_lock(lock_payload: Mapping[str, object]) -> dict[str, object]:
    copied = dict(lock_payload)
    copied["cases"] = [dict(case) for case in _case_list(lock_payload)]
    return copied


def _case_list(payload: Mapping[str, object]) -> list[dict[str, object]]:
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("batch payload must contain a `cases` list")
    normalized_cases: list[dict[str, object]] = []
    for index, case in enumerate(raw_cases):
        if not isinstance(case, Mapping):
            raise TypeError(f"batch case at index {index} must be a mapping")
        normalized_cases.append(dict(case))
    return normalized_cases


def _mutable_case_list(payload: dict[str, object]) -> list[dict[str, object]]:
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("batch payload must contain a `cases` list")
    mutable_cases: list[dict[str, object]] = []
    for index, case in enumerate(raw_cases):
        if not isinstance(case, dict):
            raise TypeError(f"batch case at index {index} must be a mutable mapping")
        mutable_cases.append(case)
    return mutable_cases


def _build_batch_id(*, batch_map: Mapping[str, object]) -> str:
    return f"{batch_map.get('map_kind', 'batch')}-{_utc_now().replace(':', '').replace('-', '')}"


def _slugify_case_id(case_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id).strip("._")
    return normalized or "case"


def _decode_json_mapping(text: str, *, source: str) -> dict[str, object]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source} contains invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"{source} must be a mapping")
    return payload


def _load_json_mapping(path: Path) -> dict[str, object]:
    return _decode_json_mapping(path.read_text(encoding="utf-8"), source=f"batch payload at {path}")


def _require_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field_name} must be an integer, got {value!r}")
        try:
            return int(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{field_name} must be a finite integer, got {value!r}") from exc
    if isinstance(value, str):
        normalized = value.strip()
        if normalized and normalized.lstrip("+-").isdigit():
            try:
                return int(normalized)
            except ValueError as exc:
                raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc
    raise TypeError(f"{field_name} must be an integer, got {value!r}")


def _require_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{field_name} must be a finite number, got {value!r}")
    try:
        normalized = float(value)
    except ValueError as exc:
        raise TypeError(f"{field_name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return normalized


def _safe_int(value: object) -> int:
    try:
        return _require_int(value, field_name="batch integer value")
    except (TypeError, ValueError):
        return 0


def _normalize_selected_case_ids(case_ids: tuple[str, ...]) -> tuple[str, ...]:
    normalized_case_ids: list[str] = []
    seen_case_ids: set[str] = set()
    for raw_case_id in case_ids:
        case_id = str(raw_case_id).strip()
        if not case_id:
            raise ValueError("selected batch case ids must not be empty")
        if case_id in seen_case_ids:
            continue
        seen_case_ids.add(case_id)
        normalized_case_ids.append(case_id)
    if not normalized_case_ids:
        raise ValueError("selected batch case ids must not be empty")
    return tuple(normalized_case_ids)


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Runner grid conventions (uniform 1/T, log-p, ...).
# ---------------------------------------------------------------------------

_RUNNER_GRID_TYPES = frozenset({"uniform_inverse_temperature", "log_pressure", "linear", "custom"})


def build_uniform_inverse_temperature_grid(
    *,
    t_start_k: float,
    t_end_k: float,
    num_points: int,
) -> tuple[float, ...]:
    """Temperature points spaced uniformly in 1/T (Arrhenius convention).

    ``T_i = 1 / (1/T_start + i * (1/T_end - 1/T_start) / (num_points - 1))``,
    so the inverse temperatures ``1/T_i`` are equally spaced.  Requires
    ``0 < t_start_k <= t_end_k`` and ``num_points >= 2``.
    """

    if t_start_k <= 0.0 or t_end_k <= 0.0:
        raise ValueError("t_start_k and t_end_k must be > 0")
    if t_end_k < t_start_k:
        raise ValueError("t_end_k must be >= t_start_k")
    points = num_points
    if points < 2:
        raise ValueError("num_points must be >= 2")
    inv_start = 1.0 / t_start_k
    inv_end = 1.0 / t_end_k
    inv_temperatures = [
        inv_start + index * (inv_end - inv_start) / (points - 1) for index in range(points)
    ]
    return tuple(1.0 / inv_temperature for inv_temperature in inv_temperatures)


def build_log_pressure_grid(
    *,
    p_min_bar: float,
    p_max_bar: float,
    num_points: int,
) -> tuple[float, ...]:
    """Pressure points spaced uniformly in log10 (p_min..p_max, inclusive)."""

    if p_min_bar <= 0.0 or p_max_bar <= 0.0:
        raise ValueError("p_min_bar and p_max_bar must be > 0")
    if p_max_bar < p_min_bar:
        raise ValueError("p_max_bar must be >= p_min_bar")
    points = num_points
    if points < 2:
        raise ValueError("num_points must be >= 2")
    pressure_ratio = p_max_bar / p_min_bar
    return tuple(p_min_bar * pressure_ratio ** (index / (points - 1)) for index in range(points))


def build_runner_grid(
    *,
    grid_type: str,
    **kwargs: Any,
) -> dict[str, object]:
    """Build one normalized runner grid payload.

    ``grid_type`` selects the convention:

    - ``"uniform_inverse_temperature"``: ``t_start_k``, ``t_end_k``,
      ``num_points`` -> uniform 1/T temperature points;
    - ``"log_pressure"``: ``p_min_bar``, ``p_max_bar``, ``num_points`` ->
      log-uniform pressure points;
    - ``"linear"`` / ``"custom"``: ``points`` (an explicit finite sequence).

    Returns ``{"grid_type", "points", "meta"}`` with ``meta`` carrying the
    builder parameters for reproducibility.
    """

    grid_type = str(grid_type).strip()
    if grid_type == "uniform_inverse_temperature":
        t_start_k = _require_float(kwargs.get("t_start_k"), field_name="t_start_k")
        t_end_k = _require_float(kwargs.get("t_end_k"), field_name="t_end_k")
        num_points = _require_int(kwargs.get("num_points"), field_name="num_points")
        points = build_uniform_inverse_temperature_grid(
            t_start_k=t_start_k,
            t_end_k=t_end_k,
            num_points=num_points,
        )
        meta = {
            "t_start_k": t_start_k,
            "t_end_k": t_end_k,
            "num_points": num_points,
        }
    elif grid_type == "log_pressure":
        p_min_bar = _require_float(kwargs.get("p_min_bar"), field_name="p_min_bar")
        p_max_bar = _require_float(kwargs.get("p_max_bar"), field_name="p_max_bar")
        num_points = _require_int(kwargs.get("num_points"), field_name="num_points")
        points = build_log_pressure_grid(
            p_min_bar=p_min_bar,
            p_max_bar=p_max_bar,
            num_points=num_points,
        )
        meta = {
            "p_min_bar": p_min_bar,
            "p_max_bar": p_max_bar,
            "num_points": num_points,
        }
    elif grid_type in {"linear", "custom"}:
        raw_points = kwargs.get("points")
        if (
            isinstance(raw_points, (str, bytes))
            or not isinstance(raw_points, Sequence)
            or not raw_points
        ):
            raise ValueError(f"{grid_type} grid requires a non-empty `points` sequence")
        points = tuple(
            _require_float(value, field_name=f"{grid_type} grid point") for value in raw_points
        )
        if any(value <= 0.0 for value in points):
            raise ValueError(f"{grid_type} grid points must be > 0")
        meta = {"num_points": len(points)}
    else:
        raise ValueError(
            f"unsupported runner grid type {grid_type!r}; expected one of: "
            f"{sorted(_RUNNER_GRID_TYPES)}"
        )
    return {"grid_type": grid_type, "points": points, "meta": meta}


class ModelRunner:
    """Grid-point model runner with lock-file completion state.

    Notes
    -----
    - The grid points come from :func:`build_runner_grid` (or an explicit
      sequence); every point gets a deterministic ``results/point_NNNN.json``
      output path.
    - A lock file (``runner.lock.json``) records the per-point completion
      state; re-running a :class:`ModelRunner` over the same ``output_dir``
      loads the lock and **skips already-completed points**.
    - The point execution itself is supplied by the caller
      (``run_point_fn(index, value)``); for solver runs it should go through
      the canonical pipeline ``compile_problem -> prepare_run -> run``.  The
      runner only orchestrates the grid, the lock state and the per-point
      result files.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        grid_type: str,
        points: Sequence[float],
        lock_name: str = "runner.lock.json",
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        grid_type = str(grid_type).strip()
        if grid_type not in _RUNNER_GRID_TYPES:
            raise ValueError(
                f"unsupported runner grid type {grid_type!r}; expected one of: "
                f"{sorted(_RUNNER_GRID_TYPES)}"
            )
        resolved_points = tuple(
            _require_float(value, field_name="runner grid point") for value in points
        )
        if not resolved_points:
            raise ValueError("points must be non-empty")
        if any(not _finite_number(value) for value in resolved_points):
            raise ValueError("grid points must be finite")
        self.output_dir = Path(output_dir)
        self.grid_type = grid_type
        self.points = resolved_points
        self.lock_path = self.output_dir / lock_name
        self.results_dir = self.output_dir / "results"
        self.metadata = dict(metadata or {})

    # -- lock state ---------------------------------------------------------

    def load_lock(self) -> dict[str, object] | None:
        """Load the lock file, or ``None`` when it does not exist yet."""

        if not self.lock_path.is_file():
            return None
        payload = _load_json_mapping(self.lock_path)
        if payload.get("kind") not in {None, "model_runner_lock"}:
            raise TypeError(f"runner lock at {self.lock_path} must declare kind=model_runner_lock")
        return payload

    def save_lock(self, lock_payload: Mapping[str, object]) -> Path:
        """Write the lock atomically (temp file + rename)."""

        _write_json_atomic(lock_payload, self.lock_path)
        return self.lock_path

    @staticmethod
    def _lock_point_list(lock_payload: Mapping[str, object]) -> list[dict[str, object]]:
        raw_points = lock_payload.get("points")
        if not isinstance(raw_points, list):
            raise TypeError("model runner lock must contain a `points` list")
        points_list: list[dict[str, object]] = []
        for point in raw_points:
            if not isinstance(point, Mapping):
                raise TypeError("model runner lock points must be mappings")
            points_list.append(dict(point))
        return points_list

    def _lock_points(self, lock_payload: Mapping[str, object] | None) -> list[dict[str, object]]:
        if lock_payload is None:
            return [
                {
                    "index": index,
                    "value": value,
                    "status": "pending",
                    "result_path": str(self._result_path(index)),
                    "started_at": None,
                    "finished_at": None,
                    "failure": None,
                }
                for index, value in enumerate(self.points)
            ]
        indexed = {
            _safe_int(point.get("index", -1)): dict(point)
            for point in self._lock_point_list(lock_payload)
        }
        return [
            {
                "index": index,
                "value": value,
                "status": "completed" if indexed[index].get("status") == "completed" else "pending",
                "result_path": str(self._result_path(index)),
                "started_at": indexed[index].get("started_at"),
                "finished_at": indexed[index].get("finished_at"),
                "failure": indexed[index].get("failure"),
            }
            for index, value in enumerate(self.points)
        ]

    def completed_mask(self) -> list[bool]:
        """Per-point completed flags from the lock file (all False when new)."""

        lock = self.load_lock()
        if lock is None:
            return [False for _ in self.points]
        status_by_index = {
            _safe_int(point.get("index", -1)): str(point.get("status", "pending"))
            for point in self._lock_point_list(lock)
        }
        return [
            status_by_index.get(index, "pending") == "completed"
            for index in range(len(self.points))
        ]

    def pending_indices(self) -> list[int]:
        """Indices of points that still need execution (not yet completed)."""

        return [index for index, done in enumerate(self.completed_mask()) if not done]

    def is_completed(self, index: int) -> bool:
        """True when the point is recorded as completed in the lock file."""

        self._check_index(index)
        return self.completed_mask()[index]

    # -- state transitions --------------------------------------------------

    def mark_running(self, index: int) -> dict[str, object]:
        """Record one point as running and persist the lock."""

        self._check_index(index)
        lock = self._fresh_lock()
        for point in _mutable_point_list(lock):
            if _safe_int(point.get("index", -1)) != index:
                continue
            if point.get("status") == "completed":
                raise ValueError(f"runner point {index} is already completed")
            point["status"] = "running"
            point["started_at"] = _utc_now()
            point["failure"] = None
            lock["updated_at"] = _utc_now()
        self.save_lock(lock)
        return lock

    def mark_completed(
        self,
        index: int,
        *,
        result_payload: Mapping[str, object],
    ) -> dict[str, object]:
        """Persist one point's result file and mark it completed in the lock."""

        self._check_index(index)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        result_path = self._result_path(index)
        _write_json_atomic(dict(result_payload), result_path)
        lock = self._fresh_lock()
        for point in _mutable_point_list(lock):
            if _safe_int(point.get("index", -1)) != index:
                continue
            if point.get("status") == "completed":
                raise ValueError(f"runner point {index} is already completed")
            point["status"] = "completed"
            point["result_path"] = str(result_path)
            point["finished_at"] = _utc_now()
            point["failure"] = None
            lock["updated_at"] = _utc_now()
        self.save_lock(lock)
        return lock

    def mark_failed(self, index: int, *, error: str) -> dict[str, object]:
        """Record one point as failed (kept pending-eligible on re-run)."""

        self._check_index(index)
        lock = self._fresh_lock()
        for point in _mutable_point_list(lock):
            if _safe_int(point.get("index", -1)) != index:
                continue
            if point.get("status") == "completed":
                raise ValueError(f"runner point {index} is already completed")
            point["status"] = "failed"
            point["finished_at"] = _utc_now()
            point["failure"] = {
                "error_type": "RunnerPointError",
                "message": str(error),
                "recoverable": True,
            }
            lock["updated_at"] = _utc_now()
        self.save_lock(lock)
        return lock

    # -- execution ----------------------------------------------------------

    def run_pending(
        self,
        run_point_fn: Callable[[int, Any], Mapping[str, Any]],
    ) -> list[dict[str, object]]:
        """Execute every not-yet-completed point; completed points are skipped.

        ``run_point_fn(index, value)`` runs one point and returns a
        JSON-serializable mapping (e.g. canonical-output observables); the
        mapping is persisted to ``results/point_NNNN.json``.  Exceptions are
        recorded as failed in the lock and re-raised after bookkeeping.
        """

        executed: list[dict[str, object]] = []
        for index in self.pending_indices():
            self.mark_running(index)
            try:
                payload = run_point_fn(index, self.points[index])
                if not isinstance(payload, Mapping):
                    raise TypeError(f"run_point_fn for point {index} must return a mapping")
                self.mark_completed(index, result_payload=payload)
                executed.append({"index": index, "status": "completed", "payload": dict(payload)})
            except Exception as exc:  # pragma: no cover - defensive bookkeeping.
                self.mark_failed(index, error=f"{type(exc).__name__}: {exc}")
                raise
        return executed

    # -- internals ----------------------------------------------------------

    def _fresh_lock(self) -> dict[str, object]:
        existing = self.load_lock()
        now = _utc_now()
        return {
            "kind": "model_runner_lock",
            "lock_version": 1,
            "grid_type": self.grid_type,
            "created_at": existing.get("created_at", now) if existing is not None else now,
            "updated_at": now,
            "metadata": self.metadata,
            "points": self._lock_points(existing),
        }

    def _result_path(self, index: int) -> Path:
        return self.results_dir / f"point_{index:04d}.json"

    def _check_index(self, index: int) -> None:
        if not isinstance(index, int) or not 0 <= index < len(self.points):
            raise IndexError(
                f"runner point index {index} out of range for {len(self.points)} points"
            )


def _mutable_point_list(lock_payload: dict[str, object]) -> list[dict[str, object]]:
    """Mutable view of a model-runner lock's ``points`` list."""

    raw_points = lock_payload.get("points")
    if not isinstance(raw_points, list):
        raise TypeError("model runner lock must contain a `points` list")
    mutable_points: list[dict[str, object]] = []
    for index, point in enumerate(raw_points):
        if not isinstance(point, dict):
            raise TypeError(f"model runner lock point {index} must be a mutable mapping")
        mutable_points.append(point)
    return mutable_points


def _finite_number(value: float) -> bool:
    try:
        return float(value) == float(value) and abs(float(value)) != float("inf")
    except (TypeError, ValueError):
        return False


__all__ = [
    "BatchCaseStatus",
    "BatchPaths",
    "ModelRunner",
    "build_batch_input_fingerprint",
    "build_batch_result_index",
    "build_batch_result_records",
    "build_batch_summary",
    "build_log_pressure_grid",
    "build_runner_grid",
    "build_uniform_inverse_temperature_grid",
    "finalize_case",
    "initialize_batch_lock",
    "load_batch_map",
    "load_existing_batch_result_index",
    "load_batch_status",
    "load_existing_batch_lock",
    "mark_case_running",
    "normalize_batch_map",
    "reconcile_running_cases",
    "resolve_batch_paths",
    "runnable_case_indices",
    "write_batch_result_collation",
    "write_batch_input_snapshot",
    "write_batch_lock",
    "write_batch_result_index",
    "write_batch_summary",
]
