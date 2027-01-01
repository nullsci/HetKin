"""HetKin CLI — the ``batch`` command group."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import contextlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import sys
import time
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from hetkin.cli._bootstrap import (
    _BATCH_RERUN_SELECTABLE_STATUSES,
    _register_batch_run_arguments,
    _required_float,
    _required_int,
)
import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    from hetkin.cli._shared import (
        BatchCaseStatus,
        HetkinCarOverrides,
        ProblemDefinition,
    )


def _attach_case_source_import_context(
    failure: dict[str, object],
    *,
    batch_map: Mapping[str, object],
    case_payload: Mapping[str, object],
) -> dict[str, object]:
    enriched = dict(failure)
    enriched.update(_case_source_import_context(batch_map, case_payload))
    return enriched


def _batch_case_result_failed(case_result: Mapping[str, object]) -> bool:
    return (
        _coerce_batch_case_status(case_result.get("status")) is not _shared.BatchCaseStatus.PASSED
    )


def _batch_case_state(lock: Mapping[str, object], case_index: int) -> dict[str, object]:
    raw_cases = lock.get("cases")
    if not isinstance(raw_cases, list) or case_index >= len(raw_cases):
        raise ValueError(f"batch lock case index {case_index} is out of range")
    case_state = raw_cases[case_index]
    if not isinstance(case_state, Mapping):
        raise TypeError(f"batch lock case at index {case_index} must be a mapping")
    return dict(case_state)


def _batch_failure_from_execution_summary(
    summary: Mapping[str, object],
) -> dict[str, object] | None:
    failure = summary.get("failure")
    if isinstance(failure, Mapping):
        return dict(failure)

    output_error = summary.get("canonical_output_error")
    if isinstance(output_error, str) and output_error:
        return {
            "error_type": "ExecutionOutputAdapterError",
            "message": output_error,
            "recoverable": True,
            "status_code": "batch.case.output_adapter_failed",
            "failure_stage": "output",
            "remediation_hint": (
                "Inspect the execution summary and output adapter constraints, then rerun the "
                "case after fixing the schema/output mismatch."
            ),
        }

    status = str(summary.get("status", ""))
    if status == _shared.ExecutionStatus.NOT_CONVERGED.value:
        return {
            "error_type": "NotConverged",
            "message": "execution finished without convergence",
            "recoverable": True,
            "status_code": "batch.case.not_converged",
            "failure_stage": "run",
            "remediation_hint": (
                "Inspect solver tolerances, initial state, and kinetics, then rerun the case "
                "with `hetkin batch run --retry-failed`."
            ),
        }
    if status == _shared.ExecutionStatus.FAILED.value:
        return {
            "error_type": "ExecutionFailed",
            "message": "execution returned failed without a structured failure payload",
            "recoverable": True,
            "status_code": "batch.case.execution_failed",
            "failure_stage": "run",
            "remediation_hint": (
                "Inspect the case summary and rerun the failed case after fixing the input."
            ),
        }
    return None


def _batch_multiprocessing_context() -> Any:
    try:
        return mp.get_context("spawn")
    except ValueError:  # pragma: no cover - non-POSIX fallback.
        return mp.get_context()


def _batch_rerun_reason(
    *,
    resume: bool,
    retry_failed: bool,
    selected_case_ids: tuple[str, ...] | None,
) -> str:
    if resume:
        return "resume_selected_cases" if selected_case_ids is not None else "resume"
    if retry_failed:
        return "retry_failed_selected_cases" if selected_case_ids is not None else "retry_failed"
    if selected_case_ids is not None:
        return "selected_cases"
    return "all_cases"


def _close_worker_queue(worker: Mapping[str, object]) -> None:
    queue = worker.get("queue")
    if queue is None:
        return
    close_fn = getattr(queue, "close", None)
    if callable(close_fn):
        close_fn()
    join_thread = getattr(queue, "join_thread", None)
    if callable(join_thread):
        join_thread()


def _drain_worker_queue(queue: Any, *, timeout_s: float = 1.0) -> object:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return queue.get_nowait()
        except Empty:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise
            try:
                return queue.get(timeout=min(remaining, 0.1))
            except Empty:
                pass


def _case_result_from_worker(worker: Mapping[str, object]) -> dict[str, object]:
    queue = worker.get("queue")
    if queue is None or not hasattr(queue, "get"):
        raise TypeError("batch worker queue is missing")
    queue_handle = cast(Any, queue)
    process = worker.get("process")
    try:
        if "prefetched_payload" in worker:
            payload = worker["prefetched_payload"]
        else:
            payload = _drain_worker_queue(queue_handle, timeout_s=1.0)
    except Empty:
        exitcode = process.exitcode if _is_batch_process(process) else None
        return _worker_crash_batch_case_result(
            case_payload=_mapping_worker_field(worker, "case_payload"),
            case_state=_mapping_worker_field(worker, "case_state"),
            message=f"batch worker exited without returning a result (exitcode={exitcode})",
        )
    if not isinstance(payload, Mapping):
        return _worker_crash_batch_case_result(
            case_payload=_mapping_worker_field(worker, "case_payload"),
            case_state=_mapping_worker_field(worker, "case_state"),
            message="batch worker returned a non-mapping result payload",
        )
    if bool(payload.get("ok")) and isinstance(payload.get("case_result"), Mapping):
        return _shared._copy_string_object_mapping(payload["case_result"])
    return _worker_crash_batch_case_result(
        case_payload=_mapping_worker_field(worker, "case_payload"),
        case_state=_mapping_worker_field(worker, "case_state"),
        message=str(payload.get("message", "batch worker failed")),
        error_type=str(payload.get("error_type", "BatchWorkerError")),
    )


def _case_runtime_options(case_payload: Mapping[str, object]) -> dict[str, object]:
    polarization = case_payload.get("polarization")
    if isinstance(polarization, Mapping):
        return dict(polarization)
    return {}


def _case_source_import_context(
    batch_map: Mapping[str, object],
    case_payload: Mapping[str, object],
) -> dict[str, object]:
    source_import: dict[str, object] = {}
    source = batch_map.get("source")
    if isinstance(source, Mapping):
        for field_name in (
            "input_path",
            "source_format",
            "source_files",
            "compile_probe",
            "loss_report",
        ):
            if field_name in source and source[field_name] is not None:
                source_import[field_name] = source[field_name]
    descriptor_point = case_payload.get("descriptor_point")
    if isinstance(descriptor_point, Mapping):
        source_import["descriptor_point"] = dict(descriptor_point)
    summary = _shared.summarize_import_losses(source_import)
    response: dict[str, object] = {}
    if source_import:
        response["source_import"] = source_import
    if _required_int(summary.get("entry_count", 0), field_name="entry_count") > 0:
        response["source_import_loss_summary"] = summary
    compile_probe = source_import.get("compile_probe")
    if isinstance(compile_probe, Mapping):
        response["source_compile_probe"] = dict(compile_probe)
    return response


def _coerce_batch_case_status(raw_status: object) -> BatchCaseStatus:
    if isinstance(raw_status, _shared.BatchCaseStatus):
        return raw_status
    if isinstance(raw_status, str):
        return _shared.BatchCaseStatus(raw_status)
    raise ValueError(f"invalid batch case status {raw_status!r}")


def _execute_batch_case(
    *,
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    write_figures: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    map_kind = str(batch_map.get("map_kind", ""))
    if map_kind == "electrochem_polarization_batch":
        return _execute_polarization_batch_case(
            batch_map=batch_map,
            batch_input_path=batch_input_path,
            case_payload=case_payload,
            case_state=case_state,
            write_figures=write_figures,
            figure_format=figure_format,
        )
    if map_kind in {
        "meanfield_descriptor_batch",
        "meanfield_thermo_descriptor_batch",
        "explicit_case_batch",
        "parameter_sweep_batch",
        "sensitivity_batch",
    }:
        return _execute_problem_batch_case(
            batch_map=batch_map,
            batch_input_path=batch_input_path,
            case_payload=case_payload,
            case_state=case_state,
            write_figures=write_figures,
            figure_format=figure_format,
        )
    raise ValueError(f"unsupported batch map kind {map_kind!r}")


def _execute_batch_case_worker(
    *,
    queue: Any,
    batch_map: Mapping[str, object],
    batch_input_path: str,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    write_figures: bool,
    figure_format: str | None = None,
) -> None:
    try:
        case_result = _execute_batch_case(
            batch_map=batch_map,
            batch_input_path=Path(batch_input_path),
            case_payload=case_payload,
            case_state=case_state,
            write_figures=write_figures,
            figure_format=figure_format,
        )
        queue.put({"ok": True, "case_result": _serialize_batch_case_result(case_result)})
    except Exception as exc:  # pragma: no cover - subprocess defensive path.
        queue.put(
            {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )


def _execute_batch_cases(
    *,
    lock: dict[str, object],
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    cases: list[object],
    case_indices: list[int],
    paths: Any,
    write_figures: bool,
    worker_count: int,
    case_timeout_s: float | None,
    fail_fast: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    if worker_count == 1 and case_timeout_s is None:
        return _execute_batch_cases_serial(
            lock=lock,
            batch_map=batch_map,
            batch_input_path=batch_input_path,
            cases=cases,
            case_indices=case_indices,
            paths=paths,
            write_figures=write_figures,
            fail_fast=fail_fast,
            figure_format=figure_format,
        )
    return _execute_batch_cases_with_workers(
        lock=lock,
        batch_map=batch_map,
        batch_input_path=batch_input_path,
        cases=cases,
        case_indices=case_indices,
        paths=paths,
        write_figures=write_figures,
        worker_count=worker_count,
        case_timeout_s=case_timeout_s,
        fail_fast=fail_fast,
        figure_format=figure_format,
    )


def _execute_batch_cases_serial(
    *,
    lock: dict[str, object],
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    cases: list[object],
    case_indices: list[int],
    paths: Any,
    write_figures: bool,
    fail_fast: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    for case_index in case_indices:
        lock, case_payload, case_state = _mark_batch_case_started(
            lock=lock,
            cases=cases,
            case_index=case_index,
            paths=paths,
        )
        case_result = _execute_batch_case(
            batch_map=batch_map,
            batch_input_path=batch_input_path,
            case_payload=case_payload,
            case_state=case_state,
            write_figures=write_figures,
            figure_format=figure_format,
        )
        lock = _finalize_batch_case_result(
            lock=lock,
            case_index=case_index,
            case_result=case_result,
            paths=paths,
        )
        if fail_fast and _batch_case_result_failed(case_result):
            lock["stopped_early"] = True
            _write_batch_state(lock, paths)
            break
    return lock


def _execute_batch_cases_with_workers(
    *,
    lock: dict[str, object],
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    cases: list[object],
    case_indices: list[int],
    paths: Any,
    write_figures: bool,
    worker_count: int,
    case_timeout_s: float | None,
    fail_fast: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    multiprocessing_context = _batch_multiprocessing_context()
    pending_indices = list(case_indices)
    active: dict[int, dict[str, object]] = {}
    saw_failure = False
    prev_preallocate = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    if worker_count > 1 and prev_preallocate is None:
        # Prevent concurrent spawned workers from each preallocating 75% GPU VRAM.
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    try:
        while pending_indices or active:
            while (
                pending_indices and len(active) < worker_count and not (fail_fast and saw_failure)
            ):
                case_index = pending_indices.pop(0)
                lock, case_payload, case_state = _mark_batch_case_started(
                    lock=lock,
                    cases=cases,
                    case_index=case_index,
                    paths=paths,
                )
                queue = multiprocessing_context.Queue()
                process = multiprocessing_context.Process(
                    target=_execute_batch_case_worker,
                    kwargs={
                        "queue": queue,
                        "batch_map": dict(batch_map),
                        "batch_input_path": str(batch_input_path),
                        "case_payload": case_payload,
                        "case_state": case_state,
                        "write_figures": write_figures,
                        "figure_format": figure_format,
                    },
                )
                process.start()
                if process.pid is not None:
                    lock_cases = lock.get("cases")
                    if isinstance(lock_cases, list) and isinstance(lock_cases[case_index], dict):
                        lock_cases[case_index]["pid"] = int(process.pid)
                    _write_batch_state(lock, paths)
                active[case_index] = {
                    "process": process,
                    "queue": queue,
                    "started_at": time.monotonic(),
                    "case_payload": case_payload,
                    "case_state": case_state,
                }

            if not active:
                break

            finalized_any = False
            now = time.monotonic()
            for case_index, worker in list(active.items()):
                process = worker["process"]
                if not _is_batch_process(process):
                    raise TypeError("batch worker process handle is invalid")
                queue = cast(Any, worker.get("queue"))
                if "prefetched_payload" not in worker and queue is not None:
                    with contextlib.suppress(Empty):
                        worker["prefetched_payload"] = queue.get_nowait()
                started_at = _required_float(
                    worker.get("started_at"), field_name="batch worker started_at"
                )
                timeout_value = 0.0 if case_timeout_s is None else case_timeout_s
                timed_out = case_timeout_s is not None and now - started_at > timeout_value
                has_payload = "prefetched_payload" in worker
                if process.is_alive() and not timed_out and not has_payload:
                    continue
                if timed_out and process.is_alive() and not has_payload:
                    _terminate_batch_worker(process)
                    case_result = _timeout_batch_case_result(
                        case_payload=_mapping_worker_field(worker, "case_payload"),
                        case_state=_mapping_worker_field(worker, "case_state"),
                        timeout_s=timeout_value,
                    )
                else:
                    case_result = _case_result_from_worker(worker)
                    process.join(timeout=5.0)
                    if process.is_alive():
                        _terminate_batch_worker(process)
                _close_worker_queue(worker)
                lock = _finalize_batch_case_result(
                    lock=lock,
                    case_index=case_index,
                    case_result=case_result,
                    paths=paths,
                )
                saw_failure = saw_failure or _batch_case_result_failed(case_result)
                del active[case_index]
                finalized_any = True

            if fail_fast and saw_failure and pending_indices:
                lock["stopped_early"] = True
                pending_indices.clear()
                _write_batch_state(lock, paths)

            if not finalized_any and active:
                time.sleep(0.05)
    finally:
        for worker in active.values():
            process = worker.get("process")
            if _is_batch_process(process) and process.is_alive():
                _terminate_batch_worker(process)
            _close_worker_queue(worker)
        if prev_preallocate is None and "XLA_PYTHON_CLIENT_PREALLOCATE" in os.environ:
            del os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]
    return lock


def _execute_polarization_batch_case(
    *,
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    write_figures: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    problem: ProblemDefinition | None = None
    polarization = case_payload.get("polarization")
    if not isinstance(polarization, Mapping):
        raise ValueError("polarization batch case requires a `polarization` mapping")
    try:
        problem = _load_case_problem(
            case_payload,
            batch_input_path=batch_input_path,
        )
        return _run_polarization_case_outputs(
            problem,
            polarization=polarization,
            summary_path=Path(str(case_state["summary_path"])),
            result_path=Path(str(case_state["result_path"])),
            artifacts_dir=Path(str(case_state["artifacts_dir"])),
            write_figures=write_figures,
            run_label=str(case_payload.get("case_id")),
            figure_format=figure_format,
        )
    except Exception as exc:
        failure = _structured_failure_payload(
            exc,
            status_code="batch.polarization.execution_failed",
            stage="batch",
            remediation_hint=(
                "Inspect the polarization window, electrochemical conditions, and "
                "source problem before retrying the failed case."
            ),
        )
        failure = _attach_case_source_import_context(
            failure,
            batch_map=batch_map,
            case_payload=case_payload,
        )
        summary_path = Path(str(case_state["summary_path"]))
        _write_failure_case_summary(
            summary_path,
            problem=problem,
            failure=failure,
            run_label=str(case_payload.get("case_id")),
            runtime_options=dict(polarization),
        )
        return {
            "status": _shared.BatchCaseStatus.FAILED,
            "execution_status": _shared.ExecutionStatus.FAILED.value,
            "summary_path": str(summary_path),
            "result_path": None,
            "artifacts_dir": None,
            "failure": failure,
        }


def _execute_problem_batch_case(
    *,
    batch_map: Mapping[str, object],
    batch_input_path: Path,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    write_figures: bool,
    figure_format: str | None = None,
) -> dict[str, object]:
    problem: ProblemDefinition | None = None
    try:
        problem = _load_case_problem(
            case_payload,
            batch_input_path=batch_input_path,
        )
        return _run_problem_to_case_outputs(
            problem,
            summary_path=Path(str(case_state["summary_path"])),
            result_path=Path(str(case_state["result_path"])),
            artifacts_dir=Path(str(case_state["artifacts_dir"])),
            write_figures=write_figures,
            run_label=str(case_payload.get("case_id")),
            figure_format=figure_format,
        )
    except Exception as exc:
        failure = _structured_failure_payload(
            exc,
            status_code="batch.case.execution_failed",
            stage="batch",
            remediation_hint=(
                "Inspect the case summary and source problem, then rerun "
                "`hetkin batch run --retry-failed` after fixing the input."
            ),
        )
        failure = _attach_case_source_import_context(
            failure,
            batch_map=batch_map,
            case_payload=case_payload,
        )
        summary_path = Path(str(case_state["summary_path"]))
        _write_failure_case_summary(
            summary_path,
            problem=problem,
            failure=failure,
            run_label=str(case_payload.get("case_id")),
            runtime_options={},
        )
        return {
            "status": _shared.BatchCaseStatus.FAILED,
            "execution_status": _shared.ExecutionStatus.FAILED.value,
            "summary_path": str(summary_path),
            "result_path": None,
            "artifacts_dir": None,
            "failure": failure,
        }


def _finalize_batch_case_result(
    *,
    lock: dict[str, object],
    case_index: int,
    case_result: Mapping[str, object],
    paths: Any,
) -> dict[str, object]:
    status = _coerce_batch_case_status(case_result.get("status"))
    raw_failure = case_result.get("failure")
    failure = dict(raw_failure) if isinstance(raw_failure, Mapping) else None
    lock = _shared.finalize_case(
        lock,
        case_index,
        status=status,
        execution_status=_optional_str(case_result.get("execution_status")),
        summary_path=_optional_str(case_result.get("summary_path")),
        result_path=_optional_str(case_result.get("result_path")),
        artifacts_dir=_optional_str(case_result.get("artifacts_dir")),
        failure=failure,
    )
    _write_batch_state(lock, paths)
    return lock


def _handle_batch_rerun_map_command(args: argparse.Namespace) -> int:
    source_path = Path(args.path)
    output_path = Path(args.output)
    try:
        batch_status = _shared.load_batch_status(source_path)
        source_batch_map_path, batch_map = _load_batch_map_from_batch_status(
            batch_status,
            source_path=source_path,
        )
        status_filter = _resolve_batch_rerun_status_filter(args.statuses)
        rerun_map, response = _materialize_batch_rerun_map(
            batch_map=batch_map,
            batch_status=batch_status,
            source_path=source_path,
            source_batch_map_path=source_batch_map_path,
            status_filter=status_filter,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if rerun_map is None:
        print(json.dumps(response, indent=2, sort_keys=True))
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rerun_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    response["output_path"] = str(output_path)
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


def _handle_batch_run_command(args: argparse.Namespace) -> int:
    if args.resume and args.retry_failed:
        print("--resume and --retry-failed are mutually exclusive", file=sys.stderr)
        return 2
    worker_count = _required_int(args.workers, field_name="workers")
    if worker_count <= 0:
        print("--workers must be >= 1", file=sys.stderr)
        return 2
    case_timeout_s = (
        None
        if args.case_timeout_s is None
        else _required_float(args.case_timeout_s, field_name="case_timeout_s")
    )
    if case_timeout_s is not None and case_timeout_s <= 0.0:
        print("--case-timeout-s must be > 0", file=sys.stderr)
        return 2

    input_path = Path(args.input)
    try:
        batch_map = _shared.load_batch_map(input_path)
        paths = _shared.resolve_batch_paths(input_path, output_dir=args.output_dir)
        existing_lock = _shared.load_existing_batch_lock(paths.lock_path)
        existing_result_index = _shared.load_existing_batch_result_index(paths.result_index_path)
        lock = _shared.initialize_batch_lock(
            batch_map,
            input_path=input_path,
            paths=paths,
            existing_lock=existing_lock,
            existing_result_index=existing_result_index,
            resume=bool(args.resume),
            retry_failed=bool(args.retry_failed),
        )
        selected_case_ids = _resolve_selected_batch_case_ids(
            cli_case_ids=args.case_ids,
            case_id_file=args.case_id_file,
        )
        case_indices = _shared.runnable_case_indices(
            lock,
            resume=bool(args.resume),
            retry_failed=bool(args.retry_failed),
            selected_case_ids=selected_case_ids,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    cases = batch_map.get("cases")
    if not isinstance(cases, list):
        print("batch map requires a `cases` list", file=sys.stderr)
        return 2

    selected_case_id_list = [
        str(cases[index].get("case_id", f"case_{index:04d}")) for index in case_indices
    ]
    lock["selected_case_count"] = len(case_indices)
    lock["selected_case_ids"] = selected_case_id_list
    lock["rerun_reason"] = _batch_rerun_reason(
        resume=bool(args.resume),
        retry_failed=bool(args.retry_failed),
        selected_case_ids=selected_case_ids,
    )
    lock["worker_count"] = worker_count
    lock["case_timeout_s"] = case_timeout_s
    lock["fail_fast"] = bool(args.fail_fast)
    lock["stopped_early"] = False

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        _shared.write_batch_input_snapshot(batch_map, paths.input_snapshot_path)
        _shared.write_batch_result_index(lock, paths.result_index_path)
        _shared.write_batch_lock(lock, paths.lock_path)
        _shared.write_batch_summary(lock, paths.summary_path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"could not persist initial batch state: {exc}", file=sys.stderr)
        return 2
    try:
        lock = _execute_batch_cases(
            lock=lock,
            batch_map=batch_map,
            batch_input_path=input_path,
            cases=cases,
            case_indices=case_indices,
            paths=paths,
            write_figures=bool(args.write_figures),
            worker_count=worker_count,
            case_timeout_s=case_timeout_s,
            fail_fast=bool(args.fail_fast),
            figure_format=getattr(args, "figure_format", None),
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"batch execution or state persistence failed: {exc}", file=sys.stderr)
        return 2

    try:
        _shared.write_batch_result_collation(
            lock,
            jsonl_path=paths.results_jsonl_path,
            table_csv_path=paths.table_csv_path,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"could not write batch result collation: {exc}", file=sys.stderr)
        return 2
    summary = _shared.build_batch_summary(lock)
    summary["lock_path"] = str(paths.lock_path)
    summary["result_index_path"] = str(paths.result_index_path)
    summary["summary_path"] = str(paths.summary_path)
    summary["results_jsonl_path"] = str(paths.results_jsonl_path)
    summary["table_csv_path"] = str(paths.table_csv_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    raw_status_counts = summary.get("status_counts")
    status_counts = raw_status_counts if isinstance(raw_status_counts, Mapping) else {}
    if (
        _required_int(
            status_counts.get(_shared.BatchCaseStatus.FAILED.value, 0),
            field_name="status_counts.failed",
        )
        > 0
    ):
        return 1
    if (
        _required_int(
            status_counts.get(_shared.BatchCaseStatus.INCOMPLETE.value, 0),
            field_name="status_counts.incomplete",
        )
        > 0
    ):
        return 1
    return 0


def _handle_batch_status_command(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        payload = _shared.load_batch_status(path)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "kind": "unreadable",
                    "issues": [f"{type(exc).__name__}: {exc}"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps(payload, indent=2, sort_keys=True))
    status_counts = payload.get("status_counts")
    if not isinstance(status_counts, dict):
        return 2
    if (
        _required_int(
            status_counts.get(_shared.BatchCaseStatus.FAILED.value, 0),
            field_name="status_counts.failed",
        )
        > 0
    ):
        return 1
    if (
        _required_int(
            status_counts.get(_shared.BatchCaseStatus.INCOMPLETE.value, 0),
            field_name="status_counts.incomplete",
        )
        > 0
    ):
        return 1
    return 0


def _handle_dataset_build_command(args: argparse.Namespace) -> int:
    from hetkin.ml.datasets import build_dataset_from_batch

    try:
        result = build_dataset_from_batch(
            args.source,
            args.output,
            split_strategy=str(getattr(args, "split_strategy", "random")),
            include_failed=not bool(args.passed_only),
            seed=_required_int(args.seed, field_name="seed"),
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload = {
        "kind": "hetkin_ml_dataset_build",
        "output_dir": str(result.output_dir),
        "dataset_path": str(result.dataset_path),
        "schema_path": str(result.schema_path),
        "summary_path": str(result.summary_path),
        "dataset_card_path": str(result.dataset_card_path),
        "split_paths": {name: str(path) for name, path in result.split_paths.items()},
        "dataset_hash": result.dataset_hash,
        "row_count": result.row_count,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_dataset_split_command(args: argparse.Namespace) -> int:
    from hetkin.ml.datasets import write_dataset_splits

    try:
        paths = write_dataset_splits(
            args.dataset,
            strategy=str(args.strategy),
            seed=_required_int(args.seed, field_name="seed"),
            output_dir=args.output_dir,
            holdout_value=args.holdout_value,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    payload = {
        "kind": "hetkin_ml_dataset_split",
        "strategy": str(args.strategy),
        "paths": {name: str(path) for name, path in paths.items()},
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_dataset_summarize_command(args: argparse.Namespace) -> int:
    from hetkin.ml.datasets import summarize_dataset

    try:
        payload = summarize_dataset(args.dataset)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _is_batch_process(value: object) -> TypeGuard[mp.Process]:
    return isinstance(value, mp.Process)


def _load_batch_case_id_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    case_ids: list[str] = []
    for _line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        case_ids.append(stripped)
    if not case_ids:
        raise ValueError(f"{path} does not contain any batch case ids")
    return case_ids


def _load_batch_map_from_batch_status(
    batch_status: Mapping[str, object],
    *,
    source_path: Path,
) -> tuple[Path, dict[str, object]]:
    candidate_paths: list[Path] = []
    source_output_dir = source_path if source_path.is_dir() else source_path.parent
    candidate_paths.append(source_output_dir / "batch.input.json")
    for field_name in ("input_snapshot_path", "input_path"):
        raw_path = batch_status.get(field_name)
        if isinstance(raw_path, str) and raw_path.strip():
            candidate_paths.append(Path(raw_path))

    tried_paths: list[str] = []
    seen_paths: set[Path] = set()
    for candidate_path in candidate_paths:
        if candidate_path in seen_paths:
            continue
        seen_paths.add(candidate_path)
        tried_paths.append(str(candidate_path))
        if candidate_path.is_file():
            return candidate_path, _shared.load_batch_map(candidate_path)

    joined = ", ".join(tried_paths)
    raise FileNotFoundError(
        f"batch rerun-map requires a readable original batch map snapshot; tried: {joined}"
    )


def _load_case_problem(
    case_payload: Mapping[str, object],
    *,
    batch_input_path: Path,
) -> ProblemDefinition:
    explicit_runtime = case_payload.get("runtime_path")
    overrides: HetkinCarOverrides | None = None
    if isinstance(explicit_runtime, str) and explicit_runtime.strip():
        overrides = _shared.load_runtime_overrides(
            _resolve_batch_relative_path(explicit_runtime, batch_input_path=batch_input_path),
        )

    inline_problem = case_payload.get("problem")
    if isinstance(inline_problem, Mapping):
        problem = _load_problem_from_mapping_payload(inline_problem)
        if overrides is not None:
            return _shared.merge_problem_with_runtime_overrides(problem, overrides)
        return problem

    locator = case_payload.get("problem_path", case_payload.get("path"))
    if not isinstance(locator, str) or not locator.strip():
        raise ValueError("batch case requires inline `problem` or `problem_path`")
    source_path = _resolve_batch_relative_path(locator, batch_input_path=batch_input_path)
    resolved_input_path = _shared._resolve_problem_input_path(source_path)
    return _shared._load_problem_with_runtime_overrides(
        resolved_input_path,
        overrides=overrides,
    )


def _load_problem_from_mapping_payload(payload: Mapping[str, object]) -> ProblemDefinition:
    return _shared.load_problem_definition(dict(payload))


def _mapping_worker_field(worker: Mapping[str, object], field_name: str) -> dict[str, object]:
    value = worker.get(field_name)
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _mark_batch_case_started(
    *,
    lock: dict[str, object],
    cases: list[object],
    case_index: int,
    paths: Any,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    if case_index >= len(cases):
        raise ValueError(f"batch case index {case_index} is out of range")
    case_payload = cases[case_index]
    if not isinstance(case_payload, Mapping):
        raise TypeError(f"batch case at index {case_index} must be a mapping")
    lock = _shared.mark_case_running(lock, case_index)
    _write_batch_state(lock, paths)
    case_state = _batch_case_state(lock, case_index)
    return lock, dict(case_payload), case_state


def _materialize_batch_rerun_map(
    *,
    batch_map: Mapping[str, object],
    batch_status: Mapping[str, object],
    source_path: Path,
    source_batch_map_path: Path,
    status_filter: tuple[str, ...],
) -> tuple[dict[str, object] | None, dict[str, object]]:
    raw_cases = batch_map.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("batch map requires a `cases` list")

    status_cases = batch_status.get("cases")
    if not isinstance(status_cases, list):
        raise TypeError("batch status payload must contain a `cases` list")

    status_by_case_id: dict[str, dict[str, object]] = {}
    for index, raw_case in enumerate(status_cases):
        if not isinstance(raw_case, Mapping):
            raise TypeError(f"batch status case at index {index} must be a mapping")
        case_id = str(raw_case.get("case_id", f"case_{index:04d}")).strip()
        status_by_case_id[case_id] = dict(raw_case)

    selected_cases: list[dict[str, object]] = []
    selected_case_ids: list[str] = []
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, Mapping):
            raise TypeError(f"batch case at index {index} must be a mapping")
        case = dict(raw_case)
        case_id = str(case.get("case_id", f"case_{index:04d}")).strip()
        status_case = status_by_case_id.get(case_id)
        if status_case is None:
            raise ValueError(
                "batch rerun-map status payload is missing case_id "
                f"{case_id!r} from the source batch map"
            )
        case_status = str(status_case.get("status", _shared.BatchCaseStatus.PENDING.value)).strip()
        if case_status not in status_filter:
            continue
        selected_cases.append(case)
        selected_case_ids.append(case_id)

    response: dict[str, object] = {
        "kind": "batch_rerun_map",
        "map_kind": batch_map.get("map_kind"),
        "selected_case_count": len(selected_case_ids),
        "selected_case_ids": selected_case_ids,
        "source_batch_id": batch_status.get("batch_id"),
        "source_batch_map_path": str(source_batch_map_path),
        "source_output_dir": batch_status.get("output_dir"),
        "source_path": str(source_path),
        "source_result_index_path": batch_status.get("result_index_path"),
        "status_filter": list(status_filter),
    }
    if not selected_cases:
        response["message"] = "no batch cases matched the requested rerun-map status filter"
        return None, response

    rerun_map = dict(batch_map)
    rerun_map["case_count"] = len(selected_cases)
    rerun_map["cases"] = selected_cases
    rerun_map["selection"] = {
        "kind": "batch_rerun_selection",
        "source_batch_id": batch_status.get("batch_id"),
        "source_batch_map_path": str(source_batch_map_path),
        "source_output_dir": batch_status.get("output_dir"),
        "source_path": str(source_path),
        "source_result_index_path": batch_status.get("result_index_path"),
        "status_filter": list(status_filter),
        "selected_case_count": len(selected_case_ids),
        "selected_case_ids": selected_case_ids,
    }
    return rerun_map, response


def _normalize_cli_case_ids(case_ids: list[str]) -> tuple[str, ...]:
    normalized_case_ids: list[str] = []
    seen_case_ids: set[str] = set()
    for raw_case_id in case_ids:
        case_id = str(raw_case_id).strip()
        if not case_id:
            raise ValueError("batch case ids must not be empty")
        if case_id in seen_case_ids:
            continue
        seen_case_ids.add(case_id)
        normalized_case_ids.append(case_id)
    if not normalized_case_ids:
        raise ValueError("batch case ids must not be empty")
    return tuple(normalized_case_ids)


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _resolve_batch_relative_path(raw_path: str | Path, *, batch_input_path: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return batch_input_path.parent / candidate


def _resolve_batch_rerun_status_filter(raw_statuses: list[str] | None) -> tuple[str, ...]:
    if not raw_statuses:
        return (
            _shared.BatchCaseStatus.FAILED.value,
            _shared.BatchCaseStatus.INCOMPLETE.value,
        )

    normalized_statuses: list[str] = []
    seen_statuses: set[str] = set()
    for raw_status in raw_statuses:
        status = str(raw_status).strip()
        if not status:
            raise ValueError("batch rerun-map statuses must not be empty")
        if status not in _BATCH_RERUN_SELECTABLE_STATUSES:
            supported = ", ".join(_BATCH_RERUN_SELECTABLE_STATUSES)
            raise ValueError(
                f"unsupported batch rerun-map status {status!r}; expected one of: {supported}"
            )
        if status in seen_statuses:
            continue
        seen_statuses.add(status)
        normalized_statuses.append(status)
    return tuple(normalized_statuses)


def _resolve_selected_batch_case_ids(
    *,
    cli_case_ids: list[str] | None,
    case_id_file: str | None,
) -> tuple[str, ...] | None:
    selected_case_ids: list[str] = []
    if cli_case_ids:
        selected_case_ids.extend(cli_case_ids)
    if case_id_file is not None:
        selected_case_ids.extend(_load_batch_case_id_file(Path(case_id_file)))
    if not selected_case_ids:
        return None
    return _normalize_cli_case_ids(selected_case_ids)


def _run_polarization_case_outputs(
    problem: ProblemDefinition,
    *,
    polarization: Mapping[str, object],
    summary_path: Path,
    result_path: Path,
    artifacts_dir: Path,
    write_figures: bool,
    run_label: str | None,
    figure_format: str | None = None,
) -> dict[str, object]:
    payload, polarization_result, fit = _run_polarization_payload(
        problem, polarization=polarization
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written_artifacts: list[dict[str, object]] = []
    written_artifacts_dir: str | None = None
    if write_figures:
        import matplotlib.pyplot as plt

        from hetkin.plots import plot_polarization, plot_tafel

        resolved_format = figure_format or "png"
        suffix = f".{resolved_format}"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        polarization_fig_path = artifacts_dir / f"polarization{suffix}"
        figure = plot_polarization(polarization_result, filepath=polarization_fig_path)
        plt.close(figure)
        written_artifacts.append(
            {
                "kind": "polarization_plot",
                "path": str(polarization_fig_path),
                "format": resolved_format,
            }
        )
        if fit is not None:
            tafel_fig_path = artifacts_dir / f"tafel{suffix}"
            figure = plot_tafel(
                polarization_result,
                fit,
                equilibrium_potential=_required_float(
                    polarization.get("equilibrium_potential", 0.0),
                    field_name="polarization.equilibrium_potential",
                ),
                filepath=tafel_fig_path,
            )
            plt.close(figure)
            written_artifacts.append(
                {
                    "kind": "tafel_plot",
                    "path": str(tafel_fig_path),
                    "format": resolved_format,
                }
            )
        written_artifacts_dir = str(artifacts_dir)

    summary = {
        "problem_name": problem.name,
        "solver_family": problem.solver.family.value,
        "mode": "polarization",
        "status": _shared.ExecutionStatus.SUCCEEDED.value,
        "converged": None,
        "run_label": run_label,
        "runtime_options": dict(polarization),
        "diagnostics": {
            "capability_snapshot": {
                "family": problem.solver.family.value,
                "mode": "polarization",
                "uses_electrochem": True,
            }
        },
        "artifacts": written_artifacts,
        "canonical_output_path": str(result_path),
    }
    if written_artifacts_dir is not None:
        summary["artifacts_dir"] = written_artifacts_dir
    summary["diagnostics_summary"] = _shared._diagnostics_summary_from_payload(summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "status": _shared.BatchCaseStatus.PASSED,
        "execution_status": _shared.ExecutionStatus.SUCCEEDED.value,
        "summary_path": str(summary_path),
        "result_path": str(result_path),
        "artifacts_dir": written_artifacts_dir,
        "failure": None,
    }


def _run_polarization_payload(
    problem: ProblemDefinition,
    *,
    polarization: Mapping[str, object],
) -> tuple[dict[str, object], Any, Any]:
    import numpy as np

    from hetkin.electrochem import ElectrochemicalMicrokineticModel

    if ("eta_min" in polarization) != ("eta_max" in polarization):
        raise ValueError("tafel fitting requires both eta_min and eta_max")

    compiled = _shared.compile_problem(problem)
    model = compiled.build_model()
    if not isinstance(model, ElectrochemicalMicrokineticModel):
        raise ValueError(
            "polarization requires an ElectrochemicalMicrokineticModel "
            "(set conditions.potential_v / ph in the problem definition)."
        )

    u_min = _required_float(polarization.get("u_min"), field_name="polarization.u_min")
    u_max = _required_float(polarization.get("u_max"), field_name="polarization.u_max")
    n_points = _required_int(polarization.get("n_points", 21), field_name="polarization.n_points")
    potentials = np.linspace(u_min, u_max, n_points).tolist()
    raw_n_electrons = polarization.get("n_electrons")
    if raw_n_electrons is not None and not isinstance(raw_n_electrons, (str, Mapping)):
        raise ValueError("polarization.n_electrons must be a mapping or label=n string")
    n_electrons = _shared._resolve_n_electrons_mapping(
        raw_n_electrons,
        reaction_labels=tuple(model.network.reaction_labels),
    )
    result = model.polarization_sweep(
        potentials,
        n_electrons=n_electrons,
        site_density_per_cm2=_required_float(
            polarization.get("site_density"), field_name="polarization.site_density"
        ),
        warm_start=True,
    )
    fit_payload: dict[str, object] | None = None
    fit = None
    if "eta_min" in polarization and "eta_max" in polarization:
        fit = model.tafel_analysis(
            result,
            eta_window=(
                _required_float(polarization.get("eta_min"), field_name="polarization.eta_min"),
                _required_float(polarization.get("eta_max"), field_name="polarization.eta_max"),
            ),
            equilibrium_potential=_required_float(
                polarization.get("equilibrium_potential", 0.0),
                field_name="polarization.equilibrium_potential",
            ),
        )
        fit_payload = {
            "tafel_slope_mV_per_dec": fit.tafel_slope_mV_per_dec,
            "exchange_current_density": fit.exchange_current_density,
            "eta_window": list(fit.eta_window),
            "r_squared": fit.r_squared,
        }

    payload = {
        "potentials_V": list(map(float, np.asarray(result.potentials))),
        "current_densities_A_per_cm2": list(map(float, np.asarray(result.current_densities))),
        "coverages": {k: list(map(float, np.asarray(v))) for k, v in result.coverages.items()},
        "rates_per_step": {
            k: list(map(float, np.asarray(v))) for k, v in result.rates_per_step.items()
        },
        "temperature_K": result.temperature,
        "pH": result.pH,
        "tafel_fit": fit_payload,
    }
    return payload, result, fit


def _run_problem_to_case_outputs(
    problem: ProblemDefinition,
    *,
    summary_path: Path,
    result_path: Path,
    artifacts_dir: Path,
    write_figures: bool,
    run_label: str | None,
    figure_format: str | None = None,
) -> dict[str, object]:
    compiled = _shared.compile_problem(problem)
    prepared = _shared.prepare_run(compiled, run_label=run_label)
    result = _shared.run(prepared)
    written_artifacts_dir: str | None = None
    if write_figures and result.status is not _shared.ExecutionStatus.FAILED:
        figure_style = None
        if figure_format is not None:
            from hetkin.artifacts import FigureStyleSpec

            figure_style = FigureStyleSpec(formats=(figure_format,))
        _shared.write_execution_figures(
            result,
            artifacts_dir,
            style=figure_style,
            attach_to_result=True,
        )
        written_artifacts_dir = str(artifacts_dir)

    canonical_output: object | None = None
    output_error: str | None = None
    written_result_path: str | None = None
    if result.status is not _shared.ExecutionStatus.FAILED:
        try:
            canonical_output = _shared.to_canonical_output(result)
            _shared.write_schema_payload(canonical_output, result_path, fmt="json")
            written_result_path = str(result_path)
        except _shared.ExecutionOutputAdapterError as exc:
            output_error = str(exc)

    summary = _shared._execution_summary(
        result,
        output_path=written_result_path,
        artifacts_dir=written_artifacts_dir,
        canonical_output=canonical_output,
        output_error=output_error,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    failure = _batch_failure_from_execution_summary(summary)
    batch_status = (
        _shared.BatchCaseStatus.PASSED if failure is None else _shared.BatchCaseStatus.FAILED
    )
    return {
        "status": batch_status,
        "execution_status": str(summary.get("status")),
        "summary_path": str(summary_path),
        "result_path": written_result_path,
        "artifacts_dir": written_artifacts_dir,
        "failure": failure,
    }


def _serialize_batch_case_result(case_result: Mapping[str, object]) -> dict[str, object]:
    serialized = dict(case_result)
    status = serialized.get("status")
    if isinstance(status, _shared.BatchCaseStatus):
        serialized["status"] = status.value
    return serialized


def _structured_failure_payload(
    exc: Exception,
    *,
    status_code: str,
    stage: str,
    remediation_hint: str,
) -> dict[str, object]:
    return {
        "error_type": type(exc).__name__,
        "message": str(exc),
        "recoverable": True,
        "status_code": status_code,
        "failure_stage": stage,
        "remediation_hint": remediation_hint,
    }


def _terminate_batch_worker(process: mp.Process) -> None:
    process.terminate()
    process.join(timeout=1.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=1.0)


def _timeout_batch_case_result(
    *,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    timeout_s: float,
) -> dict[str, object]:
    failure = {
        "error_type": "BatchCaseTimeout",
        "message": f"case exceeded --case-timeout-s={timeout_s:g}",
        "recoverable": True,
        "status_code": "batch.case.timeout",
        "failure_stage": "batch",
        "remediation_hint": (
            "Inspect the case runtime, increase --case-timeout-s if appropriate, "
            "or rerun the case with `hetkin batch run --retry-failed`."
        ),
    }
    summary_path = Path(str(case_state.get("summary_path", "summary.json")))
    _write_failure_case_summary(
        summary_path,
        problem=None,
        failure=failure,
        run_label=str(case_payload.get("case_id")),
        runtime_options=_case_runtime_options(case_payload),
    )
    return {
        "status": _shared.BatchCaseStatus.FAILED.value,
        "execution_status": _shared.ExecutionStatus.FAILED.value,
        "summary_path": str(summary_path),
        "result_path": None,
        "artifacts_dir": None,
        "failure": failure,
    }


def _worker_crash_batch_case_result(
    *,
    case_payload: Mapping[str, object],
    case_state: Mapping[str, object],
    message: str,
    error_type: str = "BatchWorkerCrashed",
) -> dict[str, object]:
    failure = _structured_failure_payload(
        RuntimeError(message),
        status_code="batch.case.worker_failed",
        stage="batch",
        remediation_hint=(
            "Inspect the case summary, local worker logs, and input payload before retrying."
        ),
    )
    failure["error_type"] = error_type
    summary_path = Path(str(case_state.get("summary_path", "summary.json")))
    _write_failure_case_summary(
        summary_path,
        problem=None,
        failure=failure,
        run_label=str(case_payload.get("case_id")),
        runtime_options=_case_runtime_options(case_payload),
    )
    return {
        "status": _shared.BatchCaseStatus.FAILED.value,
        "execution_status": _shared.ExecutionStatus.FAILED.value,
        "summary_path": str(summary_path),
        "result_path": None,
        "artifacts_dir": None,
        "failure": failure,
    }


def _write_batch_state(lock: Mapping[str, object], paths: Any) -> None:
    _shared.write_batch_result_index(lock, paths.result_index_path)
    _shared.write_batch_lock(lock, paths.lock_path)
    _shared.write_batch_summary(lock, paths.summary_path)


def _write_failure_case_summary(
    summary_path: Path,
    *,
    problem: ProblemDefinition | None,
    failure: Mapping[str, object],
    run_label: str | None,
    runtime_options: Mapping[str, object],
) -> dict[str, object]:
    capability_snapshot: dict[str, object] = {}
    problem_name: str | None = None
    solver_family: str | None = None
    mode: str | None = None
    if problem is not None:
        problem_name = problem.name
        solver_family = problem.solver.family.value
        mode = problem.solver.mode.value
        capability_snapshot = {
            "family": solver_family,
            "mode": mode,
        }
    summary: dict[str, object] = {
        "problem_name": problem_name,
        "solver_family": solver_family,
        "mode": mode,
        "status": _shared.ExecutionStatus.FAILED.value,
        "converged": None,
        "run_label": run_label,
        "runtime_options": dict(runtime_options),
        "diagnostics": {
            "capability_snapshot": capability_snapshot,
        },
        "artifacts": [],
        "failure": dict(failure),
    }
    summary["diagnostics_summary"] = _shared._diagnostics_summary_from_payload(summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _add_batch_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``batch`` command parser."""

    batch_parser = subparsers.add_parser(
        "batch",
        help="Run or inspect canonical batch maps with resumable local state.",
    )
    batch_subparsers = batch_parser.add_subparsers(dest="batch_command", required=True)

    batch_run_parser = batch_subparsers.add_parser(
        "run",
        help="Execute a canonical batch map and write recoverable lock/summary files.",
    )
    _register_batch_run_arguments(batch_run_parser)
    batch_run_parser.set_defaults(handler=_handle_batch_run_command)

    batch_status_parser = batch_subparsers.add_parser(
        "status",
        help="Inspect batch.summary.json, batch.lock.json, or a batch output directory.",
    )
    batch_status_parser.add_argument(
        "path",
        help="Path to batch.summary.json, batch.lock.json, or the batch output directory.",
    )
    batch_status_parser.set_defaults(handler=_handle_batch_status_command)

    batch_rerun_map_parser = batch_subparsers.add_parser(
        "rerun-map",
        help="Materialize a canonical batch map from failed/incomplete local batch state.",
    )
    batch_rerun_map_parser.add_argument(
        "path",
        help=(
            "Path to a batch output directory, batch.result_index.json, "
            "batch.summary.json, or batch.lock.json."
        ),
    )
    batch_rerun_map_parser.add_argument(
        "--output",
        required=True,
        help="Write the selected canonical batch map to this JSON path.",
    )
    batch_rerun_map_parser.add_argument(
        "--status",
        dest="statuses",
        action="append",
        choices=_BATCH_RERUN_SELECTABLE_STATUSES,
        default=None,
        help=(
            "Case status to materialize into the rerun map. Repeat as needed; "
            "defaults to failed+incomplete."
        ),
    )
    batch_rerun_map_parser.set_defaults(handler=_handle_batch_rerun_map_command)


def _add_dataset_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``dataset`` command parser."""

    dataset_parser = subparsers.add_parser(
        "dataset",
        help="Build and inspect optional ML datasets from HetKin batch outputs.",
    )
    dataset_subparsers = dataset_parser.add_subparsers(dest="dataset_command", required=True)

    dataset_build_parser = dataset_subparsers.add_parser(
        "build",
        help="Convert batch.results.jsonl or a batch output directory into an ML dataset.",
    )
    dataset_build_parser.add_argument(
        "source",
        help="Path to batch.results.jsonl, batch.result_index.json, or a batch output directory.",
    )
    dataset_build_parser.add_argument(
        "--output",
        required=True,
        help="Output dataset directory containing dataset.jsonl, schema, card, and splits.",
    )
    dataset_build_parser.add_argument(
        "--split-strategy",
        default="random",
        choices=(
            "random",
            "leave-surface-out",
            "leave-mechanism-out",
            "leave-temperature-range-out",
            "leave-descriptor-region-out",
            "time-split",
        ),
        help="Split strategy for train/val/test text files.",
    )
    dataset_build_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for random-like split strategies.",
    )
    dataset_build_parser.add_argument(
        "--passed-only",
        action="store_true",
        help="Keep only passed/succeeded cases in dataset.jsonl.",
    )
    dataset_build_parser.set_defaults(handler=_handle_dataset_build_command)

    dataset_summarize_parser = dataset_subparsers.add_parser(
        "summarize",
        help="Print dataset.summary.json or derive a summary from dataset.jsonl.",
    )
    dataset_summarize_parser.add_argument(
        "dataset",
        help="Dataset directory or dataset.jsonl path.",
    )
    dataset_summarize_parser.set_defaults(handler=_handle_dataset_summarize_command)

    dataset_split_parser = dataset_subparsers.add_parser(
        "split",
        help="Write deterministic split files for an existing HetKin ML dataset.",
    )
    dataset_split_parser.add_argument(
        "dataset",
        help="Dataset directory or dataset.jsonl path.",
    )
    dataset_split_parser.add_argument(
        "--strategy",
        default="random",
        choices=(
            "random",
            "leave-surface-out",
            "leave-mechanism-out",
            "leave-temperature-range-out",
            "leave-descriptor-region-out",
            "time-split",
        ),
        help="Split strategy to materialize.",
    )
    dataset_split_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for random-like split strategies.",
    )
    dataset_split_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory receiving splits/; defaults next to the dataset.",
    )
    dataset_split_parser.add_argument(
        "--holdout-value",
        default=None,
        help="Optional metadata value for leave-* holdout strategies.",
    )
    dataset_split_parser.set_defaults(handler=_handle_dataset_split_command)


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)
