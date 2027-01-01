"""Lazy facade of shared imports, constants, and helpers for the HetKin CLI package.

Importing :mod:`hetkin.cli._shared` directly stays lightweight so ``hetkin --help``
and parser construction do not initialize JAX, Diffrax, SciPy, or Matplotlib.
Submodules imported through ``__getattr__`` resolve on demand when a CLI
command handler runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
from importlib import import_module
import itertools
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import sys
import time
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from hetkin.cli._bootstrap import (
    _BATCH_RERUN_SELECTABLE_STATUSES,
    _CLI_RUN_EXECUTABLE_MODES,
    _register_batch_run_arguments,
    _required_float,
    _required_int,
    print_logo,
    should_print_logo,
)

if TYPE_CHECKING:
    from hetkin.artifacts import StudyArtifactWriter, build_study_report, write_execution_figures
    from hetkin.cli.diagnostics import (
        _diagnostics_summary_from_payload,
        _doctor_payload,
        _extract_failure_payload,
        _load_mapping,
        _resolve_problem_input_path,
    )
    from hetkin.compile import (
        CompiledMeanfieldProblem,
        compile_problem,
        remediation_for_status_code,
    )
    from hetkin.core.capabilities import build_capability_manifest
    from hetkin.core.payload import summarize_import_losses
    from hetkin.core.release_benchmarks import build_release_benchmark_manifest
    from hetkin.execution import (
        BatchCaseStatus,
        ExecutionOutputAdapterError,
        ExecutionStatus,
        PreparedLatticeRun,
        build_batch_summary,
        finalize_case,
        initialize_batch_lock,
        load_batch_map,
        load_batch_status,
        load_existing_batch_lock,
        load_existing_batch_result_index,
        mark_case_running,
        prepare_run,
        resolve_batch_paths,
        run,
        runnable_case_indices,
        to_canonical_output,
        with_sample_steps,
        write_batch_input_snapshot,
        write_batch_lock,
        write_batch_result_collation,
        write_batch_result_index,
        write_batch_summary,
    )
    from hetkin.io.case import init_case_directory
    from hetkin.io.runtime_overrides import (
        HetkinCarOverrides,
        RuntimeOverrideLocation,
        load_runtime_overrides,
        merge_problem_with_runtime_overrides,
        resolve_runtime_override_path,
    )
    from hetkin.scaling.thermodynamic import ThermoAxis
    from hetkin.schema import (
        ProblemDefinition,
        SchemaValidationError,
        SolveMode,
        StudyDefinition,
        StudyValidationReport,
        load_study,
        study_to_mapping,
        validate_study,
    )
    from hetkin.schema.serde import (
        dump_schema_payload,
        load_problem_definition,
        load_problem_definition_path,
        migrate_case_directory,
        migrate_problem_definition_path,
        write_schema_payload,
    )
    from hetkin.schema.validation import ensure_integer

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "StudyArtifactWriter": ("hetkin.artifacts", "StudyArtifactWriter"),
    "build_study_report": ("hetkin.artifacts", "build_study_report"),
    "write_execution_figures": ("hetkin.artifacts", "write_execution_figures"),
    "init_case_directory": ("hetkin.io.case", "init_case_directory"),
    "_diagnostics_summary_from_payload": (
        "hetkin.cli.diagnostics",
        "_diagnostics_summary_from_payload",
    ),
    "_doctor_payload": ("hetkin.cli.diagnostics", "_doctor_payload"),
    "_extract_failure_payload": ("hetkin.cli.diagnostics", "_extract_failure_payload"),
    "_load_mapping": ("hetkin.cli.diagnostics", "_load_mapping"),
    "_resolve_problem_input_path": ("hetkin.cli.diagnostics", "_resolve_problem_input_path"),
    "CompiledMeanfieldProblem": ("hetkin.compile", "CompiledMeanfieldProblem"),
    "compile_problem": ("hetkin.compile", "compile_problem"),
    "remediation_for_status_code": ("hetkin.compile", "remediation_for_status_code"),
    "build_capability_manifest": ("hetkin.core.capabilities", "build_capability_manifest"),
    "summarize_import_losses": ("hetkin.core.payload", "summarize_import_losses"),
    "build_release_benchmark_manifest": (
        "hetkin.core.release_benchmarks",
        "build_release_benchmark_manifest",
    ),
    "BatchCaseStatus": ("hetkin.execution", "BatchCaseStatus"),
    "ExecutionOutputAdapterError": ("hetkin.execution", "ExecutionOutputAdapterError"),
    "ExecutionStatus": ("hetkin.execution", "ExecutionStatus"),
    "PreparedLatticeRun": ("hetkin.execution", "PreparedLatticeRun"),
    "build_batch_summary": ("hetkin.execution", "build_batch_summary"),
    "finalize_case": ("hetkin.execution", "finalize_case"),
    "initialize_batch_lock": ("hetkin.execution", "initialize_batch_lock"),
    "load_batch_map": ("hetkin.execution", "load_batch_map"),
    "load_batch_status": ("hetkin.execution", "load_batch_status"),
    "load_existing_batch_lock": ("hetkin.execution", "load_existing_batch_lock"),
    "load_existing_batch_result_index": ("hetkin.execution", "load_existing_batch_result_index"),
    "mark_case_running": ("hetkin.execution", "mark_case_running"),
    "prepare_run": ("hetkin.execution", "prepare_run"),
    "resolve_batch_paths": ("hetkin.execution", "resolve_batch_paths"),
    "run": ("hetkin.execution", "run"),
    "runnable_case_indices": ("hetkin.execution", "runnable_case_indices"),
    "to_canonical_output": ("hetkin.execution", "to_canonical_output"),
    "with_sample_steps": ("hetkin.execution", "with_sample_steps"),
    "write_batch_input_snapshot": ("hetkin.execution", "write_batch_input_snapshot"),
    "write_batch_lock": ("hetkin.execution", "write_batch_lock"),
    "write_batch_result_collation": ("hetkin.execution", "write_batch_result_collation"),
    "write_batch_result_index": ("hetkin.execution", "write_batch_result_index"),
    "write_batch_summary": ("hetkin.execution", "write_batch_summary"),
    "HetkinCarOverrides": ("hetkin.io.runtime_overrides", "HetkinCarOverrides"),
    "RuntimeOverrideLocation": ("hetkin.io.runtime_overrides", "RuntimeOverrideLocation"),
    "load_runtime_overrides": ("hetkin.io.runtime_overrides", "load_runtime_overrides"),
    "merge_problem_with_runtime_overrides": (
        "hetkin.io.runtime_overrides",
        "merge_problem_with_runtime_overrides",
    ),
    "resolve_runtime_override_path": (
        "hetkin.io.runtime_overrides",
        "resolve_runtime_override_path",
    ),
    "ProblemDefinition": ("hetkin.schema", "ProblemDefinition"),
    "SchemaValidationError": ("hetkin.schema", "SchemaValidationError"),
    "SolveMode": ("hetkin.schema", "SolveMode"),
    "StudyDefinition": ("hetkin.schema", "StudyDefinition"),
    "StudyValidationReport": ("hetkin.schema", "StudyValidationReport"),
    "load_study": ("hetkin.schema", "load_study"),
    "study_to_mapping": ("hetkin.schema", "study_to_mapping"),
    "validate_study": ("hetkin.schema", "validate_study"),
    "dump_schema_payload": ("hetkin.schema.serde", "dump_schema_payload"),
    "load_problem_definition": ("hetkin.schema.serde", "load_problem_definition"),
    "load_problem_definition_path": ("hetkin.schema.serde", "load_problem_definition_path"),
    "migrate_case_directory": ("hetkin.schema.serde", "migrate_case_directory"),
    "migrate_problem_definition_path": ("hetkin.schema.serde", "migrate_problem_definition_path"),
    "write_schema_payload": ("hetkin.schema.serde", "write_schema_payload"),
    "ensure_integer": ("hetkin.schema.validation", "ensure_integer"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def _copy_string_object_mapping(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    return {}


def _execution_summary(
    result: Any,
    *,
    output_path: str | None,
    artifacts_dir: str | None,
    canonical_output: object | None,
    output_error: str | None,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "problem_name": result.metadata.problem_name,
        "solver_family": result.metadata.solver_family.value,
        "mode": result.metadata.mode.value,
        "status": result.status.value,
        "converged": result.converged,
        "run_label": result.metadata.run_label,
        "runtime_options": dict(result.metadata.runtime_options),
        "diagnostics": asdict(result.diagnostics),
        "artifacts": [asdict(artifact) for artifact in result.artifacts],
    }
    if result.failure is not None:
        summary["failure"] = asdict(result.failure)
    if output_path is not None:
        summary["canonical_output_path"] = str(Path(output_path))
    if artifacts_dir is not None:
        summary["artifacts_dir"] = str(Path(artifacts_dir))
    if canonical_output is not None:
        summary["canonical_output_type"] = type(canonical_output).__name__
        summary["canonical_output"] = __getattr__("dump_schema_payload")(canonical_output)
    if output_error is not None:
        summary["canonical_output_error"] = output_error
    summary["diagnostics_summary"] = __getattr__("_diagnostics_summary_from_payload")(summary)
    return summary


def _load_problem_from_path(path: Path) -> ProblemDefinition:
    return cast("ProblemDefinition", __getattr__("load_problem_definition_path")(path))


def _load_problem_with_runtime_overrides(
    path: Path,
    *,
    overrides: HetkinCarOverrides | None,
) -> ProblemDefinition:
    problem = _load_problem_from_path(path)
    if overrides is None:
        return problem
    return cast(
        "ProblemDefinition",
        __getattr__("merge_problem_with_runtime_overrides")(problem, overrides),
    )


def _load_runtime_overrides(
    runtime_selection: RuntimeOverrideLocation | None,
) -> HetkinCarOverrides | None:
    if runtime_selection is None:
        return None
    return cast(
        "HetkinCarOverrides | None",
        __getattr__("load_runtime_overrides")(runtime_selection.path),
    )


def _plain_json_value(value: object) -> object:
    """Convert scalar/nested JAX-numpy values into plain JSON-compatible objects."""
    import numpy as np

    if isinstance(value, Mapping):
        return {str(key): _plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(item) for item in value]
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    return array.tolist()


def _resolve_n_electrons_mapping(
    raw_value: str | Mapping[str, object] | None,
    *,
    reaction_labels: tuple[str, ...] | list[str] | None = None,
) -> dict[str, int]:
    if raw_value is None:
        if reaction_labels is None:
            return {}
        return {str(label): 1 for label in reaction_labels}
    if isinstance(raw_value, Mapping):
        return {
            str(label): _required_int(value, field_name=f"n_electrons[{label}]")
            for label, value in raw_value.items()
        }
    mapping: dict[str, int] = {}
    for item in str(raw_value).split(","):
        normalized = item.strip()
        if not normalized:
            continue
        label, separator, value = normalized.partition("=")
        if not separator:
            raise ValueError("--n-electrons must be comma-separated 'label=n' pairs")
        mapping[label.strip()] = _required_int(
            value.strip(), field_name=f"n_electrons[{label.strip()}]"
        )
    return mapping


def _resolve_runtime_selection(
    input_path: Path,
    *,
    explicit_runtime_path: str | None,
) -> RuntimeOverrideLocation | None:
    return cast(
        "RuntimeOverrideLocation | None",
        __getattr__("resolve_runtime_override_path")(
            input_path,
            explicit_runtime_path=explicit_runtime_path,
        ),
    )
