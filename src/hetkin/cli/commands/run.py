"""HetKin CLI — the ``run`` command group."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from hetkin.cli._bootstrap import _CLI_INIT_CASE_MODES, _CLI_RUN_EXECUTABLE_MODES, _required_int
import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    from hetkin.cli._shared import (
        HetkinCarOverrides,
        ProblemDefinition,
    )


class _CasePaths:
    def __init__(
        self,
        *,
        output_path: Path | None,
        artifacts_dir: Path | None,
        summary_path: Path | None,
        output_format: str | None,
        artifacts_dir_explicit: bool = False,
    ) -> None:
        self.output_path = output_path
        self.artifacts_dir = artifacts_dir
        self.summary_path = summary_path
        self.output_format = output_format
        # True only when the caller passed --artifacts-dir explicitly; the
        # default case-directory artifacts folder may be skipped when the
        # optional plotting dependencies are not installed.
        self.artifacts_dir_explicit = artifacts_dir_explicit


def _handle_init_case_command(args: argparse.Namespace) -> int:
    try:
        scaffold = _shared.init_case_directory(
            Path(args.path),
            fmt=str(args.format),
            family=str(args.family),
            mode=None if args.mode is None else str(args.mode),
            name=None if args.name is None else str(args.name),
            force=bool(args.force),
        )
    except (FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    payload = {
        "case_root": str(scaffold.case_root),
        "problem_path": str(scaffold.problem_path),
        "runtime_path": str(scaffold.runtime_path),
        "out_dir": str(scaffold.out_dir),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_migrate_command(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    try:
        if input_path.is_dir():
            if args.format is not None:
                raise ValueError("--format is only valid when migrating a single problem file")
            case_report = _shared.migrate_case_directory(input_path, output_path)
            print(json.dumps(case_report.to_mapping(), indent=2, sort_keys=True))
            return 0
        report = _shared.migrate_problem_definition_path(
            input_path,
            output_path,
            fmt=None if args.format is None else str(args.format),
        )
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    payload = {
        "input": str(args.input),
        "output": str(args.output),
        "source_version": report.source_version,
        "target_version": report.target_version,
        "changed": report.changed,
        "steps": list(report.steps),
        "warnings": list(report.warnings),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_run_command(args: argparse.Namespace) -> int:
    raw_input_path = Path(args.input)
    try:
        input_path = _shared._resolve_problem_input_path(raw_input_path)
        runtime_selection = _shared._resolve_runtime_selection(
            input_path,
            explicit_runtime_path=args.runtime,
        )
        runtime_overrides = _shared._load_runtime_overrides(runtime_selection)
        problem = _shared._load_problem_with_runtime_overrides(
            input_path,
            overrides=runtime_overrides,
        )
        problem = _merge_cli_reactor_type(problem, getattr(args, "reactor_type", None))
        compiled = _shared.compile_problem(problem)

        prepared = _shared.prepare_run(
            compiled,
            mode=None if args.mode is None else _shared.SolveMode(args.mode),
            run_label=args.run_label,
        )
        sample_steps = _resolve_sample_steps(
            cli_sample_steps=args.sample_steps,
            runtime_sample_steps=runtime_overrides.sample_steps if runtime_overrides else None,
        )
        if sample_steps is not None:
            if not isinstance(prepared, _shared.PreparedLatticeRun):
                raise ValueError("--sample-steps is only valid for lattice trajectory runs")
            prepared = _shared.with_sample_steps(prepared, sample_steps=sample_steps)

        result = _shared.run(prepared)
        case_paths = _resolve_case_paths(
            raw_input=raw_input_path,
            input_path=input_path,
            output_arg=args.output,
            artifacts_dir_arg=args.artifacts_dir,
            summary_arg=args.summary,
            overrides=runtime_overrides,
        )
        if (
            case_paths.artifacts_dir is not None
            and result.status is not _shared.ExecutionStatus.FAILED
        ):
            try:
                _shared.write_execution_figures(
                    result,
                    case_paths.artifacts_dir,
                    attach_to_result=case_paths.output_path is not None,
                )
            except ImportError as exc:
                if case_paths.artifacts_dir_explicit:
                    print(f"cannot write figure artifacts: {exc}", file=sys.stderr)
                    return 2
                # Core-only install without the optional [viz] dependencies:
                # keep the run itself successful and skip the default figures.
                print(
                    f"skipping default figure artifacts: {exc}",
                    file=sys.stderr,
                )
                case_paths.artifacts_dir = None

        canonical_output: object | None = None
        output_error: str | None = None
        if case_paths.output_path is not None:
            try:
                canonical_output = _shared.to_canonical_output(result)
                _shared.write_schema_payload(
                    canonical_output,
                    case_paths.output_path,
                    fmt=case_paths.output_format,
                )
            except _shared.ExecutionOutputAdapterError as exc:
                output_error = str(exc)

        summary = _shared._execution_summary(
            result,
            output_path=str(case_paths.output_path) if case_paths.output_path is not None else None,
            artifacts_dir=(
                str(case_paths.artifacts_dir) if case_paths.artifacts_dir is not None else None
            ),
            canonical_output=canonical_output,
            output_error=output_error,
        )

        if case_paths.summary_path is not None:
            case_paths.summary_path.parent.mkdir(parents=True, exist_ok=True)
            case_paths.summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        print(json.dumps(summary, indent=2, sort_keys=True))
        if result.status is _shared.ExecutionStatus.FAILED:
            return 1
        if result.status is _shared.ExecutionStatus.NOT_CONVERGED:
            return 3
        return 0
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _handle_validate_command(args: argparse.Namespace) -> int:
    raw_input_path = Path(args.input)
    summary: dict[str, object] = {
        "input": str(raw_input_path),
        "requested_mode": args.mode,
        "run_requested": bool(args.run),
    }
    try:
        input_path = _shared._resolve_problem_input_path(raw_input_path)
        runtime_selection = _shared._resolve_runtime_selection(
            input_path,
            explicit_runtime_path=args.runtime,
        )
        runtime_overrides = _shared._load_runtime_overrides(runtime_selection)
        problem = _shared._load_problem_with_runtime_overrides(
            input_path,
            overrides=runtime_overrides,
        )
        problem = _merge_cli_reactor_type(problem, getattr(args, "reactor_type", None))
        compiled = _shared.compile_problem(problem)
        summary["problem_name"] = problem.name
        summary["solver_family"] = problem.solver.family.value
        summary["declared_mode"] = problem.solver.mode.value
        summary["compile"] = {
            "ok": True,
            "compiled_type": type(compiled).__name__,
        }
        try:
            prepared = _shared.prepare_run(
                compiled,
                mode=None if args.mode is None else _shared.SolveMode(args.mode),
            )
            sample_steps = _resolve_sample_steps(
                cli_sample_steps=args.sample_steps,
                runtime_sample_steps=runtime_overrides.sample_steps if runtime_overrides else None,
            )
            if sample_steps is not None:
                if not isinstance(prepared, _shared.PreparedLatticeRun):
                    raise ValueError("--sample-steps is only valid for lattice trajectory runs")
                prepared = _shared.with_sample_steps(prepared, sample_steps=sample_steps)
        except Exception as exc:
            summary["prepare"] = {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            summary["failure"] = {
                "status_code": "validation.prepare_failed",
                "reason_code": type(exc).__name__,
                "failure_stage": "prepare",
            }
            summary["diagnostics_summary"] = _shared._diagnostics_summary_from_payload(summary)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 2
        summary["prepare"] = {
            "ok": True,
            "prepared_type": type(prepared).__name__,
            "resolved_mode": prepared.mode.value,
            "runtime_options": dict(prepared.metadata.runtime_options),
        }
        if not args.run:
            summary["diagnostics_summary"] = _shared._diagnostics_summary_from_payload(summary)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        result = _shared.run(prepared)
        summary["execution"] = _shared._execution_summary(
            result,
            output_path=None,
            artifacts_dir=None,
            canonical_output=None,
            output_error=None,
        )
        execution_summary = summary["execution"]
        summary["diagnostics_summary"] = (
            _shared._copy_string_object_mapping(execution_summary.get("diagnostics_summary"))
            if isinstance(execution_summary, Mapping)
            else {}
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        if result.status is _shared.ExecutionStatus.FAILED:
            return 1
        if result.status is _shared.ExecutionStatus.NOT_CONVERGED:
            return 3
        return 0
    except Exception as exc:
        summary["error"] = {
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        summary["diagnostics_summary"] = _shared._diagnostics_summary_from_payload(summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 2


def _merge_cli_reactor_type(
    problem: ProblemDefinition, reactor_type: str | None
) -> ProblemDefinition:
    if reactor_type is None:
        return problem
    metadata = dict(problem.metadata)
    if problem.reactor is not None:
        reactor = replace(problem.reactor, reactor_type=str(reactor_type))
        metadata["reactor_contract"] = reactor.to_mapping()
        return replace(problem, reactor=reactor, metadata=metadata)
    raw_contract = metadata.get("reactor_contract")
    reactor_contract = _shared._copy_string_object_mapping(raw_contract)
    reactor_contract["reactor_type"] = str(reactor_type)
    metadata["reactor_contract"] = reactor_contract
    return replace(problem, metadata=metadata)


def _parse_sample_steps(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    values = tuple(
        _required_int(part.strip(), field_name="sample_steps")
        for part in raw.split(",")
        if part.strip()
    )
    if not values:
        raise ValueError("--sample-steps requires at least one integer")
    return values


def _resolve_case_paths(
    *,
    raw_input: Path,
    input_path: Path,
    output_arg: str | None,
    artifacts_dir_arg: str | None,
    summary_arg: str | None,
    overrides: HetkinCarOverrides | None,
) -> _CasePaths:
    if output_arg is not None or artifacts_dir_arg is not None or summary_arg is not None:
        return _CasePaths(
            output_path=None if output_arg is None else Path(output_arg),
            artifacts_dir=None if artifacts_dir_arg is None else Path(artifacts_dir_arg),
            summary_path=None if summary_arg is None else Path(summary_arg),
            output_format=None,
            artifacts_dir_explicit=artifacts_dir_arg is not None,
        )

    if not raw_input.is_dir():
        return _CasePaths(
            output_path=None,
            artifacts_dir=None,
            summary_path=None,
            output_format=None,
        )

    case_root = raw_input
    out_dir = case_root / "OUT"
    output_format = "json"
    if overrides is not None and overrides.output_format is not None:
        output_format = overrides.output_format

    output_enabled = overrides.write_canonical_output if overrides is not None else None
    summary_enabled = overrides.write_summary if overrides is not None else None
    artifacts_enabled = overrides.write_artifacts if overrides is not None else None

    stem = input_path.stem
    output_suffix = ".json" if output_format == "json" else ".yaml"
    return _CasePaths(
        output_path=(
            (out_dir / f"{stem}.out{output_suffix}") if output_enabled in {None, True} else None
        ),
        artifacts_dir=(out_dir / "artifacts") if artifacts_enabled in {None, True} else None,
        summary_path=(
            (out_dir / f"{stem}.summary.json") if summary_enabled in {None, True} else None
        ),
        output_format=output_format,
    )


def _resolve_sample_steps(
    *,
    cli_sample_steps: str | None,
    runtime_sample_steps: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    cli_values = _parse_sample_steps(cli_sample_steps)
    if cli_values is not None:
        return cli_values
    return runtime_sample_steps


def _add_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``run`` command parser."""

    run_parser = subparsers.add_parser(
        "run",
        help="Execute one canonical problem file or run directory.",
    )
    run_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    run_parser.add_argument(
        "--runtime",
        default=None,
        help=(
            "Optional runtime.yaml override file. "
            "If omitted, a sibling runtime.yaml is auto-loaded when present."
        ),
    )
    run_parser.add_argument(
        "--mode",
        choices=_CLI_RUN_EXECUTABLE_MODES,
        default=None,
        help=(
            "Optional execution-mode override for prepare_run(). "
            "reactor_profile supports mean-field batch/cstr/pfr isothermal, tpd, "
            "and nonadiabatic PFR; polarization requires metadata.polarization_sweep."
        ),
    )
    run_parser.add_argument(
        "--reactor-type",
        choices=("batch", "cstr", "pfr"),
        default=None,
        help=(
            "When set, overrides problem.metadata.reactor_contract.reactor_type before compile "
            "(reactor_profile / transient batch-reactor lane)."
        ),
    )
    run_parser.add_argument(
        "--run-label",
        default=None,
        help="Optional label attached to execution metadata (provenance only).",
    )
    run_parser.add_argument(
        "--sample-steps",
        default=None,
        help="Comma-separated lattice sampling override such as 0,5,10,20.",
    )
    run_parser.add_argument(
        "--output",
        default=None,
        help="Write canonical output payload to JSON/YAML.",
    )
    run_parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Write standard figure artifacts into this directory.",
    )
    run_parser.add_argument(
        "--summary",
        default=None,
        help="Write a stable JSON execution summary to this path.",
    )
    run_parser.set_defaults(handler=_handle_run_command)


def _add_validate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``validate`` command parser."""

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate one canonical problem through compile/prepare, optionally run.",
    )
    validate_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    validate_parser.add_argument(
        "--runtime",
        default=None,
        help="Optional runtime.yaml override file.",
    )
    validate_parser.add_argument(
        "--mode",
        choices=_CLI_RUN_EXECUTABLE_MODES,
        default=None,
        help="Optional execution-mode override passed to prepare_run().",
    )
    validate_parser.add_argument(
        "--reactor-type",
        choices=("batch", "cstr", "pfr"),
        default=None,
        help="Override problem.metadata.reactor_contract.reactor_type before compile.",
    )
    validate_parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the prepared run after compile/prepare validation.",
    )
    validate_parser.add_argument(
        "--sample-steps",
        default=None,
        help="Comma-separated lattice sampling override such as 0,5,10,20.",
    )
    validate_parser.set_defaults(handler=_handle_validate_command)


def _add_migrate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``migrate`` command parser."""

    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Migrate a canonical problem file or complete case directory to schema v0.2.",
    )
    migrate_parser.add_argument(
        "input",
        help="Source canonical problem file or case directory.",
    )
    migrate_parser.add_argument(
        "--output",
        required=True,
        help=(
            "Destination JSON/YAML path for a problem file, or a new/empty destination "
            "directory for a case migration."
        ),
    )
    migrate_parser.add_argument(
        "--format",
        choices=("json", "yaml", "yml"),
        default=None,
        help="Optional destination format override (normally inferred from --output).",
    )
    migrate_parser.set_defaults(handler=_handle_migrate_command)


def _add_init_case_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``init-case`` command parser."""

    init_case_parser = subparsers.add_parser(
        "init-case",
        help="Create a runnable case directory with problem file, runtime.yaml, and OUT/.",
    )
    init_case_parser.add_argument(
        "path",
        help="Case directory to create.",
    )
    init_case_parser.add_argument(
        "--format",
        choices=("yaml", "yml", "json"),
        default="yaml",
        help="Problem file format for the scaffolded canonical input.",
    )
    init_case_parser.add_argument(
        "--family",
        choices=("meanfield", "lattice_kmc"),
        default="meanfield",
        help="Solver family template for the scaffolded case.",
    )
    init_case_parser.add_argument(
        "--mode",
        choices=_CLI_INIT_CASE_MODES,
        default=None,
        help=(
            "Execution mode template for the scaffolded case. "
            "meanfield supports steady_state/transient; lattice_kmc currently supports trajectory only."
        ),
    )
    init_case_parser.add_argument(
        "--name",
        default=None,
        help="Optional canonical problem name written into the scaffolded problem file.",
    )
    init_case_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing scaffold files if they already exist.",
    )
    init_case_parser.set_defaults(handler=_handle_init_case_command)


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)
