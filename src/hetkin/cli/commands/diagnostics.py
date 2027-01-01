"""HetKin CLI — the ``diagnostics`` command group."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    pass


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)


def _handle_doctor_command(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        payload = _shared._doctor_payload(path)
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        payload = {
            "path": str(path),
            "kind": "unreadable",
            "issues": [f"{type(exc).__name__}: {exc}"],
        }
        if getattr(args, "output", None):
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 2
    if getattr(args, "output", None):
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if payload.get("issues") else 0


def _handle_explain_failure_command(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        payload = _shared._load_mapping(path)
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "failure_present": False,
                    "error": {
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 2
    failure = _shared._extract_failure_payload(payload)
    if failure is None:
        print(
            json.dumps(
                {
                    "path": str(path),
                    "failure_present": False,
                    "message": "no structured failure payload was found",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 1
    status_code = None
    if isinstance(failure, Mapping):
        raw_code = failure.get("status_code")
        if raw_code is not None:
            status_code = str(raw_code)
    compile_hint = _shared.remediation_for_status_code(status_code)
    print(
        json.dumps(
            {
                "path": str(path),
                "failure_present": True,
                "failure": failure,
                "compile_remediation": compile_hint,
                "diagnostics_summary": _shared._diagnostics_summary_from_payload(payload),
                "source_import_loss_summary": _shared._copy_string_object_mapping(
                    failure.get("source_import_loss_summary")
                )
                or None,
                "source_compile_probe": _shared._copy_string_object_mapping(
                    failure.get("source_compile_probe")
                )
                or None,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _add_doctor_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``doctor`` command parser."""

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Inspect a case directory state or JSON/YAML artifact and print structured diagnostics.",
    )
    doctor_parser.add_argument(
        "path",
        help=(
            "Case directory state, execution summary, canonical output, import summary, "
            "condition sweep report, or reference manifest."
        ),
    )
    doctor_parser.add_argument(
        "--output",
        default=None,
        help="Write the diagnostics JSON here in addition to printing it.",
    )
    doctor_parser.set_defaults(handler=_handle_doctor_command)


def _add_explain_failure_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``explain-failure`` command parser."""

    explain_failure_parser = subparsers.add_parser(
        "explain-failure",
        help="Extract structured failure details from an execution summary or canonical output.",
    )
    explain_failure_parser.add_argument(
        "path",
        help="Execution summary JSON/YAML or canonical output JSON/YAML.",
    )
    explain_failure_parser.set_defaults(handler=_handle_explain_failure_command)
