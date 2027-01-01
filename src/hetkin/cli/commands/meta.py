"""HetKin CLI — the ``meta`` command group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from hetkin.cli._bootstrap import _required_int
import hetkin.cli._shared as _shared


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)


def _handle_benchmarks_command(args: argparse.Namespace) -> int:
    payload = _shared.build_release_benchmark_manifest()
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_capabilities_command(args: argparse.Namespace) -> int:
    payload = _shared.build_capability_manifest()
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_serve_command(args: argparse.Namespace) -> int:
    """Launch an interactive Panel dashboard for a canonical output file."""
    from hetkin.widgets import HAS_PANEL, HetKinDashboard

    if not HAS_PANEL:
        print(
            "Interactive widgets require Panel and Bokeh.  "
            "Install them with:  pip install 'panel>=1.3' 'bokeh>=3.3'.  "
            "The matching HetKin extra 'gui' is available from the distributed "
            "HetKin package (HetKin is not published on PyPI).",
            file=sys.stderr,
        )
        return 2

    input_path = Path(args.input)
    try:
        payload = _shared._load_mapping(input_path)
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    # Attempt to reconstruct a lightweight execution-result-like object
    # from the canonical output payload for the dashboard factory.
    from hetkin._optional_deps import require_optional_module

    pn: Any = require_optional_module("panel", extra="gui", feature="HetKin dashboard CLI")

    pn.extension()

    tabs: list[tuple[str, object]] = []

    # If the payload looks like a canonical output, extract what we can
    metadata = payload.get("metadata") if isinstance(payload, dict) else None

    # Canonical outputs carry top-level time/series keys; support nested ``data`` as well.
    data_payload = (
        payload.get("data")
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict)
        else payload
    )
    if isinstance(data_payload, dict):
        x_axis = data_payload.get("times_s") or data_payload.get("coordinate_values")
        coverages = data_payload.get("surface_coverages") or data_payload.get("coverages")
        if isinstance(x_axis, list) and isinstance(coverages, dict):
            from hetkin.widgets.timeseries_viewer import TimeseriesViewer

            rates = data_payload.get("net_rates")
            viewer = TimeseriesViewer(
                x_axis,
                coverages,
                ylabel="Coverage",
                secondary_data=rates if isinstance(rates, dict) else None,
                secondary_ylabel="Net rate (1/s)",
            )
            tabs.append(("Coverage / Rates", viewer.panel()))

    # Status tab
    status_text = "unknown"
    if isinstance(metadata, dict):
        raw_nested_meta = metadata.get("metadata")
        nested_meta = raw_nested_meta if isinstance(raw_nested_meta, dict) else {}
        status_text = str(
            metadata.get("status")
            or nested_meta.get("execution_status")
            or (payload.get("status") if isinstance(payload, dict) else None)
            or "unknown"
        )
    elif isinstance(payload, dict) and "converged" in payload:
        status_text = "converged" if payload.get("converged") else "not_converged"
    tabs.append(
        (
            "Info",
            pn.pane.Markdown(
                f"**Source:** {input_path.name}\n\n**Status:** {status_text}",
                sizing_mode="stretch_width",
            ),
        )
    )

    dashboard = HetKinDashboard(tabs=tabs)
    port = _required_int(args.port, field_name="port")
    print(f"Serving HetKin dashboard on http://localhost:{port}")
    dashboard.serve(port=port)
    return 0


def _add_capabilities_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``capabilities`` command parser."""

    capabilities_parser = subparsers.add_parser(
        "capabilities",
        help="Print the machine-readable release capability manifest.",
    )
    capabilities_parser.add_argument(
        "--output",
        default=None,
        help="Write the JSON manifest to this path instead of stdout only.",
    )
    capabilities_parser.set_defaults(handler=_handle_capabilities_command)


def _add_benchmarks_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``benchmarks`` command parser."""

    benchmarks_parser = subparsers.add_parser(
        "benchmarks",
        help="Print the machine-readable release benchmark manifest.",
    )
    benchmarks_parser.add_argument(
        "--output",
        default=None,
        help="Write the JSON manifest to this path instead of stdout only.",
    )
    benchmarks_parser.set_defaults(handler=_handle_benchmarks_command)


def _add_serve_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``serve`` command parser."""

    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch an interactive Panel dashboard for a canonical output or execution result.",
    )
    serve_parser.add_argument(
        "input",
        help="Canonical output JSON/YAML file to visualize.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=5006,
        help="TCP port for the Panel dashboard server (default: 5006).",
    )
    serve_parser.set_defaults(handler=_handle_serve_command)


def _handle_schema_export_command(args: argparse.Namespace) -> int:
    """Export canonical public JSON Schema documents to a target directory."""
    from hetkin.schema.json_schema import write_public_json_schemas

    written = write_public_json_schemas(args.output)
    payload = {
        "output_dir": str(Path(args.output)),
        "written": [str(path) for path in written],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _add_schema_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``schema`` command parser."""
    schema_parser = subparsers.add_parser(
        "schema",
        help="Inspect or export canonical HetKin JSON Schema files.",
    )
    schema_subparsers = schema_parser.add_subparsers(dest="schema_command", required=True)
    export_parser = schema_subparsers.add_parser(
        "export",
        help="Export canonical problem/runtime/result JSON Schemas to a directory.",
    )
    export_parser.add_argument(
        "--output",
        default="schemas",
        help="Output directory for exported JSON Schema files (default: schemas).",
    )
    export_parser.set_defaults(handler=_handle_schema_export_command)
