"""HetKin CLI — the ``sweep`` command group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from hetkin.cli._bootstrap import _register_batch_run_arguments, _required_float, _required_int
import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    from hetkin.cli._shared import (
        ProblemDefinition,
        RuntimeOverrideLocation,
    )
from hetkin.cli.commands.batch import _handle_batch_run_command, _handle_batch_status_command

if TYPE_CHECKING:
    from hetkin.scaling.thermodynamic import ThermoAxis


def _build_polarization_batch_cases(
    *,
    input_path: Path,
    runtime_selection: RuntimeOverrideLocation | None,
    u_min: float | None,
    u_max: float | None,
    n_points: int,
    site_density: float | None,
    n_electrons: str | None,
    eta_min: float | None,
    eta_max: float | None,
    equilibrium_potential: float,
    case_id: str | None,
    windows: list[str] | None,
) -> list[dict[str, object]]:
    if (eta_min is None) != (eta_max is None):
        raise ValueError("tafel fitting requires both --eta-min and --eta-max")
    base_polarization: dict[str, object] = {
        "equilibrium_potential": _required_float(
            equilibrium_potential, field_name="equilibrium_potential"
        ),
    }
    if n_electrons is not None:
        base_polarization["n_electrons"] = _shared._resolve_n_electrons_mapping(n_electrons)
    if eta_min is not None and eta_max is not None:
        base_polarization["eta_min"] = _required_float(eta_min, field_name="eta_min")
        base_polarization["eta_max"] = _required_float(eta_max, field_name="eta_max")

    path_fields: dict[str, object] = {"problem_path": str(input_path)}
    if runtime_selection is not None:
        path_fields["runtime_path"] = str(runtime_selection.path)

    if windows:
        cases: list[dict[str, object]] = []
        for window in _parse_polarization_window_specs(windows):
            polarization = {
                **base_polarization,
                "u_min": _required_float(window.get("u_min"), field_name="window.u_min"),
                "u_max": _required_float(window.get("u_max"), field_name="window.u_max"),
                "n_points": _required_int(window.get("n_points"), field_name="window.n_points"),
                "site_density": _required_float(
                    window.get("site_density"), field_name="window.site_density"
                ),
            }
            cases.append(
                {
                    "case_id": str(window["case_id"]),
                    **path_fields,
                    "polarization": polarization,
                }
            )
        return cases

    if u_min is None or u_max is None or site_density is None:
        raise ValueError(
            "single-case polarization sweep requires --u-min, --u-max, and --site-density"
        )
    return [
        {
            "case_id": "polarization" if case_id is None else str(case_id),
            **path_fields,
            "polarization": {
                **base_polarization,
                "u_min": _required_float(u_min, field_name="u_min"),
                "u_max": _required_float(u_max, field_name="u_max"),
                "n_points": _required_int(n_points, field_name="n_points"),
                "site_density": _required_float(site_density, field_name="site_density"),
            },
        }
    ]


def _build_thermo_axes_from_args(args: argparse.Namespace) -> list[ThermoAxis]:
    from hetkin.scaling.thermodynamic import ThermoAxis, ThermoAxisKind

    axis_specs = list(args.axis or [])
    min_values = list(args.min or [])
    max_values = list(args.max or [])
    n_values = list(args.n or [])
    species_specs = list(args.species or [])
    if not axis_specs:
        raise ValueError(
            "at least one --axis is required (voltage|temperature|pressure|ph|concentration)"
        )
    if len(min_values) != len(axis_specs) or len(max_values) != len(axis_specs):
        raise ValueError("each --axis requires one matching --min and --max in the same order")
    log_kinds = {str(kind).strip().lower() for kind in (args.log or [])}
    axes: list[ThermoAxis] = []
    for index, spec in enumerate(axis_specs):
        try:
            kind = ThermoAxisKind(str(spec).strip().lower())
        except ValueError as exc:
            raise ValueError(
                f"unknown thermo axis kind {spec!r}; choose from "
                "voltage, temperature, pressure, ph, concentration"
            ) from exc
        min_value = _required_float(min_values[index], field_name=f"axis[{index}].min")
        max_value = _required_float(max_values[index], field_name=f"axis[{index}].max")
        n_points = (
            _required_int(n_values[index], field_name=f"axis[{index}].n")
            if index < len(n_values)
            else 11
        )
        name = kind.value
        species = None
        ratio_pair = None
        if kind is ThermoAxisKind.CONCENTRATION:
            species_spec = species_specs[index] if index < len(species_specs) else None
            if not species_spec or not str(species_spec).strip():
                raise ValueError(
                    "concentration axes require one matching --species "
                    "(e.g. CO_g or a CO2:CO ratio)"
                )
            parts = [item.strip() for item in str(species_spec).split(":", maxsplit=1)]
            if len(parts) == 2 and all(parts):
                ratio_pair = (parts[0], parts[1])
            elif len(parts) == 1 and parts[0]:
                species = parts[0]
            else:
                raise ValueError(
                    f"--species {species_spec!r} must be one gas name or a 'GAS1:GAS2' ratio pair"
                )
        if kind.value in log_kinds:
            if kind not in {ThermoAxisKind.PRESSURE, ThermoAxisKind.CONCENTRATION}:
                raise ValueError("--log is only supported for pressure and concentration axes")
            axes.append(
                ThermoAxis.log_spaced(
                    name,
                    kind,
                    min_value,
                    max_value,
                    n_points,
                    species=species,
                    ratio_pair=ratio_pair,
                )
            )
        else:
            axes.append(
                ThermoAxis.linear(
                    name,
                    kind,
                    min_value,
                    max_value,
                    n_points,
                    species=species,
                    ratio_pair=ratio_pair,
                )
            )
    return axes


def _handle_descriptor_sweep_command(args: argparse.Namespace) -> int:
    from hetkin.sweep import build_descriptor_batch_map

    try:
        problem = _shared.load_problem_definition_path(Path(args.input))
        selected_points = None if args.point is None else _parse_descriptor_point_specs(args.point)
        payload = build_descriptor_batch_map(problem, selected_points=selected_points)
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload["source"] = {
        "input_path": str(Path(args.input)),
        "problem_name": problem.name,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "map_kind": payload["map_kind"],
                "selection_mode": payload["selection_mode"],
                "case_count": payload["case_count"],
                "output_path": str(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _handle_detailed_balance_command(args: argparse.Namespace) -> int:
    from hetkin.compile.diagnostics import detailed_balance_report, detailed_balance_scan

    try:
        problem = _shared.load_problem_definition_path(Path(args.input))
        scan = _parse_temperature_scan(getattr(args, "scan", None))
        if scan is not None:
            reports = detailed_balance_scan(problem, temperatures=scan, tolerance=args.tolerance)
        else:
            reports = [
                detailed_balance_report(
                    problem,
                    temperature_k=args.temperature,
                    tolerance=args.tolerance,
                )
            ]
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"detailed-balance report failed: {exc}", file=sys.stderr)
        return 2

    def _report_payload(report: Any) -> dict[str, object]:
        return {
            "temperature_k": report.temperature_k,
            "n_reactions_checked": len(report.entries),
            "n_violated": report.n_violated,
            "max_residual": report.max_residual,
            "violated_reactions": list(report.violated_reactions),
            "entries": [
                {
                    "reaction": entry.reaction,
                    "log_keq_kinetic": entry.log_keq_kinetic,
                    "log_keq_thermodynamic": entry.log_keq_thermodynamic,
                    "residual": entry.residual,
                }
                for entry in report.entries
            ],
        }

    payload = {
        "kind": "detailed_balance_report",
        "problem": str(args.input),
        "tolerance": reports[0].tolerance,
        "scan": [_report_payload(report) for report in reports],
    }
    payload.update(_report_payload(reports[-1]))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_sensitivity_command(args: argparse.Namespace) -> int:
    from hetkin.analysis import (
        degree_rate_control,
        degree_selectivity_control,
        reaction_order,
    )

    try:
        input_path = _shared._resolve_problem_input_path(Path(args.input))
        problem = _shared._load_problem_with_runtime_overrides(
            input_path,
            overrides=_shared._load_runtime_overrides(
                _shared._resolve_runtime_selection(
                    input_path,
                    explicit_runtime_path=args.runtime,
                )
            ),
        )
        compiled = _shared.compile_problem(problem)
        if not isinstance(compiled, _shared.CompiledMeanfieldProblem):
            raise ValueError("sensitivity analysis requires a meanfield problem")
        model = compiled.build_model()
        runtime_parameters = compiled.build_runtime_parameters()

        kind = str(args.kind)
        if kind == "drc":
            payload = degree_rate_control(
                model,
                parameters=runtime_parameters,
                target_reaction=args.target_reaction,
            )
            default_fig_stem = "drc"
        elif kind == "dsc":
            if not args.numerator or not args.denominator:
                raise ValueError("--kind dsc requires --numerator and --denominator")
            payload = degree_selectivity_control(
                model,
                parameters=runtime_parameters,
                numerator_reaction=args.numerator,
                denominator_reaction=args.denominator,
            )
            default_fig_stem = "dsc"
        elif kind == "order":
            payload = reaction_order(
                model,
                parameters=runtime_parameters,
                target_reaction=args.target_reaction,
            )
            default_fig_stem = "reaction_order"
        else:
            raise ValueError(f"unknown --kind {kind!r}")

        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.figure_dir is not None:
            import matplotlib.pyplot as plt

            from hetkin.plots import plot_drc_bars, plot_dsc_bars, plot_reaction_order_bars

            figure_format = str(getattr(args, "figure_format", "png") or "png")
            fig_dir = Path(args.figure_dir)
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig_path = fig_dir / f"{default_fig_stem}.{figure_format}"
            if kind == "drc":
                figure = plot_drc_bars(payload, filepath=fig_path)
            elif kind == "dsc":
                figure = plot_dsc_bars(payload, filepath=fig_path)
            else:
                figure = plot_reaction_order_bars(payload, filepath=fig_path)
            plt.close(figure)

        print(json.dumps({"kind": kind, "payload": payload}, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _handle_sweep_conditions_command(args: argparse.Namespace) -> int:
    from hetkin.sweep.condition_sweep import (
        build_conditions_fingerprint,
        load_conditions_file,
        run_condition_sweep,
    )

    try:
        problem = _shared.load_problem_definition_path(Path(args.input))
        points = load_conditions_file(args.conditions)
        sweep = run_condition_sweep(
            problem,
            points,
            max_iterations=args.max_iterations,
            return_net_rates=bool(getattr(args, "net_rates", False)),
            continuation_chunk=getattr(args, "continuation_chunk", None),
            solver_method=str(getattr(args, "solver_method", "multi_guess")),
            n_guesses=int(args.n_guesses),
            tolerance=float(args.tolerance),
        )
        from hetkin.core.payload import load_mapping_payload

        conditions_payload = load_mapping_payload(args.conditions)
        from importlib import metadata as _metadata

        hetkin_version = _metadata.version("hetkin")
        fingerprint = build_conditions_fingerprint(
            conditions_payload,
            problem_path=args.input,
            hetkin_version=hetkin_version,
            solver_settings={
                "max_iterations": int(args.max_iterations),
                "tolerance": float(args.tolerance),
                "n_guesses": int(args.n_guesses),
                "solver_method": str(getattr(args, "solver_method", "multi_guess")),
                "continuation_chunk": getattr(args, "continuation_chunk", None),
            },
        )
        payload = {
            "kind": "condition_sweep",
            "status": "executed",
            "experimental": True,
            "physical_execution": True,
            "problem": str(args.input),
            "n_conditions": sweep.n_conditions,
            "n_converged": sweep.n_converged,
            "n_failed": sweep.n_failed,
            "max_iterations": sweep.max_iterations,
            "tolerance": sweep.tolerance,
            "n_guesses": sweep.n_guesses,
            "continuation_chunk": getattr(args, "continuation_chunk", None),
            "solver_method": str(getattr(args, "solver_method", "multi_guess")),
            "points": list(sweep.points),
            "message": (
                "traced condition sweep: one compilation serves the grid; "
                "per-point rows carry convergence flags honestly"
            ),
            "input_fingerprint": fingerprint,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"condition sweep failed: {exc}", file=sys.stderr)
        return 2


def _handle_sweep_polarization_command(args: argparse.Namespace) -> int:
    try:
        input_path = _shared._resolve_problem_input_path(Path(args.input))
        runtime_selection = _shared._resolve_runtime_selection(
            input_path,
            explicit_runtime_path=args.runtime,
        )
        overrides = _shared._load_runtime_overrides(runtime_selection)
        problem = _shared._load_problem_with_runtime_overrides(
            input_path,
            overrides=overrides,
        )
        _validate_polarization_problem(problem)
        cases = _build_polarization_batch_cases(
            input_path=input_path,
            runtime_selection=runtime_selection,
            u_min=args.u_min,
            u_max=args.u_max,
            n_points=args.n_points,
            site_density=args.site_density,
            n_electrons=args.n_electrons,
            eta_min=args.eta_min,
            eta_max=args.eta_max,
            equilibrium_potential=args.equilibrium_potential,
            case_id=args.case_id,
            windows=args.window,
        )
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload: dict[str, object] = {
        "map_kind": "electrochem_polarization_batch",
        "map_version": 1,
        "problem_name": problem.name,
        "case_count": len(cases),
        "notes": [
            "Each case records one bounded polarization window and remains resumable through "
            "`hetkin batch run`."
        ],
        "cases": cases,
        "source": {
            "input_path": str(input_path),
            "runtime_path": (
                str(runtime_selection.path)
                if runtime_selection is not None and runtime_selection.source_kind == "runtime_yaml"
                else None
            ),
            "validated_problem_name": problem.name,
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "map_kind": payload["map_kind"],
                "case_count": payload["case_count"],
                "output_path": str(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _handle_sweep_thermo_command(args: argparse.Namespace) -> int:
    from hetkin.sweep import build_thermo_descriptor_batch_map

    try:
        input_path = _shared._resolve_problem_input_path(Path(args.input))
        runtime_selection = _shared._resolve_runtime_selection(
            input_path,
            explicit_runtime_path=args.runtime,
        )
        overrides = _shared._load_runtime_overrides(runtime_selection)
        problem = _shared._load_problem_with_runtime_overrides(
            input_path,
            overrides=overrides,
        )
        axes = _build_thermo_axes_from_args(args)
        payload = build_thermo_descriptor_batch_map(problem, axes=axes)
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload["source"] = {
        "input_path": str(input_path),
        "runtime_path": (
            str(runtime_selection.path)
            if runtime_selection is not None and runtime_selection.source_kind == "runtime_yaml"
            else None
        ),
        "validated_problem_name": problem.name,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "map_kind": payload["map_kind"],
                "selection_mode": payload["selection_mode"],
                "case_count": payload["case_count"],
                "output_path": str(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _parse_descriptor_point_specs(point_specs: list[str]) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    for raw_spec in point_specs:
        label: str | None = None
        vector_text = raw_spec.strip()
        if ":" in vector_text:
            raw_label, vector_text = vector_text.split(":", maxsplit=1)
            label = raw_label.strip() or None
        parts = [part.strip() for part in vector_text.split(",") if part.strip()]
        if len(parts) != 2:
            raise ValueError("--point must be 'x,y' or 'label:x,y'")
        point: dict[str, object] = {
            "descriptor_vector": [
                _required_float(parts[0], field_name="descriptor x"),
                _required_float(parts[1], field_name="descriptor y"),
            ]
        }
        if label is not None:
            point["label"] = label
        points.append(point)
    return points


def _parse_polarization_window_specs(window_specs: list[str]) -> list[dict[str, object]]:
    windows: list[dict[str, object]] = []
    for index, raw_spec in enumerate(window_specs):
        label, _, payload = raw_spec.partition(":")
        if not _:
            raise ValueError("--window must be 'label:u_min,u_max,n_points,site_density'")
        case_id = label.strip()
        if not case_id:
            raise ValueError("--window requires a non-empty label before ':'")
        parts = [item.strip() for item in payload.split(",") if item.strip()]
        if len(parts) != 4:
            raise ValueError("--window must be 'label:u_min,u_max,n_points,site_density'")
        windows.append(
            {
                "case_id": case_id or f"window_{index:04d}",
                "u_min": _required_float(parts[0], field_name="window.u_min"),
                "u_max": _required_float(parts[1], field_name="window.u_max"),
                "n_points": _required_int(parts[2], field_name="window.n_points"),
                "site_density": _required_float(parts[3], field_name="window.site_density"),
            }
        )
    return windows


def _parse_temperature_scan(spec: str | None) -> tuple[float, ...] | None:
    """Parse a 'min,max,n' temperature scan spec into a grid."""
    if spec is None:
        return None
    parts = [part.strip() for part in str(spec).split(",")]
    if len(parts) != 3:
        raise ValueError("--scan expects 'min,max,n'")
    minimum, maximum, count = float(parts[0]), float(parts[1]), int(parts[2])
    if count < 1 or maximum < minimum:
        raise ValueError("--scan expects min <= max and n >= 1")
    if count == 1:
        return (minimum,)
    step = (maximum - minimum) / (count - 1)
    return tuple(minimum + step * index for index in range(count))


def _validate_polarization_problem(problem: ProblemDefinition) -> None:
    from hetkin.electrochem import ElectrochemicalMicrokineticModel

    compiled = _shared.compile_problem(problem)
    model = compiled.build_model()
    if not isinstance(model, ElectrochemicalMicrokineticModel):
        raise ValueError(
            "polarization requires an ElectrochemicalMicrokineticModel "
            "(set conditions.potential_v / ph in the problem definition)."
        )


def _add_sweep_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``sweep`` command parser."""

    sweep_parser = subparsers.add_parser(
        "sweep",
        help="Build canonical sweep or batch maps for resumable local execution.",
    )
    sweep_subparsers = sweep_parser.add_subparsers(dest="sweep_command", required=True)

    sweep_descriptor_parser = sweep_subparsers.add_parser(
        "descriptor",
        help="Expand a canonical problem's descriptor space and write a canonical batch map.",
    )
    sweep_descriptor_parser.add_argument(
        "input",
        help="Canonical problem file (.json/.yaml/.yml) declaring descriptor_ranges/resolution.",
    )
    sweep_descriptor_parser.add_argument(
        "--output",
        required=True,
        help="Write the canonical descriptor batch map to this JSON path.",
    )
    sweep_descriptor_parser.add_argument(
        "--point",
        action="append",
        default=None,
        help=(
            "Explicit descriptor point as 'label:x,y' or 'x,y'. Repeat to select "
            "multiple points. If omitted, descriptor_ranges/resolution are expanded."
        ),
    )
    sweep_descriptor_parser.set_defaults(handler=_handle_descriptor_sweep_command)

    sweep_polarization_parser = sweep_subparsers.add_parser(
        "polarization",
        help="Build a canonical polarization batch map for resumable execution.",
    )
    sweep_polarization_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    sweep_polarization_parser.add_argument(
        "--runtime",
        default=None,
        help="Optional runtime.yaml override file recorded into the batch map.",
    )
    sweep_polarization_parser.add_argument(
        "--u-min", type=float, default=None, help="Lower bound of potential sweep (V)."
    )
    sweep_polarization_parser.add_argument(
        "--u-max", type=float, default=None, help="Upper bound of potential sweep (V)."
    )
    sweep_polarization_parser.add_argument(
        "--n-points", type=int, default=21, help="Number of potential grid points."
    )
    sweep_polarization_parser.add_argument(
        "--site-density", type=float, default=None, help="Active-site density per cm^2."
    )
    sweep_polarization_parser.add_argument(
        "--n-electrons",
        default=None,
        help="Comma-separated 'label=n' entries applied to every polarization case.",
    )
    sweep_polarization_parser.add_argument(
        "--eta-min", type=float, default=None, help="Lower end of Tafel fit window (V)."
    )
    sweep_polarization_parser.add_argument(
        "--eta-max", type=float, default=None, help="Upper end of Tafel fit window (V)."
    )
    sweep_polarization_parser.add_argument(
        "--equilibrium-potential",
        type=float,
        default=0.0,
        help="Reference potential used for overpotential in the Tafel fit (V).",
    )
    sweep_polarization_parser.add_argument(
        "--case-id",
        default=None,
        help="Optional case identifier when emitting a single polarization batch case.",
    )
    sweep_polarization_parser.add_argument(
        "--window",
        action="append",
        default=None,
        help=(
            "Repeat 'label:u_min,u_max,n_points,site_density' to emit multiple "
            "polarization cases that share the optional tafel/n-electron settings."
        ),
    )
    sweep_polarization_parser.add_argument(
        "--output",
        required=True,
        help="Write the canonical polarization batch map to this JSON path.",
    )
    sweep_polarization_parser.set_defaults(handler=_handle_sweep_polarization_command)

    sweep_thermo_parser = sweep_subparsers.add_parser(
        "thermo",
        help=(
            "Build a canonical thermodynamic descriptor batch map "
            "(voltage/temperature/pressure/pH/concentration axes)."
        ),
    )
    sweep_thermo_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    sweep_thermo_parser.add_argument(
        "--runtime",
        default=None,
        help="Optional runtime.yaml override file recorded into the batch map.",
    )
    sweep_thermo_parser.add_argument(
        "--axis",
        action="append",
        default=None,
        help=(
            "Thermo descriptor axis kind (voltage|temperature|pressure|ph|concentration). "
            "Repeat once per axis; the corresponding --min/--max/--n values must "
            "appear in the same order."
        ),
    )
    sweep_thermo_parser.add_argument(
        "--species",
        action="append",
        default=None,
        help=(
            "Exact gas species for a concentration axis (e.g. CO_g), or a ratio "
            "pair of species separated by ':' (e.g. CO2_g:CO_g, meaning axis "
            "value = P_CO2_g/P_CO_g). Repeat per concentration axis; ignored "
            "for other axis kinds."
        ),
    )
    sweep_thermo_parser.add_argument(
        "--min",
        action="append",
        default=None,
        help="Lower bound of the corresponding --axis grid point (repeat per axis).",
    )
    sweep_thermo_parser.add_argument(
        "--max",
        action="append",
        default=None,
        help="Upper bound of the corresponding --axis grid point (repeat per axis).",
    )
    sweep_thermo_parser.add_argument(
        "--n",
        action="append",
        default=None,
        help="Number of grid points for the corresponding --axis (default 11).",
    )
    sweep_thermo_parser.add_argument(
        "--log",
        action="append",
        default=None,
        help=(
            "Axis kind whose grid values are log10-spaced (pressure/concentration "
            "only; bounds stay in physical units)."
        ),
    )
    sweep_thermo_parser.add_argument(
        "--output",
        required=True,
        help="Write the canonical thermo descriptor batch map to this JSON path.",
    )
    sweep_thermo_parser.set_defaults(handler=_handle_sweep_thermo_command)

    sweep_run_parser = sweep_subparsers.add_parser(
        "run",
        help="Run a batch map with the same options as `hetkin batch run` (recoverable runner).",
    )
    _register_batch_run_arguments(sweep_run_parser)
    sweep_run_parser.set_defaults(handler=_handle_batch_run_command)

    sweep_status_parser = sweep_subparsers.add_parser(
        "status",
        help="Inspect batch state; same as `hetkin batch status`.",
    )
    sweep_status_parser.add_argument(
        "path",
        help="Path to batch.summary.json, batch.lock.json, or the batch output directory.",
    )
    sweep_status_parser.set_defaults(handler=_handle_batch_status_command)

    sweep_conditions_parser = sweep_subparsers.add_parser(
        "conditions",
        help=(
            "Execute a traced condition sweep (temperature/composition grid) "
            "through solve_steady_state_condition_batch."
        ),
    )
    sweep_conditions_parser.add_argument(
        "input", help="Input problem file (.json/.yaml/.yml) or case directory."
    )
    sweep_conditions_parser.add_argument(
        "--conditions",
        required=True,
        help=(
            "Conditions JSON: {'points': [{'temperature_k': ..., "
            "'gas_mole_fractions': {...}}, ...]}."
        ),
    )
    sweep_conditions_parser.add_argument(
        "--output", required=True, help="Write the sweep report JSON here."
    )
    sweep_conditions_parser.add_argument(
        "--max-iterations", type=int, default=64, help="Newton iteration cap per point."
    )
    sweep_conditions_parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0e-10,
        help="Steady-state residual tolerance (absolute, or relative to the flux scale).",
    )
    sweep_conditions_parser.add_argument(
        "--n-guesses",
        type=int,
        default=8,
        help="Boltzmann initial-guess ensemble size for the multi_guess kernel.",
    )
    sweep_conditions_parser.add_argument(
        "--net-rates",
        action="store_true",
        help="Include per-reaction net rates at the solved coverages in each point row.",
    )
    sweep_conditions_parser.add_argument(
        "--continuation-chunk",
        type=int,
        default=None,
        help=(
            "Solve in chunks of at most N points, warm-starting each chunk "
            "from the previous chunk's final coverages (order points along "
            "the ramp you want to track)."
        ),
    )
    sweep_conditions_parser.add_argument(
        "--solver-method",
        choices=("multi_guess", "newton", "ptc", "scan_continuation"),
        default="multi_guess",
        help=(
            "Traced kernel per point: multi_guess (best-of-ensemble default), "
            "newton (single solve from warm start), ptc (SER pseudo-transient "
            "continuation), or scan_continuation (compiled sequential branch tracking)."
        ),
    )
    sweep_conditions_parser.set_defaults(handler=_handle_sweep_conditions_command)


def _add_descriptor_sweep_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``descriptor-sweep`` command parser."""

    descriptor_parser = subparsers.add_parser(
        "descriptor-sweep",
        help="Expand a canonical descriptor space and write a canonical batch map.",
        description=(
            "Read a canonical problem input (.json/.yaml/.yml or case directory), "
            "then emit a canonical descriptor batch map."
        ),
    )
    descriptor_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    descriptor_parser.add_argument(
        "--output",
        required=True,
        help="Write the canonical descriptor batch map to this JSON path.",
    )
    descriptor_parser.add_argument(
        "--point",
        action="append",
        default=None,
        help=(
            "Explicit descriptor point as 'label:x,y' or 'x,y'. Repeat to select "
            "multiple points. If omitted, descriptor_ranges/resolution are expanded."
        ),
    )
    descriptor_parser.set_defaults(handler=_handle_descriptor_sweep_command)


def _add_sensitivity_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``sensitivity`` command parser."""

    sensitivity_parser = subparsers.add_parser(
        "sensitivity",
        help="Run DRC / DSC / reaction-order analysis on a canonical problem.",
    )
    sensitivity_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    sensitivity_parser.add_argument(
        "--runtime",
        default=None,
        help="Optional runtime.yaml override file.",
    )
    sensitivity_parser.add_argument(
        "--kind",
        choices=("drc", "dsc", "order"),
        default="drc",
        help="Which sensitivity to compute.",
    )
    sensitivity_parser.add_argument(
        "--target-reaction",
        default=None,
        help="Target reaction label (defaults to the first reaction).",
    )
    sensitivity_parser.add_argument(
        "--numerator",
        default=None,
        help="Numerator reaction for --kind dsc.",
    )
    sensitivity_parser.add_argument(
        "--denominator",
        default=None,
        help="Denominator reaction for --kind dsc.",
    )
    sensitivity_parser.add_argument("--output", default=None, help="Write JSON result here.")
    sensitivity_parser.add_argument(
        "--figure-dir",
        default=None,
        help="If given, write the bar-chart figure into this directory.",
    )
    sensitivity_parser.add_argument(
        "--figure-format",
        choices=("png", "pdf", "svg", "tiff"),
        default="png",
        help="File format for the figure written to --figure-dir (default: png).",
    )
    sensitivity_parser.set_defaults(handler=_handle_sensitivity_command)


def _add_detailed_balance_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``detailed-balance`` command parser."""

    detailed_balance_parser = subparsers.add_parser(
        "detailed-balance",
        help="Report per-reaction detailed-balance residuals for a problem.",
        description=(
            "Report per-reaction log-equilibrium residuals for explicitly-"
            "reversible reactions with user-supplied reverse kinetics."
        ),
    )
    detailed_balance_parser.add_argument("input", help="Input problem file (.json/.yaml/.yml).")
    detailed_balance_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Evaluation temperature in K (default: the problem's condition temperature).",
    )
    detailed_balance_parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0e-4,
        help="Residual above which a reaction is flagged (default 1e-4).",
    )
    detailed_balance_parser.add_argument(
        "--scan",
        default=None,
        help="Scan a temperature grid 'min,max,n' instead of a single point.",
    )
    detailed_balance_parser.add_argument(
        "--output", default=None, help="Write the report JSON here."
    )
    detailed_balance_parser.set_defaults(handler=_handle_detailed_balance_command)


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)
