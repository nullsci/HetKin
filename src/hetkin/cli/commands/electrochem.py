"""HetKin CLI — the ``electrochem`` command group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from hetkin.cli._bootstrap import _required_float, _required_int
import hetkin.cli._shared as _shared


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)


def _handle_polarization_command(args: argparse.Namespace) -> int:
    import numpy as np

    from hetkin.electrochem import ElectrochemicalMicrokineticModel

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
        model = compiled.build_model()
        if not isinstance(model, ElectrochemicalMicrokineticModel):
            raise ValueError(
                "polarization requires an ElectrochemicalMicrokineticModel "
                "(set conditions.potential_v / ph in the problem definition)."
            )

        if args.n_electrons is None:
            n_electrons = {label: 1 for label in model.network.reaction_labels}
        else:
            n_electrons = _shared._resolve_n_electrons_mapping(args.n_electrons)

        if (args.eta_min is None) != (args.eta_max is None):
            raise ValueError("tafel fitting requires both --eta-min and --eta-max")

        potentials = np.linspace(
            _required_float(args.u_min, field_name="u_min"),
            _required_float(args.u_max, field_name="u_max"),
            _required_int(args.n_points, field_name="n_points"),
        ).tolist()
        r_u = float(getattr(args, "uncompensated_resistance", 0.0) or 0.0)
        want_fe = bool(getattr(args, "faradaic_efficiencies", False))
        want_orders = bool(getattr(args, "reaction_orders", False))
        want_ph_order = bool(getattr(args, "ph_order", False))
        want_drc = bool(getattr(args, "drc", False))
        result = model.polarization_sweep(
            potentials,
            n_electrons=n_electrons,
            site_density_per_cm2=_required_float(args.site_density, field_name="site_density"),
            warm_start=True,
            uncompensated_resistance_ohm_m2=r_u,
            compute_faradaic_efficiencies=want_fe,
            compute_reaction_orders=want_orders,
            compute_ph_order=want_ph_order,
            compute_drc=want_drc,
        )
        fit_payload: dict[str, object] | None = None
        fit = None
        if args.eta_min is not None and args.eta_max is not None:
            fit = model.tafel_analysis(
                result,
                eta_window=(
                    _required_float(args.eta_min, field_name="eta_min"),
                    _required_float(args.eta_max, field_name="eta_max"),
                ),
                equilibrium_potential=_required_float(
                    args.equilibrium_potential, field_name="equilibrium_potential"
                ),
            )
            fit_payload = {
                "tafel_slope_mV_per_dec": fit.tafel_slope_mV_per_dec,
                "exchange_current_density": fit.exchange_current_density,
                "eta_window": list(fit.eta_window),
                "r_squared": fit.r_squared,
            }

        payload: dict[str, object] = {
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
        if result.applied_potentials is not None:
            payload["applied_potentials_V"] = list(
                map(float, np.asarray(result.applied_potentials))
            )
        if result.interfacial_potentials is not None:
            payload["interfacial_potentials_V"] = list(
                map(float, np.asarray(result.interfacial_potentials))
            )
        if result.partial_currents is not None:
            payload["partial_currents_A_per_cm2"] = {
                k: list(map(float, np.asarray(v))) for k, v in result.partial_currents.items()
            }
        if result.faradaic_efficiencies is not None:
            payload["faradaic_efficiencies"] = {
                k: list(map(float, np.asarray(v))) for k, v in result.faradaic_efficiencies.items()
            }
        if result.reaction_orders is not None:
            payload["reaction_orders"] = {
                k: list(map(float, np.asarray(v))) for k, v in result.reaction_orders.items()
            }
        if result.ph_reaction_order is not None:
            payload["ph_reaction_order"] = list(map(float, np.asarray(result.ph_reaction_order)))
        if result.drc is not None:
            payload["drc"] = {k: list(map(float, np.asarray(v))) for k, v in result.drc.items()}
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.figure_dir is not None:
            import matplotlib.pyplot as plt

            from hetkin.plots import (
                plot_apparent_reaction_orders,
                plot_polarization,
                plot_polarization_drc,
                plot_tafel,
            )

            figure_format = str(getattr(args, "figure_format", "png") or "png")
            fig_dir = Path(args.figure_dir)
            fig_dir.mkdir(parents=True, exist_ok=True)
            figure = plot_polarization(result, filepath=fig_dir / f"polarization.{figure_format}")
            plt.close(figure)
            if fit is not None:
                figure = plot_tafel(
                    result,
                    fit,
                    equilibrium_potential=_required_float(
                        args.equilibrium_potential, field_name="equilibrium_potential"
                    ),
                    filepath=fig_dir / f"tafel.{figure_format}",
                )
                plt.close(figure)
            if result.reaction_orders is not None or result.ph_reaction_order is not None:
                figure = plot_apparent_reaction_orders(
                    result, filepath=fig_dir / f"reaction_orders.{figure_format}"
                )
                plt.close(figure)
            if result.drc is not None:
                figure = plot_polarization_drc(result, filepath=fig_dir / f"drc.{figure_format}")
                plt.close(figure)

        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _add_polarization_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``polarization`` command parser."""

    polarization_parser = subparsers.add_parser(
        "polarization",
        help="Run an electrochemical polarization sweep + Tafel fit.",
    )
    polarization_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    polarization_parser.add_argument(
        "--runtime",
        default=None,
        help="Optional runtime.yaml override file.",
    )
    polarization_parser.add_argument(
        "--u-min", type=float, required=True, help="Lower bound of potential sweep (V)."
    )
    polarization_parser.add_argument(
        "--u-max", type=float, required=True, help="Upper bound of potential sweep (V)."
    )
    polarization_parser.add_argument(
        "--n-points", type=int, default=21, help="Number of potential grid points."
    )
    polarization_parser.add_argument(
        "--site-density", type=float, required=True, help="Active-site density per cm^2."
    )
    polarization_parser.add_argument(
        "--n-electrons",
        default=None,
        help="Comma-separated 'label=n' entries (default: 1 electron per reaction).",
    )
    polarization_parser.add_argument(
        "--eta-min", type=float, default=None, help="Lower end of Tafel fit window (V)."
    )
    polarization_parser.add_argument(
        "--eta-max", type=float, default=None, help="Upper end of Tafel fit window (V)."
    )
    polarization_parser.add_argument(
        "--equilibrium-potential",
        type=float,
        default=0.0,
        help="Reference potential used for overpotential in the Tafel fit (V).",
    )
    polarization_parser.add_argument(
        "--uncompensated-resistance",
        type=float,
        default=0.0,
        help="Optional uncompensated ohmic resistance R_u (Ohm m^2).",
    )
    polarization_parser.add_argument(
        "--faradaic-efficiencies",
        action="store_true",
        help="Compute partial currents and Faradaic efficiencies across the sweep.",
    )
    polarization_parser.add_argument(
        "--reaction-orders",
        action="store_true",
        help="Compute potential-dependent apparent gas reaction orders.",
    )
    polarization_parser.add_argument(
        "--ph-order",
        action="store_true",
        help="Compute potential-dependent apparent pH reaction order.",
    )
    polarization_parser.add_argument(
        "--drc",
        action="store_true",
        help="Compute potential-dependent Campbell Degree of Rate Control.",
    )
    polarization_parser.add_argument("--output", default=None, help="Write JSON result here.")
    polarization_parser.add_argument(
        "--figure-dir",
        default=None,
        help="If given, write polarization + Tafel figures into this directory.",
    )
    polarization_parser.add_argument(
        "--figure-format",
        choices=("png", "pdf", "svg", "tiff"),
        default="png",
        help="File format for the figures written to --figure-dir (default: png).",
    )
    polarization_parser.set_defaults(handler=_handle_polarization_command)
