"""Build the public HetKin argument parser."""

from __future__ import annotations

import argparse

from hetkin.cli.commands.batch import _add_batch_parser, _add_dataset_parser
from hetkin.cli.commands.diagnostics import _add_doctor_parser, _add_explain_failure_parser
from hetkin.cli.commands.electrochem import _add_polarization_parser
from hetkin.cli.commands.meta import (
    _add_benchmarks_parser,
    _add_capabilities_parser,
    _add_schema_parser,
    _add_serve_parser,
)
from hetkin.cli.commands.ml import _add_ml_parser
from hetkin.cli.commands.run import (
    _add_init_case_parser,
    _add_migrate_parser,
    _add_run_parser,
    _add_validate_parser,
)
from hetkin.cli.commands.study import (
    _add_compare_mechanisms_parser,
    _add_design_next_parser,
    _add_design_parser,
    _add_fit_parser,
    _add_identify_parser,
    _add_infer_parser,
    _add_optimize_protocol_parser,
    _add_posterior_parser,
    _add_report_parser,
    _add_study_parser,
)
from hetkin.cli.commands.sweep import (
    _add_descriptor_sweep_parser,
    _add_detailed_balance_parser,
    _add_sensitivity_parser,
    _add_sweep_parser,
)
from hetkin.cli.logo import cli_version_string

_COMMAND_WORKFLOW_EPILOG = """\
command groups by workflow:
  Core:          run, validate, migrate, init-case, polarization, sensitivity, detailed-balance
  Batch:         sweep, descriptor-sweep, batch
  Study:         study, fit, infer, design, design-next, optimize-protocol, posterior,
                 identify, compare-mechanisms, report
  Diagnostics:   doctor, explain-failure, capabilities, benchmarks, schema
  ML:            ml, dataset
  Interactive:   serve
"""


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI parser."""

    parser = argparse.ArgumentParser(
        prog="hetkin",
        description=(
            "Run canonical HetKin problems through compile -> execution -> "
            "canonical outputs/artifacts."
        ),
        epilog=(
            _COMMAND_WORKFLOW_EPILOG
            + "Installed `hetkin` launcher also accepts `--device N` before JAX import. "
            "For `python -m hetkin`, use `HETKIN_GPU_DEVICE` instead."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress the startup banner.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=cli_version_string(),
        help="Print the HetKin version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_run_parser(subparsers)
    _add_validate_parser(subparsers)
    _add_migrate_parser(subparsers)
    _add_init_case_parser(subparsers)
    _add_sweep_parser(subparsers)
    _add_descriptor_sweep_parser(subparsers)
    _add_sensitivity_parser(subparsers)
    _add_fit_parser(subparsers)
    _add_infer_parser(subparsers)
    _add_design_next_parser(subparsers)
    _add_posterior_parser(subparsers)
    _add_study_parser(subparsers)
    _add_design_parser(subparsers)
    _add_optimize_protocol_parser(subparsers)
    _add_report_parser(subparsers)
    _add_detailed_balance_parser(subparsers)
    _add_compare_mechanisms_parser(subparsers)
    _add_identify_parser(subparsers)
    _add_polarization_parser(subparsers)
    _add_capabilities_parser(subparsers)
    _add_benchmarks_parser(subparsers)
    _add_batch_parser(subparsers)
    _add_dataset_parser(subparsers)
    _add_ml_parser(subparsers)
    _add_doctor_parser(subparsers)
    _add_explain_failure_parser(subparsers)
    _add_serve_parser(subparsers)
    _add_schema_parser(subparsers)

    return parser
