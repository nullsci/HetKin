"""Lightweight CLI startup helpers with zero scientific/plotting imports.

Everything imported here must remain stdlib-only (plus ``hetkin.cli.logo``,
which itself defers ``pyfiglet``/``rich`` until ``print_logo()`` is called) so
``hetkin --help`` and parser construction avoid initializing JAX, Diffrax,
SciPy, or Matplotlib.
"""

from __future__ import annotations

import argparse
import math

from hetkin.cli.logo import print_logo, should_print_logo

_BATCH_RERUN_SELECTABLE_STATUSES = ("failed", "incomplete", "pending")
_CLI_RUN_EXECUTABLE_MODES = (
    "steady_state",
    "transient",
    "reactor_profile",
    "polarization",
    "trajectory",
    "kmc_steady_state",
)
_CLI_INIT_CASE_MODES = ("steady_state", "transient", "trajectory")


def _required_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and (text.isdigit() or (text[0] in {"+", "-"} and text[1:].isdigit())):
            return int(text)
    raise ValueError(f"{field_name} must be an integer")


def _required_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    return numeric


def _register_batch_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Shared CLI arguments for ``hetkin batch run`` and ``hetkin sweep run``."""

    parser.add_argument(
        "input",
        help="Canonical batch map JSON/YAML produced by `hetkin sweep` or compatible tooling.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the batch output directory (defaults to <input>.batch/).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume pending or incomplete cases from the durable batch result index "
            "(fallback: existing lock when no index is present)."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Rerun failed and incomplete cases from the durable batch result index "
            "(fallback: existing lock when no index is present)."
        ),
    )
    parser.add_argument(
        "--case-id",
        dest="case_ids",
        action="append",
        default=None,
        help="Restrict execution to one or more case ids from the batch map. Can be repeated.",
    )
    parser.add_argument(
        "--case-id-file",
        default=None,
        help=(
            "Restrict execution to case ids listed in this file, one case id per line. "
            "Blank lines and `#` comments are ignored."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of local worker processes for selected cases. "
            "Default is 1; values >1 are bounded local concurrency, not a scheduler."
        ),
    )
    parser.add_argument(
        "--case-timeout-s",
        type=float,
        default=None,
        help=(
            "Per-case wall-time timeout in seconds. Timed-out local worker processes "
            "are terminated and marked as recoverable failed cases."
        ),
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop scheduling additional selected cases after the first failed case.",
    )
    parser.add_argument(
        "--write-figures",
        action="store_true",
        help="Write case-local figure artifacts for successful executions.",
    )
    parser.add_argument(
        "--figure-format",
        choices=("png", "pdf", "svg", "tiff"),
        default=None,
        help=(
            "Figure file format for --write-figures case artifacts. Default keeps the "
            "current behaviour (PNG polarization plots; canonical bundles write their "
            "default pdf+png set); a single requested format replaces both."
        ),
    )


__all__ = [
    "_BATCH_RERUN_SELECTABLE_STATUSES",
    "_CLI_INIT_CASE_MODES",
    "_CLI_RUN_EXECUTABLE_MODES",
    "_register_batch_run_arguments",
    "_required_float",
    "_required_int",
    "print_logo",
    "should_print_logo",
]
