#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: HetKin terminal logo rendering helpers.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
import os
import sys

_DEFAULT_FONT = "slant"


def cli_version_string() -> str:
    """Return the installed distribution version, or a fallback when running from a checkout."""
    try:
        return pkg_version("hetkin")
    except PackageNotFoundError:
        return "0.0.0"


def should_print_logo(argv: list[str] | None) -> bool:
    """Return True when the startup banner should be shown.

    Disabled when:
    - ``HETKIN_NO_LOGO=1``
    - ``--quiet`` appears anywhere in the argument list
    - stdout is not a TTY (e.g. pipes, CI logs)
    """

    if os.environ.get("HETKIN_NO_LOGO", "").strip() == "1":
        return False
    args = list(sys.argv[1:] if argv is None else argv)
    if "--quiet" in args:
        return False
    return bool(sys.stdout.isatty())


def print_logo(*, font: str = _DEFAULT_FONT) -> None:
    """Render the HetKin ASCII banner using pyfiglet + Rich when installed."""

    ver = cli_version_string()
    try:
        from pyfiglet import Figlet
        from rich.console import Console
    except ImportError:
        print(f"HetKin v{ver} - Heterogeneous kinetics platform")
        print("Mean-field microkinetics | lattice KMC | electrochemical extensions\n")
        return

    console = Console(soft_wrap=True)
    try:
        fig = Figlet(font=font)
    except (OSError, ValueError):
        fig = Figlet(font="standard")
    logo_text = fig.renderText("HetKin")
    console.print(logo_text, style="bold cyan", end="")
    console.print(
        f"[bold]Heterogeneous kinetics platform[/bold]  [dim]v{ver}[/dim]",
        justify="center",
    )
    console.print(
        "[italic]Mean-field microkinetics | lattice KMC | electrochemical extensions[/italic]",
        justify="center",
        style="dim",
    )
    console.print()
