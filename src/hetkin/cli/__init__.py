"""Public command-line entry point for the canonical HetKin execution chain."""

from __future__ import annotations

import sys

from hetkin.cli._bootstrap import _required_int, print_logo, should_print_logo
from hetkin.cli.parser import build_parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""

    eff = sys.argv[1:] if argv is None else argv
    if should_print_logo(eff):
        print_logo()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler_result = args.handler(args)
    return _required_int(handler_result, field_name="command exit code")


__all__ = ["build_parser", "main"]
