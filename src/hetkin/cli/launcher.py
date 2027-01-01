#!/usr/bin/env python3
"""
Standalone HetKin CLI launcher.

This module intentionally lives outside the ``hetkin`` package so it can parse
runtime device flags before importing ``hetkin`` and triggering JAX setup.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import sys

from hetkin.core.runtime import (
    configure_runtime_environment,
    consume_runtime_cli_options,
    probe_nvidia_smi,
)


def _should_probe_gpu(argv: Sequence[str]) -> bool:
    return not any(token in {"-h", "--help"} for token in argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Launcher entry point used by the installed ``hetkin`` command."""

    effective_argv = sys.argv[1:] if argv is None else list(argv)
    try:
        cleaned_argv = consume_runtime_cli_options(effective_argv, env=os.environ)
    except ValueError as exc:
        print(f"hetkin: {exc}", file=sys.stderr)
        return 2

    configure_runtime_environment(
        os.environ,
        probe=probe_nvidia_smi if _should_probe_gpu(cleaned_argv) else (lambda: ()),
    )

    from hetkin.cli import main as cli_main

    return cli_main(cleaned_argv)


__all__ = ["consume_runtime_cli_options", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
