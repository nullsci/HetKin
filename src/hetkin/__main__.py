#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Enable ``python -m hetkin`` as the public CLI entry point.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import sys

from .core.runtime import (
    configure_runtime_environment,
    consume_runtime_cli_options,
    probe_nvidia_smi,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Module entry point matching the ``hetkin`` console launcher."""

    effective_argv = sys.argv[1:] if argv is None else list(argv)
    try:
        cleaned_argv = consume_runtime_cli_options(effective_argv, env=os.environ)
    except ValueError as exc:
        print(f"hetkin: {exc}", file=sys.stderr)
        return 2
    configure_runtime_environment(
        os.environ,
        probe=(
            (lambda: ())
            if any(tok in {"-h", "--help"} for tok in cleaned_argv)
            else probe_nvidia_smi
        ),
    )
    from .cli import main as cli_main

    return cli_main(cleaned_argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
