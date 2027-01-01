#!/usr/bin/env python3
"""Shared diagnostics for optional plotting embellishments."""

from __future__ import annotations

import warnings


def warn_plot_degradation(context: str, exc: Exception) -> None:
    """Report a recoverable plotting failure without hiding programming errors."""

    warnings.warn(
        f"{context} was skipped: {type(exc).__name__}: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )


__all__ = ["warn_plot_degradation"]
