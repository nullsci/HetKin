#!/usr/bin/env python3
"""Helpers for lazy loading of optional runtime dependencies."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any


def require_optional_module(
    module_name: str,
    *,
    extra: str,
    feature: str | None = None,
) -> ModuleType:
    """Import an optional dependency or raise an actionable ``ImportError``."""

    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        root_pkg = module_name.split(".")[0]
        if exc.name and exc.name.split(".")[0] != root_pkg:
            raise
        target = feature or f"module '{module_name}'"
        raise ImportError(
            f"{target} requires optional dependency '{root_pkg}'. "
            f"Install the third-party package with: pip install '{root_pkg}'. "
            f"The matching HetKin extra '{extra}' is available from the distributed "
            "HetKin package (HetKin is not published on PyPI)."
        ) from exc


def require_matplotlib(*, feature: str = "hetkin visualization") -> Any:
    """Lazily import ``matplotlib`` for the optional ``viz`` extra."""

    return require_optional_module("matplotlib", extra="viz", feature=feature)


def require_matplotlib_pyplot(*, feature: str = "hetkin plotting") -> Any:
    """Lazily import ``matplotlib.pyplot`` for the optional ``viz`` extra."""

    return require_optional_module("matplotlib.pyplot", extra="viz", feature=feature)


def require_networkx(*, feature: str = "graph visualization") -> Any:
    """Lazily import ``networkx`` for the optional ``viz`` extra."""

    return require_optional_module("networkx", extra="viz", feature=feature)


__all__ = [
    "require_matplotlib",
    "require_matplotlib_pyplot",
    "require_networkx",
    "require_optional_module",
]
