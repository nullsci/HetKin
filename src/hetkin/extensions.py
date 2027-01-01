#!/usr/bin/env python3
"""Extension discovery and loading for HetKin optional capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

EXTENSION_GROUP = "hetkin.extensions"

_BUILTIN_EXTENSIONS: dict[str, str] = {
    "meanfield": "hetkin.meanfield",
    "electrochem": "hetkin.electrochem",
    "lattice": "hetkin.lattice",
    "ml": "hetkin.ml",
    "viz": "hetkin.plots.style",
}

_EXTENSION_EXTRAS: dict[str, str] = {
    "lattice": "lattice",
    "ml": "ml",
    "viz": "viz",
}


@dataclass(frozen=True, slots=True)
class ExtensionSpec:
    """Registered extension entry point or built-in fallback."""

    name: str
    value: str
    group: str = EXTENSION_GROUP


def discover_extensions(*, group: str = EXTENSION_GROUP) -> dict[str, ExtensionSpec]:
    """Return registered extensions keyed by name without importing targets eagerly."""

    discovered: dict[str, ExtensionSpec] = {}
    if group == EXTENSION_GROUP:
        for name, value in _BUILTIN_EXTENSIONS.items():
            discovered[name] = ExtensionSpec(name=name, value=value, group=group)
    for ep in entry_points(group=group):
        discovered[ep.name] = ExtensionSpec(name=ep.name, value=ep.value, group=group)
    return dict(sorted(discovered.items()))


def load_extension(name: str, *, group: str = EXTENSION_GROUP) -> Any:
    """Import and return the target object for extension ``name``."""

    specs = discover_extensions(group=group)
    spec = specs.get(name)
    if spec is None:
        raise KeyError(f"unknown HetKin extension {name!r}; available: {sorted(specs)}")
    module_name, sep, attr_name = spec.value.partition(":")
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        extra = _EXTENSION_EXTRAS.get(name)
        if extra is not None:
            raise ImportError(
                f"HetKin extension {name!r} requires optional dependencies from extra "
                f"'{extra}': pip install 'hetkin[{extra}]'"
            ) from exc
        raise
    return getattr(module, attr_name) if sep else module


__all__ = [
    "EXTENSION_GROUP",
    "ExtensionSpec",
    "discover_extensions",
    "load_extension",
]
