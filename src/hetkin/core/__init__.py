#!/usr/bin/env python3
"""JAX-native reaction-network core and shared domain vocabulary.

This package is the leaf layer of HetKin. It holds two kinds of module:

* shared, JAX-free vocabulary that every other layer may import freely —
  ``errors``, ``versions``, ``species``, ``mechanism``, ``result``, ``units``,
  ``capabilities``, ``provenance``, ``release_benchmarks``;
* JAX-native reaction-network primitives and the coupled-runtime contracts —
  ``barriers``, ``blowers_masel``, ``coverage``, ``energies``, ``equilibrium``,
  ``network``, ``parser``, ``rates``, ``sticking``, ``thermo``, ``types``,
  ``components``, plus the ``runtime`` environment bootstrap.

Exports are lazy on purpose: ``import hetkin.core`` must not initialize JAX, so
that JAX-free consumers such as :mod:`hetkin.schema` can depend on the shared
vocabulary without paying for a device backend. Attribute access resolves the
owning submodule on demand (the same pattern :mod:`hetkin` uses at the package
root). Import the concrete submodule directly when you want an explicit
dependency, e.g. ``from hetkin.core.errors import HetKinError``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # real types for static checkers; never imported at runtime
    from .blowers_masel import blowers_masel_barrier
    from .coverage import (
        CoverageInteractionModel,
        InteractionResponseParameters,
        LinearCoverageInteraction,
        PiecewiseLinearCoverageInteraction,
        PolynomialCoverageInteraction,
        SecondOrderCoverageInteraction,
        SpeciesCoverageInteraction,
        coverage_lateral_shift,
        coverage_response_function,
        species_energy_shift,
    )
    from .errors import HetKinError
    from .mechanism import ElementaryStep, Reaction
    from .network import (
        build_reaction_network,
        pack_reaction_parameters,
        pack_species_energies,
    )
    from .parser import parse_reaction_equation
    from .provenance import summarize_case_provenance
    from .result import MicrokineticSteadyStateResult, SteadyStateResult
    from .species import Species, SpeciesRole
    from .sticking import sticking_prefactor_and_exponent, sticking_to_rate_constant
    from .thermo import (
        activation_barriers,
        arrhenius_rate_constants,
        reaction_free_energies,
        reverse_activation_barriers,
        reverse_arrhenius_rate_constants,
        transition_state_energies,
    )
    from .types import (
        ReactionEquation,
        ReactionNetwork,
        ReactionTerm,
        ThermoKineticParameters,
    )
    from .versions import CURRENT_SCHEMA_VERSION, SCHEMA_VERSION

# name -> owning submodule, for the vocabulary and primitives this package
# re-exports. Keeping this table free of imports is what keeps the package lazy.
_EXPORTS: dict[str, str] = {
    # --- shared vocabulary (JAX-free) ---
    "CURRENT_SCHEMA_VERSION": ".versions",
    "SCHEMA_VERSION": ".versions",
    "ElementaryStep": ".mechanism",
    "HetKinError": ".errors",
    "Reaction": ".mechanism",
    "Species": ".species",
    "SpeciesRole": ".species",
    "MicrokineticSteadyStateResult": ".result",
    "SteadyStateResult": ".result",
    "summarize_case_provenance": ".provenance",
    # --- reaction-network primitives (JAX) ---
    "CoverageInteractionModel": ".coverage",
    "InteractionResponseParameters": ".coverage",
    "LinearCoverageInteraction": ".coverage",
    "PiecewiseLinearCoverageInteraction": ".coverage",
    "PolynomialCoverageInteraction": ".coverage",
    "ReactionEquation": ".types",
    "ReactionNetwork": ".types",
    "ReactionTerm": ".types",
    "SecondOrderCoverageInteraction": ".coverage",
    "SpeciesCoverageInteraction": ".coverage",
    "ThermoKineticParameters": ".types",
    "activation_barriers": ".thermo",
    "arrhenius_rate_constants": ".thermo",
    "blowers_masel_barrier": ".blowers_masel",
    "build_reaction_network": ".network",
    "coverage_lateral_shift": ".coverage",
    "coverage_response_function": ".coverage",
    "pack_reaction_parameters": ".network",
    "pack_species_energies": ".network",
    "parse_reaction_equation": ".parser",
    "reaction_free_energies": ".thermo",
    "reverse_activation_barriers": ".thermo",
    "reverse_arrhenius_rate_constants": ".thermo",
    "species_energy_shift": ".coverage",
    "sticking_prefactor_and_exponent": ".sticking",
    "sticking_to_rate_constant": ".sticking",
    "transition_state_energies": ".thermo",
}

# Submodules importable as attributes for discovery; nothing here is imported
# until the attribute (or the dotted path) is actually used.
_SUBMODULES = {
    "barriers",
    "blowers_masel",
    "capabilities",
    "components",
    "coverage",
    "energies",
    "equilibrium",
    "errors",
    "mechanism",
    "network",
    "parser",
    "payload",
    "provenance",
    "rates",
    "release_benchmarks",
    "result",
    "runtime",
    "species",
    "sticking",
    "thermo",
    "types",
    "units",
    "versions",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve re-exported names and submodules without eager JAX imports."""

    target = _EXPORTS.get(name)
    if target is not None:
        module = import_module(target, __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        value = import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
