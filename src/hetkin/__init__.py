#!/usr/bin/env python3
"""HetKin package root with lazy public exports.

Importing lightweight subpackages such as :mod:`hetkin.schema` must not initialize
JAX or probe accelerator backends. Runtime environment defaults are installed here,
but JAX-backed modules are imported only when their public attributes are requested.
"""

from __future__ import annotations

from importlib import import_module
import os
from typing import Any

from .core.runtime import configure_runtime_environment

# Environment-only setup is safe for schema/CLI validation processes and runs before
# any later JAX import. ``JAX_ENABLE_X64`` is the environment equivalent of the old
# eager ``jax.config.update("jax_enable_x64", True)`` package-root side effect.
os.environ.setdefault("JAX_ENABLE_X64", "1")
# Package import performs environment normalization only. Accelerator probing is
# deliberately deferred to explicit runtime entry points so schema validation never
# launches ``nvidia-smi`` or initializes a device backend.
configure_runtime_environment(os.environ, probe=lambda: ())

_EXPORTS: dict[str, tuple[str, str]] = {
    "ElementaryStep": (".core", "ElementaryStep"),
    "HetKinError": (".core", "HetKinError"),
    "Reaction": (".core", "Reaction"),
    "Species": (".core", "Species"),
    "SpeciesRole": (".core", "SpeciesRole"),
    "SteadyStateResult": (".core", "SteadyStateResult"),
    "ReactionEquation": (".core", "ReactionEquation"),
    "ReactionNetwork": (".core", "ReactionNetwork"),
    "ReactionTerm": (".core", "ReactionTerm"),
    "SecondOrderCoverageInteraction": (".core", "SecondOrderCoverageInteraction"),
    "SpeciesCoverageInteraction": (".core", "SpeciesCoverageInteraction"),
    "ThermoKineticParameters": (".core", "ThermoKineticParameters"),
    "activation_barriers": (".core", "activation_barriers"),
    "arrhenius_rate_constants": (".core", "arrhenius_rate_constants"),
    "build_reaction_network": (".core", "build_reaction_network"),
    "pack_reaction_parameters": (".core", "pack_reaction_parameters"),
    "pack_species_energies": (".core", "pack_species_energies"),
    "parse_reaction_equation": (".core", "parse_reaction_equation"),
    "reaction_free_energies": (".core", "reaction_free_energies"),
    "species_energy_shift": (".core", "species_energy_shift"),
    "apparent_activation_energy": (".analysis", "apparent_activation_energy"),
    "degree_rate_control": (".analysis", "degree_rate_control"),
    "degree_selectivity_control": (".analysis", "degree_selectivity_control"),
    "energy_sensitivity": (".analysis", "energy_sensitivity"),
    "reaction_order": (".analysis", "reaction_order"),
    "ComputationalHydrogenElectrode": (".electrochem", "ComputationalHydrogenElectrode"),
    "ElectrochemicalMicrokineticModel": (".electrochem", "ElectrochemicalMicrokineticModel"),
    "PolarizationResult": (".electrochem", "PolarizationResult"),
    "TafelFitResult": (".electrochem", "TafelFitResult"),
    "compile_problem": (".compile", "compile_problem"),
    "AcceleratedKMC": (".lattice", "AcceleratedKMC"),
    "BatchMeansResult": (".lattice", "BatchMeansResult"),
    "CanonicalZGBModel": (".lattice", "CanonicalZGBModel"),
    "Cluster": (".lattice", "Cluster"),
    "ClusterExpansion": (".lattice", "ClusterExpansion"),
    "EventDrivenKMC": (".lattice", "EventDrivenKMC"),
    "Lattice": (".lattice", "Lattice"),
    "MultiSiteLattice": (".lattice", "MultiSiteLattice"),
    "SiteDefinition": (".lattice", "SiteDefinition"),
    "TemporalAccelerationConfig": (".lattice", "TemporalAccelerationConfig"),
    "batch_means_coverage": (".lattice", "batch_means_coverage"),
    "batch_means_tof": (".lattice", "batch_means_tof"),
    "BatchReactor": (".meanfield", "BatchReactor"),
    "ContinuousStirredTankReactor": (".meanfield", "ContinuousStirredTankReactor"),
    "MicrokineticModel": (".meanfield", "MicrokineticModel"),
    "PlugFlowReactor": (".meanfield", "PlugFlowReactor"),
    "ReactorProfile": (".meanfield", "ReactorProfile"),
    "ReactorProfileWithTemperature": (".meanfield", "ReactorProfileWithTemperature"),
    "TransientSolution": (".meanfield", "TransientSolution"),
    "FrozenThermo": (".thermo", "FrozenThermo"),
    "HarmonicAdsorbateThermo": (".thermo", "HarmonicAdsorbateThermo"),
    "HinderedAdsorbateThermo": (".thermo", "HinderedAdsorbateThermo"),
    "IdealGasThermo": (".thermo", "IdealGasThermo"),
    "ShomateGasThermo": (".thermo", "ShomateGasThermo"),
    "ThermoRecord": (".thermo", "ThermoRecord"),
    "ThermoRecordResolution": (".thermo", "ThermoRecordResolution"),
    "ZeroPointThermo": (".thermo", "ZeroPointThermo"),
    "get_janaf_record": (".thermo", "get_janaf_record"),
    "get_shomate_record": (".thermo", "get_shomate_record"),
    "get_shomate_thermo": (".thermo", "get_shomate_thermo"),
    "get_thermo_record": (".thermo", "get_thermo_record"),
    "list_thermo_species": (".thermo", "list_thermo_species"),
    "resolve_thermo_record": (".thermo", "resolve_thermo_record"),
    "sticking_prefactor": (".thermo", "sticking_prefactor"),
    "tst_prefactor": (".thermo", "tst_prefactor"),
    "DoubleLayerCorrection": (".schema", "DoubleLayerCorrection"),
    "HBondCorrection": (".schema", "HBondCorrection"),
    "DescriptorGrid": (".sweep", "DescriptorGrid"),
    "DescriptorSweep": (".sweep", "DescriptorSweep"),
    "SweepResult": (".sweep", "SweepResult"),
    "BEPFitter": (".scaling", "BEPFitter"),
    "BEPResult": (".scaling", "BEPResult"),
    "LinearScalingFitter": (".scaling", "LinearScalingFitter"),
    "LinearScalingResult": (".scaling", "LinearScalingResult"),
    "pca_descriptor_scores": (".scaling", "pca_descriptor_scores"),
    "select_optimal_descriptors": (".scaling", "select_optimal_descriptors"),
    "DescriptorSurface2D": (".plots.grid2d", "DescriptorSurface2D"),
    "DescriptorSurfaceMatrix2D": (".plots.grid2d", "DescriptorSurfaceMatrix2D"),
}

_LAZY_MODULES = {
    "analysis",
    "artifacts",
    "compile",
    "electrochem",
    "execution",
    "lattice",
    "meanfield",
    "plots",
    "scaling",
    "schema",
    "sweep",
    "thermo",
    "widgets",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve package-root compatibility exports without eager heavy imports."""

    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attribute_name = target
        value = getattr(import_module(module_name, __name__), attribute_name)
        globals()[name] = value
        return value
    if name in _LAZY_MODULES:
        value = import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_MODULES)
