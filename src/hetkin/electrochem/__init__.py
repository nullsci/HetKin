#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Electrochemical modeling exports.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .barriers import (
    ButlerVolmerBarrierProvider,
    DetailedBalanceDiagnostic,
    ElectrochemicalBarrierProvider,
    ElectrochemicalState,
    ReversibleRatePath,
    reversible_rate_path,
)
from .boundary_layer import (
    BoundaryLayer,
    BoundaryLayerSolution,
    BoundaryLayerSteadySolution,
    HomogeneousReactionRule,
    make_homogeneous_reaction_source,
)
from .coupled_boundary_layer import (
    BoundaryLayerComponent,
    CoupledBoundaryLayerComponent,
    CoupledBoundaryLayerModel,
    CoupledBoundaryLayerSolution,
    CoupledBoundaryLayerSteadySolution,
    CoupledPolarizationResult,
)
from .current import (
    CurrentDecomposition,
    butler_volmer_current_density,
    capacitive_current_density,
    decompose_current_density,
    faradaic_current_density,
    faradaic_efficiencies,
    partial_faradaic_current_densities,
    total_current_density,
)
from .gas_diffusion_electrode import (
    GasDiffusionElectrodeModel,
    GDEPolarizationResult,
    GDESteadySolution,
)
from .ir_drop import IRDropResult, implicit_ir_drop_derivative, solve_ir_drop
from .marcus import (
    MarcusBarrierProvider,
    MarcusHushChidseyBarrierProvider,
    marcus_activation_barrier,
    marcus_hush_chidsey_barrier_ev,
    marcus_hush_chidsey_log_rate_factor,
)
from .microenvironment import (
    FaradaicFluxRule,
    MicroenvironmentResult,
    carbonate_buffer_rules,
    faradaic_efficiencies_to_surface_fluxes,
    make_aqueous_carbonate_source,
    partial_currents_to_surface_fluxes,
    solve_microenvironment_from_currents,
)
from .model import (
    ComputationalHydrogenElectrode,
    ElectrochemicalMicrokineticModel,
    PolarizationResult,
    TafelFitResult,
)
from .poisson_nernst_planck import (
    CoupledEDLMicrokineticModel,
    CoupledEDLSolution,
    CoupledEDLSteadySolution,
    EDLBoundaryLayerComponent,
    PNPPolarizationResult,
    PNPSolution,
    PNPSteadySolution,
    PoissonNernstPlanckModel,
    build_edl_grid,
    smooth_steric_gamma,
    water_pkw,
)
from .protocol import PotentialProtocol, PotentialWaveform

__all__ = [
    "BoundaryLayer",
    "BoundaryLayerComponent",
    "BoundaryLayerSolution",
    "BoundaryLayerSteadySolution",
    "CoupledBoundaryLayerComponent",
    "CoupledBoundaryLayerModel",
    "CoupledBoundaryLayerSolution",
    "CoupledBoundaryLayerSteadySolution",
    "CoupledEDLMicrokineticModel",
    "CoupledEDLSolution",
    "CoupledEDLSteadySolution",
    "EDLBoundaryLayerComponent",
    "CoupledPolarizationResult",
    "FaradaicFluxRule",
    "HomogeneousReactionRule",
    "MicroenvironmentResult",
    "PNPPolarizationResult",
    "PNPSolution",
    "PNPSteadySolution",
    "PoissonNernstPlanckModel",
    "build_edl_grid",
    "carbonate_buffer_rules",
    "faradaic_efficiencies_to_surface_fluxes",
    "make_aqueous_carbonate_source",
    "make_homogeneous_reaction_source",
    "partial_currents_to_surface_fluxes",
    "solve_microenvironment_from_currents",
    "ButlerVolmerBarrierProvider",
    "ComputationalHydrogenElectrode",
    "CurrentDecomposition",
    "DetailedBalanceDiagnostic",
    "ElectrochemicalBarrierProvider",
    "ElectrochemicalMicrokineticModel",
    "ElectrochemicalState",
    "GDEPolarizationResult",
    "GDESteadySolution",
    "GasDiffusionElectrodeModel",
    "IRDropResult",
    "MarcusBarrierProvider",
    "MarcusHushChidseyBarrierProvider",
    "PolarizationResult",
    "PotentialProtocol",
    "PotentialWaveform",
    "ReversibleRatePath",
    "TafelFitResult",
    "butler_volmer_current_density",
    "capacitive_current_density",
    "decompose_current_density",
    "faradaic_current_density",
    "faradaic_efficiencies",
    "implicit_ir_drop_derivative",
    "marcus_activation_barrier",
    "marcus_hush_chidsey_barrier_ev",
    "marcus_hush_chidsey_log_rate_factor",
    "partial_faradaic_current_densities",
    "reversible_rate_path",
    "solve_ir_drop",
    "total_current_density",
    "smooth_steric_gamma",
    "water_pkw",
]
