#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Sensitivity-analysis utilities for HetKin mean-field models.
"""

from __future__ import annotations

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .consistency import (
    ConsistencyReport,
    CycleViolation,
    DetailedBalanceViolation,
    check_detailed_balance,
    check_free_energy_cycles,
    check_thermodynamic_consistency,
)
from .diagnostics import ReactionDiagnostics, reaction_diagnostics
from .drc import thermodynamic_degree_rate_control
from .drc_extrapolation import (
    equilibrium_perturbed_parameters,
    integrated_rate_control_extrapolation,
)
from .fim import FisherInformationResult, fisher_information
from .flux import FluxAnalysisResult, ReactionFlux, compute_flux_analysis
from .free_energy_diagram import (
    FreeEnergyDiagram,
    FreeEnergyStep,
    compute_free_energy_diagram,
)
from .isotherm import (
    IsothermResult,
    adsorption_equilibrium_constants,
    compute_isotherm,
    kinetic_isotherm,
    langmuir_isotherm,
    thermodynamic_isotherm,
)
from .projection import (
    AdjointCorrectedFD,
    DisplacedResidualProjection,
    adjoint_corrected_fd,
    project_displaced_residual,
)
from .sabatier import (
    SabatierAnalysis,
    SabatierLeg,
    SabatierPeak,
    SurfaceAnnotation,
    VolcanoAnnotation,
    compute_sabatier_legs,
    compute_selectivity_surface,
    find_sabatier_peak,
    sabatier_analysis,
)
from .sensitivity import (
    apparent_activation_energy,
    degree_rate_control,
    degree_rate_control_batch,
    degree_selectivity_control,
    energy_sensitivity,
    profile_sensitivity,
    reaction_order,
    trajectory_sensitivity,
)
from .stability import (
    KineticStabilityResult,
    kinetic_stability_analysis,
    kinetic_stability_eigenvalues,
    kinetic_stability_matrix,
    leading_stability_rate,
)
from .tof import (
    SiteTypeTOF,
    count_events_by_site_type,
    per_site_type_tof,
)

__all__ = [
    "AdjointCorrectedFD",
    "ConsistencyReport",
    "DisplacedResidualProjection",
    "FisherInformationResult",
    "IsothermResult",
    "KineticStabilityResult",
    "ReactionDiagnostics",
    "CycleViolation",
    "DetailedBalanceViolation",
    "FluxAnalysisResult",
    "FreeEnergyDiagram",
    "FreeEnergyStep",
    "ReactionFlux",
    "SabatierAnalysis",
    "SabatierLeg",
    "SabatierPeak",
    "SiteTypeTOF",
    "SurfaceAnnotation",
    "VolcanoAnnotation",
    "adsorption_equilibrium_constants",
    "adjoint_corrected_fd",
    "apparent_activation_energy",
    "check_detailed_balance",
    "check_free_energy_cycles",
    "check_thermodynamic_consistency",
    "compute_flux_analysis",
    "compute_free_energy_diagram",
    "compute_isotherm",
    "compute_sabatier_legs",
    "compute_selectivity_surface",
    "count_events_by_site_type",
    "degree_rate_control",
    "degree_rate_control_batch",
    "degree_selectivity_control",
    "energy_sensitivity",
    "equilibrium_perturbed_parameters",
    "find_sabatier_peak",
    "fisher_information",
    "integrated_rate_control_extrapolation",
    "kinetic_isotherm",
    "kinetic_stability_analysis",
    "kinetic_stability_eigenvalues",
    "kinetic_stability_matrix",
    "langmuir_isotherm",
    "leading_stability_rate",
    "per_site_type_tof",
    "profile_sensitivity",
    "project_displaced_residual",
    "reaction_diagnostics",
    "reaction_order",
    "sabatier_analysis",
    "thermodynamic_degree_rate_control",
    "thermodynamic_isotherm",
    "trajectory_sensitivity",
]
