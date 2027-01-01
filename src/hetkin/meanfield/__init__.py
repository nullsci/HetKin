#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Mean-field microkinetic exports.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from ._batch_solvers import solve_steady_state_batch_log_ratio
from ._steady_solvers import make_model_log_ratio_operator
from .constraints import (
    FeasibilityDiagnostics,
    MultiSiteConstraintMap,
    coverages_to_logits,
    inverse_softmax_coverages,
    logits_to_coverages,
    occupancy_diagnostics,
    softmax_coverages,
    validate_occupancy_matrix,
)
from .continuation import (
    BranchPoint,
    ContinuationResult,
    continue_branch,
    cycles_converged,
    normalized_cycle_difference,
    periodic_cycle_converged,
)
from .energy_balance import energy_source_term, gas_mixture_heat_capacity, heat_of_reaction
from .implicit_diff import (
    ImplicitSolveDiagnostics,
    implicit_root,
    implicit_root_with_diagnostics,
    implicit_steady_state,
    solve_implicit_root,
)
from .isotopes import (
    IsotopeSteadyState,
    IsotopeSwitchExperiment,
    IsotopeSwitchProfile,
)
from .mass_transfer import (
    AxialDispersionProfile,
    MassTransferReactorProfile,
    MultiscaleReactorProfile,
    PorousWashcoat1D,
    WashcoatPelletProfile,
    conductances_from_kc_av,
)
from .model import MicrokineticModel, SteadyStateConditionBatch, TransientSolution
from .multiphase import (
    MultiPhaseModel,
    MultiPhaseSteadyStateResult,
    SurfacePhase,
)
from .reactor_network import (
    NetworkSolution,
    NodeSolution,
    ReactorNetwork,
    pfr_as_cstr_chain,
)
from .reactors import (
    BatchReactor,
    ContinuousStirredTankReactor,
    PlugFlowReactor,
    ReactorProfile,
    ReactorProfileWithTemperature,
)

__all__ = [
    "BatchReactor",
    "BranchPoint",
    "ContinuationResult",
    "continue_branch",
    "ContinuousStirredTankReactor",
    "FeasibilityDiagnostics",
    "ImplicitSolveDiagnostics",
    "IsotopeSteadyState",
    "MultiSiteConstraintMap",
    "IsotopeSwitchExperiment",
    "IsotopeSwitchProfile",
    "MicrokineticModel",
    "MultiPhaseModel",
    "MultiPhaseSteadyStateResult",
    "NetworkSolution",
    "NodeSolution",
    "PlugFlowReactor",
    "pfr_as_cstr_chain",
    "ReactorNetwork",
    "ReactorProfile",
    "ReactorProfileWithTemperature",
    "SurfacePhase",
    "SteadyStateConditionBatch",
    "TransientSolution",
    "coverages_to_logits",
    "cycles_converged",
    "implicit_root",
    "implicit_root_with_diagnostics",
    "implicit_steady_state",
    "inverse_softmax_coverages",
    "logits_to_coverages",
    "make_model_log_ratio_operator",
    "normalized_cycle_difference",
    "occupancy_diagnostics",
    "periodic_cycle_converged",
    "softmax_coverages",
    "solve_implicit_root",
    "solve_steady_state_batch_log_ratio",
    "validate_occupancy_matrix",
    "energy_source_term",
    "gas_mixture_heat_capacity",
    "heat_of_reaction",
    "AxialDispersionProfile",
    "MassTransferReactorProfile",
    "MultiscaleReactorProfile",
    "PorousWashcoat1D",
    "WashcoatPelletProfile",
    "conductances_from_kc_av",
]
