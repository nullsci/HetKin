"""Differentiable parameter inversion and uncertainty quantification."""

from __future__ import annotations

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.observations.channels import ChannelObservationModel, ObservableSpec

from .design import DesignCandidate, design_next, information_gain_summary
from .identifiability import (
    IdentifiabilityResult,
    fim_spectrum,
    fisher_information,
    identifiability_summary,
    parameter_correlations,
    profile_likelihood,
    structural_identifiability,
    structural_rank,
)
from .laplace import LaplaceResult, laplace_posterior
from .map_fit import (
    MAPOptimizationResult,
    MAPOptimizer,
    check_gradient,
    check_hessian,
    optimize_map,
)
from .mcmc import (
    SamplingResult,
    hmc_sample,
    nuts_sample,
    r_hat,
    sample_hmc,
    sample_nuts,
    summarize_chains,
)
from .mechanism_selection import (
    MechanismComparison,
    approximate_loo,
    compare_mechanisms,
    mechanism_comparison,
    posterior_predictive,
    posterior_predictive_check,
    predictive_log_likelihood,
    waic,
)
from .parameters import (
    ParameterCategory,
    ParameterSpec,
    ParameterTransform,
    ParameterVector,
    TransformKind,
    inverse_transform,
    transform,
)
from .problem import (
    GaussianPrior,
    InferenceProblem,
    MAPResult,
    PosteriorResult,
    ThermodynamicConsistencyError,
)
from .protocol import ExperimentProtocol
from .residuals import implicit_residual_jacobian
from .transient import TransientInferenceProblem

__all__ = [
    "DesignCandidate",
    "ExperimentProtocol",
    "GaussianPrior",
    "IdentifiabilityResult",
    "InferenceProblem",
    "LaplaceResult",
    "MAPOptimizationResult",
    "MAPOptimizer",
    "ChannelObservationModel",
    "MAPResult",
    "MechanismComparison",
    "ObservableSpec",
    "ParameterCategory",
    "ParameterSpec",
    "ParameterTransform",
    "ParameterVector",
    "PosteriorResult",
    "SamplingResult",
    "ThermodynamicConsistencyError",
    "TransformKind",
    "TransientInferenceProblem",
    "approximate_loo",
    "compare_mechanisms",
    "check_gradient",
    "check_hessian",
    "design_next",
    "fim_spectrum",
    "fisher_information",
    "hmc_sample",
    "identifiability_summary",
    "implicit_residual_jacobian",
    "information_gain_summary",
    "inverse_transform",
    "laplace_posterior",
    "mechanism_comparison",
    "nuts_sample",
    "optimize_map",
    "parameter_correlations",
    "posterior_predictive",
    "posterior_predictive_check",
    "predictive_log_likelihood",
    "profile_likelihood",
    "r_hat",
    "sample_hmc",
    "sample_nuts",
    "structural_identifiability",
    "structural_rank",
    "summarize_chains",
    "transform",
    "waic",
]
