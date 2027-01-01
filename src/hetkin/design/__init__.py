"""Active experiment design utilities.

The design layer deliberately works with ordinary callables and serializable
candidate descriptions.  It does not import or mutate the physical solver.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .artifacts import NextExperimentArtifact
from .bayesian_optimization import (
    GaussianProcessRegressor,
    batch_bayesian_optimization,
    constrained_expected_improvement,
    expected_improvement,
    pareto_front,
    pareto_mask,
)
from .information_gain import batch_information_gain, linear_gaussian_eig
from .mechanism import (
    gaussian_js_divergence,
    js_divergence,
    mechanism_discrimination,
    predictive_js_divergence,
)
from .protocol_optimizer import OptimizationResult, optimize_protocol
from .waveforms import (
    ThreeLevelWaveform,
    TwoLevelWaveform,
    WaveformConstraints,
    WaveformFeasibility,
)

__all__ = [
    "GaussianProcessRegressor",
    "NextExperimentArtifact",
    "OptimizationResult",
    "ThreeLevelWaveform",
    "TwoLevelWaveform",
    "WaveformConstraints",
    "WaveformFeasibility",
    "batch_bayesian_optimization",
    "batch_information_gain",
    "constrained_expected_improvement",
    "expected_improvement",
    "gaussian_js_divergence",
    "js_divergence",
    "linear_gaussian_eig",
    "mechanism_discrimination",
    "pareto_front",
    "pareto_mask",
    "predictive_js_divergence",
    "optimize_protocol",
]
