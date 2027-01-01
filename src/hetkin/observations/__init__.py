"""Multimodal observation operators for canonical HetKin physical trajectories."""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .base import (
    IdentityObservationModel,
    ObservationModel,
    ObservationOperator,
    Trajectory,
    interpolate_trajectory,
    trajectory_times,
    trajectory_values,
)
from .channels import ChannelObservationModel, ObservableSpec
from .chromatography import (
    GCObservationModel,
    NMRObservationModel,
    SamplingWindowObservationModel,
    sampling_window_average,
)
from .current import (
    CurrentObservationModel,
    EISObservationModel,
    baseline_drift,
    equivalent_circuit_impedance,
    low_pass_filter,
    select_current_channel,
)
from .dems import (
    DEMSObservationModel,
    calibrated_kernel,
    causal_convolution,
    exponential_kernel,
    gamma_kernel,
)
from .factory import (
    available_observation_operators,
    create_observation_model,
    observation_model_from_dict,
    observation_model_to_dict,
    serialize_observation_model,
)
from .likelihoods import (
    calibrated_covariance_log_likelihood,
    gaussian_log_likelihood,
    log_likelihood,
    lognormal_log_likelihood,
    no_noise_log_likelihood,
    poisson_log_likelihood,
    relative_gaussian_log_likelihood,
    student_t_log_likelihood,
)
from .spectroscopy import IRObservationModel, RamanObservationModel, SpectroscopyObservationModel
from .xas import XASObservationModel, XRDObservationModel

__all__ = [
    "ChannelObservationModel",
    "CurrentObservationModel",
    "DEMSObservationModel",
    "EISObservationModel",
    "GCObservationModel",
    "IRObservationModel",
    "IdentityObservationModel",
    "NMRObservationModel",
    "ObservableSpec",
    "ObservationModel",
    "ObservationOperator",
    "RamanObservationModel",
    "SamplingWindowObservationModel",
    "SpectroscopyObservationModel",
    "Trajectory",
    "XASObservationModel",
    "XRDObservationModel",
    "available_observation_operators",
    "baseline_drift",
    "calibrated_covariance_log_likelihood",
    "calibrated_kernel",
    "causal_convolution",
    "create_observation_model",
    "equivalent_circuit_impedance",
    "exponential_kernel",
    "gamma_kernel",
    "gaussian_log_likelihood",
    "interpolate_trajectory",
    "log_likelihood",
    "lognormal_log_likelihood",
    "low_pass_filter",
    "no_noise_log_likelihood",
    "observation_model_from_dict",
    "observation_model_to_dict",
    "poisson_log_likelihood",
    "relative_gaussian_log_likelihood",
    "sampling_window_average",
    "select_current_channel",
    "serialize_observation_model",
    "student_t_log_likelihood",
    "trajectory_times",
    "trajectory_values",
]
