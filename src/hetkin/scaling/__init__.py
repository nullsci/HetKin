#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Scaling relation utilities for descriptor-based catalyst screening.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.scaling.descriptors import (
    CoverageInteractionFitResult,
    FieldStarkFitResult,
    LatentDescriptorModel,
    LatentPrediction,
    build_hea_site_batch_parameters,
    fit_coadsorption_coverage_interaction,
    fit_double_layer_stark_from_fields,
    pca_descriptor_scores,
    screen_mlip_catalyst_sites,
    select_optimal_descriptors,
)
from hetkin.scaling.linear import (
    BEPFitter,
    BEPResult,
    LinearScalingFitter,
    LinearScalingResult,
    project_transition_state_scaling,
)
from hetkin.scaling.thermodynamic import (
    ThermoAxis,
    ThermoAxisKind,
    ThermoDescriptorScaler,
)

__all__ = [
    "BEPFitter",
    "BEPResult",
    "CoverageInteractionFitResult",
    "FieldStarkFitResult",
    "LatentDescriptorModel",
    "LatentPrediction",
    "LinearScalingFitter",
    "LinearScalingResult",
    "ThermoAxis",
    "ThermoAxisKind",
    "ThermoDescriptorScaler",
    "build_hea_site_batch_parameters",
    "fit_coadsorption_coverage_interaction",
    "fit_double_layer_stark_from_fields",
    "pca_descriptor_scores",
    "project_transition_state_scaling",
    "screen_mlip_catalyst_sites",
    "select_optimal_descriptors",
]
