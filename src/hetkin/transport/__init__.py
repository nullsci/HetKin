"""Conservative one-dimensional transport and homogeneous equilibria."""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .boundary_conditions import (
    DirichletBoundary,
    FirstOrderSurfaceReaction,
    FlowBulkBoundary,
    RobinBoundary,
    SurfaceReactionFlux,
)
from .carbonate import AcidBaseEquilibrium, CarbonateEquilibrium
from .electroneutral import (
    balance_counterion,
    charge_concentration,
    electroneutral_potential_gradient,
    nernst_planck_face_flux,
)
from .finite_volume import FiniteVolumeTransport1D, MassDiagnostics
from .gas_diffusion_layer import GasDiffusionLayer, TransportRegion
from .grid import FiniteVolumeGrid1D

__all__ = [
    "AcidBaseEquilibrium",
    "CarbonateEquilibrium",
    "DirichletBoundary",
    "FiniteVolumeGrid1D",
    "FiniteVolumeTransport1D",
    "FirstOrderSurfaceReaction",
    "FlowBulkBoundary",
    "GasDiffusionLayer",
    "MassDiagnostics",
    "RobinBoundary",
    "SurfaceReactionFlux",
    "TransportRegion",
    "balance_counterion",
    "charge_concentration",
    "electroneutral_potential_gradient",
    "nernst_planck_face_flux",
]
