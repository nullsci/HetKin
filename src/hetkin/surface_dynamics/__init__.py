"""Dynamic surface phase transitions and adsorbate bookkeeping."""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .adsorbate_transfer import AdsorbateTransferMode, AdsorbateTransferRule
from .coupled import CoupledDynamicModel, CoupledTransientSolution
from .phases import SurfacePhaseDef
from .reconstruction import (
    HysteresisDef,
    SurfaceDynamicsDiagnostics,
    SurfaceDynamicsModel,
    SurfaceDynamicsState,
    SurfaceTrajectory,
)
from .surface import DynamicSurfaceModel, DynamicSurfaceState, SurfacePhaseTransition
from .transitions import SurfaceTransitionDef

__all__ = [
    "AdsorbateTransferMode",
    "AdsorbateTransferRule",
    "CoupledDynamicModel",
    "CoupledTransientSolution",
    "DynamicSurfaceModel",
    "DynamicSurfaceState",
    "HysteresisDef",
    "SurfaceDynamicsDiagnostics",
    "SurfaceDynamicsModel",
    "SurfaceDynamicsState",
    "SurfacePhaseDef",
    "SurfacePhaseTransition",
    "SurfaceTrajectory",
    "SurfaceTransitionDef",
]
