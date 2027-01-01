#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Descriptor-space sweep, batch-map, and volcano plot helpers.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .descriptor import DescriptorGrid, DescriptorSweep, SweepResult
from .meanfield_descriptor import (
    MeanfieldDescriptorGrid,
    build_descriptor_batch_map,
    build_thermo_descriptor_batch_map,
    descriptor_points_from_metadata,
    extract_descriptor_grid,
    run_descriptor_sweep,
    run_thermo_descriptor_sweep,
)
from .orchestrator import SweepJob, SweepKind, materialize_batch_map

__all__ = [
    "DescriptorGrid",
    "DescriptorSweep",
    "MeanfieldDescriptorGrid",
    "SweepResult",
    "SweepJob",
    "SweepKind",
    "materialize_batch_map",
    "build_descriptor_batch_map",
    "build_thermo_descriptor_batch_map",
    "descriptor_points_from_metadata",
    "extract_descriptor_grid",
    "run_descriptor_sweep",
    "run_thermo_descriptor_sweep",
]
