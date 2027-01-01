#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Temperature-dependent thermodynamic models for HetKin species.
"""

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .access import CompiledThermoBundle, build_runtime_thermo_model, compile_thermo_bundle
from .datasets import (
    ThermoAuditIssue,
    ThermoDataset,
    ThermoDatasetAudit,
    audit_thermo_dataset,
    load_thermo_dataset,
    normalize_thermo_dataset,
    normalize_thermo_dataset_payload,
    normalize_thermo_record,
    write_thermo_audit_json,
    write_thermo_dataset_json,
    write_thermo_dataset_sqlite,
)
from .fit_export import (
    ShomateFitMetrics,
    ShomateFitSegmentReport,
    ShomateFitThresholds,
    ThermoOverrideFitReport,
    build_thermo_override_payload,
    fit_thermo_record_to_shomate_override,
    write_thermo_override_json,
)
from .kinetics import desorption_prefactor, sticking_prefactor, tst_prefactor
from .models import (
    FixedEntropyAdsorbateThermo,
    FixedEntropyGasThermo,
    FrozenThermo,
    HarmonicAdsorbateThermo,
    HinderedAdsorbateThermo,
    IdealGasThermo,
    JanafGasThermo,
    Nasa9GasThermo,
    NasaGasThermo,
    ShomateGasThermo,
    ThermoModel,
    ZeroPointThermo,
)
from .nasa_parser import (
    NasaPolynomialRecord,
    nasa_record_to_thermo_model,
    parse_nasa7_fixed_format,
    parse_nasa_yaml_species,
)
from .registry import (
    ThermoRecord,
    ThermoRecordResolution,
    get_janaf_record,
    get_janaf_thermo,
    get_shomate_record,
    get_shomate_thermo,
    get_thermo_record,
    list_thermo_species,
    load_nasa7_records_from_file,
    resolve_thermo_record,
)

__all__ = [
    "FixedEntropyAdsorbateThermo",
    "FixedEntropyGasThermo",
    "FrozenThermo",
    "HarmonicAdsorbateThermo",
    "HinderedAdsorbateThermo",
    "IdealGasThermo",
    "Nasa9GasThermo",
    "NasaGasThermo",
    "NasaPolynomialRecord",
    "JanafGasThermo",
    "ShomateGasThermo",
    "ShomateFitMetrics",
    "ShomateFitSegmentReport",
    "ShomateFitThresholds",
    "CompiledThermoBundle",
    "ThermoAuditIssue",
    "ThermoDataset",
    "ThermoDatasetAudit",
    "ThermoRecord",
    "ThermoRecordResolution",
    "ThermoModel",
    "ThermoOverrideFitReport",
    "ZeroPointThermo",
    "audit_thermo_dataset",
    "build_runtime_thermo_model",
    "build_thermo_override_payload",
    "compile_thermo_bundle",
    "desorption_prefactor",
    "fit_thermo_record_to_shomate_override",
    "get_janaf_record",
    "get_janaf_thermo",
    "get_shomate_record",
    "get_shomate_thermo",
    "get_thermo_record",
    "load_nasa7_records_from_file",
    "load_thermo_dataset",
    "list_thermo_species",
    "nasa_record_to_thermo_model",
    "normalize_thermo_dataset",
    "normalize_thermo_dataset_payload",
    "normalize_thermo_record",
    "parse_nasa7_fixed_format",
    "parse_nasa_yaml_species",
    "resolve_thermo_record",
    "sticking_prefactor",
    "tst_prefactor",
    "write_thermo_audit_json",
    "write_thermo_dataset_json",
    "write_thermo_dataset_sqlite",
    "write_thermo_override_json",
]
