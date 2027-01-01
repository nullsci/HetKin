#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Feature extraction helpers for optional HetKin ML workflows.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import TypeGuard, cast

from hetkin.schema import ConditionSet, ProblemDefinition

DATASET_ROW_CONTRACTS = ("steady-state", "trajectory", "reaction-parameter")

STEADY_STATE_TARGET_PREFIXES = (
    "surface_coverages.",
    "net_rates.",
    "turnover_frequencies.",
    "product_selectivity.",
    "selectivity.",
    "current_density_final_A_per_cm2",
    "potential_final_V",
    "tafel_fit.",
)
TRAJECTORY_TARGET_PREFIXES = (
    "trajectory.",
    "trajectory_targets.",
    "coverage_trajectory.",
    "rate_trajectory.",
    "time_series.",
    "coverages.",
    "event_counts.",
)
REACTION_PARAMETER_TARGET_PREFIXES = (
    "reaction_parameters.",
    "kinetic_parameters.",
    "rate_constants.",
    "barrier.",
    "barriers.",
    "activation_energy.",
    "activation_energies.",
    "adsorption_energy.",
    "adsorption_energies.",
    "delta_ea.",
    "delta_g.",
    "thermo_delta.",
    "prefactor.",
    "prefactors.",
)
REACTION_PARAMETER_TARGET_NAMES = frozenset(
    {
        "activation_energy_eV",
        "adsorption_energy_eV",
        "barrier_eV",
        "barrier_ev",
        "delta_ea_eV",
        "delta_ea_ev",
        "delta_g_eV",
        "delta_g_ev",
        "delta_h_eV",
        "delta_h_ev",
        "delta_s_eV_per_K",
        "free_energy_eV",
        "ln_prefactor",
        "prefactor",
        "prefactor_s^-1",
        "rate_constant",
        "reverse_barrier_ev",
        "reverse_barrier_eV",
    }
)
DEFAULT_TARGET_PREFIXES = (
    *STEADY_STATE_TARGET_PREFIXES,
    *TRAJECTORY_TARGET_PREFIXES,
    *REACTION_PARAMETER_TARGET_PREFIXES,
)


def _finite_numeric_value(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    normalized = float(value)
    return normalized if math.isfinite(normalized) else None


def coerce_finite_float(value: object, *, default: float = 0.0) -> float:
    """Return a finite numeric payload value or a finite default."""

    normalized = _finite_numeric_value(value)
    if normalized is not None:
        return normalized
    fallback = float(default)
    if not math.isfinite(fallback):
        raise ValueError("numeric default must be finite")
    return fallback


def coerce_integer(value: object, *, default: int = 0) -> int:
    """Return an exact integer without fractional truncation."""

    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else default
    if isinstance(value, str):
        text = value.strip()
        if text and text.lstrip("+-").isdigit():
            return int(text)
    return default


def coerce_string_tuple(value: object) -> tuple[str, ...]:
    """Normalize a JSON array-like value into strings."""

    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value)


def is_numeric_scalar(value: object) -> TypeGuard[int | float]:
    """Return ``True`` for finite int/float values that can be used as ML scalars."""

    return _finite_numeric_value(value) is not None


def numeric_sequence_values(value: object) -> list[float] | None:
    """Return a finite numeric vector for sequence-like values, otherwise ``None``."""

    if isinstance(value, (str, bytes, Mapping)):
        return None
    if not isinstance(value, Iterable):
        return None
    values: list[float] = []
    for item in value:
        normalized = _finite_numeric_value(item)
        if normalized is None:
            return None
        values.append(normalized)
    return values if values else None


def is_numeric_sequence(value: object) -> bool:
    """Return ``True`` when ``value`` is a non-empty finite numeric sequence."""

    return numeric_sequence_values(value) is not None


def numeric_mapping_items(
    mapping: Mapping[str, object],
    *,
    prefixes: tuple[str, ...] = (),
) -> dict[str, float]:
    """Extract finite numeric fields, optionally restricted by stable prefixes."""

    extracted: dict[str, float] = {}
    for key, value in mapping.items():
        key_text = str(key)
        if prefixes and not key_text.startswith(prefixes):
            continue
        normalized = _finite_numeric_value(value)
        if normalized is not None:
            extracted[key_text] = normalized
    return extracted


def numeric_vector_mapping_items(
    mapping: Mapping[str, object],
    *,
    prefixes: tuple[str, ...] = (),
) -> dict[str, list[float]]:
    """Extract finite numeric vector fields, optionally restricted by stable prefixes."""

    extracted: dict[str, list[float]] = {}
    for key, value in mapping.items():
        key_text = str(key)
        if prefixes and not key_text.startswith(prefixes):
            continue
        values = numeric_sequence_values(value)
        if values is not None:
            extracted[key_text] = values
    return extracted


NON_FEATURE_RECORD_FIELDS = frozenset(
    {
        "batch_id",
        "case_id",
        "converged",
        "duration_s",
        "elapsed_s",
        "execution_status",
        "failure_payload_path",
        "failure_status_code",
        "iterations",
        "mass_balance_error",
        "n_iterations",
        "n_segments",
        "n_steps",
        "newton_residual",
        "residual",
        "residual_norm",
        "result_path",
        "retry_count",
        "runtime_s",
        "schema_version",
        "seed",
        "site_balance_error",
        "solve_iterations",
        "source_status",
        "status",
        "success",
        "summary_path",
        "wall_time_s",
        "worker_pid",
    }
)


def infer_feature_names(records: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Infer stable feature names from batch-result records."""

    names: set[str] = set()
    for record in records:
        for key, value in record.items():
            key_text = str(key)
            if key_text in NON_FEATURE_RECORD_FIELDS or is_target_name(key_text):
                continue
            if is_numeric_scalar(value):
                names.add(key_text)
    return tuple(sorted(names))


def infer_target_names(records: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Infer default supervised targets from canonical output scalar columns."""

    names: set[str] = set()
    for record in records:
        for key, value in record.items():
            key_text = str(key)
            if is_target_name(key_text) and is_numeric_scalar(value):
                names.add(key_text)
    return tuple(sorted(names))


def infer_dataset_contract(
    record: Mapping[str, object],
    *,
    target_names: Iterable[str] = (),
    vector_target_names: Iterable[str] = (),
) -> str:
    """Infer the bounded ML row contract for one row or source record."""

    explicit = _normalize_contract(record.get("contract", record.get("dataset_contract")))
    if explicit is not None:
        return explicit

    vector_targets = tuple(str(name) for name in vector_target_names)
    scalar_targets = tuple(str(name) for name in target_names)
    if vector_targets or any(
        name.startswith(TRAJECTORY_TARGET_PREFIXES) for name in scalar_targets
    ):
        return "trajectory"

    mode = str(record.get("mode", record.get("solver_mode", ""))).lower()
    output_type = str(record.get("canonical_output_type", "")).lower()
    if any(token in mode or token in output_type for token in ("trajectory", "transient", "kmc")):
        return "trajectory"

    if any(_is_reaction_parameter_target(name) for name in scalar_targets):
        return "reaction-parameter"
    task = str(record.get("task", record.get("ml_task", ""))).lower()
    if any(token in task for token in ("barrier", "parameter", "thermo", "prefactor")):
        return "reaction-parameter"
    if _has_reaction_parameter_fields(record):
        return "reaction-parameter"
    if _has_trajectory_fields(record):
        return "trajectory"

    return "steady-state"


def is_target_name(name: str) -> bool:
    """Return whether ``name`` belongs to a supported supervised-target family."""

    return _is_target_name(name)


def extract_problem_features(problem: ProblemDefinition) -> dict[str, float]:
    """Extract conservative scalar condition features from a canonical problem."""

    raw_conditions = problem.conditions
    if not isinstance(raw_conditions, ConditionSet):
        raise ValueError("ML scalar feature extraction requires a concrete ConditionSet")
    conditions = cast(ConditionSet, raw_conditions)
    features: dict[str, float] = {
        "temperature_k": float(conditions.temperature_k),
        "total_pressure_bar": float(conditions.total_pressure_bar),
    }
    if conditions.potential_v is not None:
        features["potential_v"] = float(conditions.potential_v)
    if conditions.ph is not None:
        features["ph"] = float(conditions.ph)
    for species_name, value in sorted(conditions.gas_mole_fractions.items()):
        features[f"gas_mole_fractions.{species_name}"] = float(value)
    if problem.initial_state is not None and problem.initial_state.meanfield is not None:
        for species_name, value in sorted(
            problem.initial_state.meanfield.surface_coverages.items()
        ):
            features[f"initial_coverages.{species_name}"] = float(value)
    return features


def _normalize_contract(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace("_", "-")
    aliases = {
        "steady": "steady-state",
        "steady-state-surrogate": "steady-state",
        "steady-state": "steady-state",
        "trajectory": "trajectory",
        "transient": "trajectory",
        "kmc-ensemble": "trajectory",
        "reaction-parameter": "reaction-parameter",
        "reaction-parameters": "reaction-parameter",
        "parameter": "reaction-parameter",
        "parameters": "reaction-parameter",
    }
    return aliases.get(normalized)


def _is_target_name(name: str) -> bool:
    return name.startswith(DEFAULT_TARGET_PREFIXES) or _is_reaction_parameter_target(name)


def _is_reaction_parameter_target(name: str) -> bool:
    return name in REACTION_PARAMETER_TARGET_NAMES or name.startswith(
        REACTION_PARAMETER_TARGET_PREFIXES
    )


def _has_reaction_parameter_fields(record: Mapping[str, object]) -> bool:
    identifiers = {"reaction_id", "reaction_smiles_or_stoich", "site_type"}
    targets = {
        "barrier_ev",
        "prefactor",
        "reverse_barrier_ev",
        "delta_g_ev",
        "surface_descriptor",
    }
    return bool(identifiers & record.keys()) and bool(targets & record.keys())


def _has_trajectory_fields(record: Mapping[str, object]) -> bool:
    trajectory_fields = {
        "trajectory_id",
        "step",
        "time_s",
        "coverages",
        "event",
        "event_counts",
        "random_seed",
        "lattice_shape",
        "sampling_interval",
    }
    return bool(trajectory_fields & record.keys())


__all__ = [
    "DATASET_ROW_CONTRACTS",
    "DEFAULT_TARGET_PREFIXES",
    "REACTION_PARAMETER_TARGET_NAMES",
    "REACTION_PARAMETER_TARGET_PREFIXES",
    "STEADY_STATE_TARGET_PREFIXES",
    "TRAJECTORY_TARGET_PREFIXES",
    "extract_problem_features",
    "infer_dataset_contract",
    "infer_feature_names",
    "infer_target_names",
    "is_numeric_scalar",
    "is_numeric_sequence",
    "is_target_name",
    "numeric_mapping_items",
    "numeric_sequence_values",
    "numeric_vector_mapping_items",
]
