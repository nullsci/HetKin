#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Structured thermo access and runtime evaluator construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import warnings

from hetkin.schema.thermo import ParameterSet, ThermoEvaluator, ThermoSource
from hetkin.schema.validation import SchemaValidationError

from .models import (
    FixedEntropyAdsorbateThermo,
    FixedEntropyGasThermo,
    FrozenThermo,
    HarmonicAdsorbateThermo,
    HinderedAdsorbateThermo,
    IdealGasThermo,
    NasaGasThermo,
    ShomateGasThermo,
    ThermoModel,
    ZeroPointThermo,
)
from .registry import resolve_thermo_record


@dataclass(frozen=True, slots=True)
class CompiledThermoBundle:
    """Compiled thermo payload shared by the schema-to-runtime compiler.

    ``missing_species`` lists species whose ``formation_energy_ev`` was absent
    (``None``) and therefore compiled to the 0.0 eV baseline. Callers that need
    strict thermo can reject on this instead of silently inheriting 0 eV.
    """

    species_energy_map: dict[str, float]
    runtime_models: dict[str, ThermoModel]
    missing_species: tuple[str, ...] = ()


def compile_thermo_bundle(
    parameter_set: ParameterSet,
    *,
    potential_v: float = 0.0,
    include_double_layer_in_static_map: bool = True,
) -> CompiledThermoBundle:
    """Compile baseline species energies and runtime thermo evaluators once."""

    missing_formation: list[str] = []
    species_energy_map: dict[str, float] = {}
    for item in parameter_set.species_thermo:
        if item.formation_energy_ev is None:
            missing_formation.append(item.species)
            species_energy_map[item.species] = 0.0
        else:
            species_energy_map[item.species] = float(item.formation_energy_ev)
    if missing_formation:
        warnings.warn(
            "formation energy missing for species "
            f"{', '.join(sorted(missing_formation))}; using 0.0 eV",
            stacklevel=2,
        )
    for hbond in parameter_set.hbond_corrections:
        if hbond.species in species_energy_map:
            species_energy_map[hbond.species] += float(hbond.correction_ev)
    if include_double_layer_in_static_map:
        for double_layer in parameter_set.double_layer:
            if double_layer.species in species_energy_map:
                species_energy_map[double_layer.species] += double_layer.correction_ev(potential_v)

    runtime_models: dict[str, ThermoModel] = {}
    for item in parameter_set.species_thermo:
        if item.thermo is None:
            continue
        try:
            runtime_models[item.species] = build_runtime_thermo_model(item.thermo)
        except (KeyError, TypeError, ValueError) as exc:
            raise SchemaValidationError(
                f"invalid thermo evaluator for species {item.species!r}: {exc}"
            ) from exc
    _warn_on_mixed_enthalpy_datums(runtime_models)
    return CompiledThermoBundle(
        species_energy_map=species_energy_map,
        runtime_models=runtime_models,
        missing_species=tuple(sorted(missing_formation)),
    )


def _warn_on_mixed_enthalpy_datums(runtime_models: dict[str, ThermoModel]) -> None:
    """Warn when one bundle mixes thermo models with different enthalpy datums.

    Every built-in model declares ``enthalpy_reference_k``: the temperature at
    which its enthalpy term vanishes (``0.0`` for the 0 K reference shared by
    JANAF and the partition-function models, ``298.15`` for NIST Shomate) or
    ``None`` for the formation-enthalpy datum carried by the NASA polynomial
    ``a6/T`` / ``a8/T`` offsets.  Corrections from different datums differ by
    constant per-species offsets (e.g. ``H(298.15 K) - H(0 K) ~ 0.1 eV`` per
    gas molecule between Shomate and JANAF), so a bundle mixing them must
    compensate through ``formation_energy_ev``; the warning makes that
    requirement explicit instead of shifting reaction free energies silently.
    """
    datum_species: dict[float | None, list[str]] = {}
    for species in sorted(runtime_models):
        model = runtime_models[species]
        if not hasattr(model, "enthalpy_reference_k"):
            continue  # custom model without a declared datum: cannot judge
        datum_species.setdefault(model.enthalpy_reference_k, []).append(species)
    if len(datum_species) <= 1:
        return
    parts = []
    for datum in sorted(datum_species, key=lambda value: (value is None, value or 0.0)):
        label = "formation-enthalpy datum" if datum is None else f"H({datum:g} K) reference"
        parts.append(f"{label}: {', '.join(datum_species[datum])}")
    warnings.warn(
        "thermo bundle mixes models with different enthalpy reference datums; "
        "reaction free energies across datums carry constant per-species "
        "offsets (e.g. [H(298.15 K) - H(0 K)] ~ 0.1 eV per gas molecule "
        "between Shomate and JANAF). Set formation_energy_ev consistently for "
        "one datum or select a single source kind. Datums -- " + "; ".join(parts),
        stacklevel=2,
    )


def build_runtime_thermo_model(config: ThermoEvaluator | Mapping[str, object]) -> ThermoModel:
    """Construct one runtime thermo model from the structured thermo contract."""

    evaluator = _coerce_evaluator(config)
    if evaluator.source is not None:
        return _build_source_backed_model(evaluator)
    return _build_inline_model(evaluator)


def _coerce_evaluator(config: ThermoEvaluator | Mapping[str, object]) -> ThermoEvaluator:
    if isinstance(config, ThermoEvaluator):
        return config
    if not isinstance(config, Mapping):
        raise SchemaValidationError("thermo evaluator config must be a ThermoEvaluator or mapping")

    allowed_keys = {"model", "parameters", "source", "temperature_k", "metadata"}
    unknown_keys = sorted(str(key) for key in config if str(key) not in allowed_keys)
    if unknown_keys:
        raise SchemaValidationError(
            "thermo evaluator mapping contains unknown keys: " + ", ".join(unknown_keys)
        )

    model_raw = config.get("model", "frozen")
    if not isinstance(model_raw, str):
        raise SchemaValidationError("thermo evaluator model must be a string")
    parameters = _mapping_copy(config.get("parameters"), field_name="thermo evaluator parameters")
    metadata = _mapping_copy(config.get("metadata"), field_name="thermo evaluator metadata")

    source_raw = config.get("source")
    source: ThermoSource | None
    if source_raw is None or isinstance(source_raw, ThermoSource):
        source = source_raw
    elif isinstance(source_raw, Mapping):
        source_metadata = _mapping_copy(
            source_raw.get("metadata"), field_name="thermo source metadata"
        )
        source = ThermoSource(
            kind=_mapping_string(source_raw, "kind", default="registry"),
            species=_mapping_optional_string(source_raw, "species"),
            source_kind=_mapping_string(source_raw, "source_kind", default="auto"),
            allow_fallback=_mapping_bool(source_raw, "allow_fallback", default=True),
            override_file=_mapping_optional_string(source_raw, "override_file"),
            metadata=source_metadata,
        )
    else:
        raise SchemaValidationError("thermo evaluator source must be a mapping or ThermoSource")

    temperature_raw = config.get("temperature_k")
    temperature_k = (
        None
        if temperature_raw is None
        else _coerce_float(temperature_raw, field_name="thermo evaluator temperature_k")
    )
    return ThermoEvaluator(
        model=model_raw,
        parameters=parameters,
        source=source,
        temperature_k=temperature_k,
        metadata=metadata,
    )


def _mapping_copy(value: object, *, field_name: str) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{field_name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _mapping_string(value: Mapping[str, object], key: str, *, default: str) -> str:
    raw = value.get(key, default)
    if not isinstance(raw, str):
        raise SchemaValidationError(f"thermo source {key!r} must be a string")
    return raw


def _mapping_optional_string(value: Mapping[str, object], key: str) -> str | None:
    raw = value.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise SchemaValidationError(f"thermo source {key!r} must be a string")
    return raw


def _mapping_bool(value: Mapping[str, object], key: str, *, default: bool) -> bool:
    raw = value.get(key, default)
    if not isinstance(raw, bool):
        raise SchemaValidationError(f"thermo source {key!r} must be a boolean")
    return raw


def _build_source_backed_model(evaluator: ThermoEvaluator) -> ThermoModel:
    assert evaluator.source is not None
    if evaluator.model != "thermo_db":
        raise SchemaValidationError(
            "source-backed runtime thermo model construction requires model='thermo_db'"
        )
    try:
        anchor_temperature = float(evaluator.temperature_k or 500.0)
        resolution = resolve_thermo_record(
            evaluator.source.species or "",
            source_kind=evaluator.source.source_kind,
            allow_fallback=evaluator.source.allow_fallback,
            override_file=evaluator.source.override_file,
        )
        if resolution.source_kind == "shomate":
            return resolution.record.to_shomate_gas_thermo(temperature=anchor_temperature)
        if resolution.source_kind == "nasa7":
            return resolution.record.to_nasa_gas_thermo()
        return resolution.record.to_janaf_gas_thermo(temperature=anchor_temperature)
    except (KeyError, ValueError) as exc:
        raise SchemaValidationError(
            f"thermo source species {evaluator.source.species!r} {exc}"
        ) from exc


def _build_inline_model(evaluator: ThermoEvaluator) -> ThermoModel:
    config = evaluator.parameters
    model_key = evaluator.model

    if model_key == "frozen":
        return FrozenThermo()

    if model_key == "zero_point":
        return ZeroPointThermo(
            frequencies_cm1=tuple(
                _coerce_float(f, field_name="thermo evaluator frequencies_cm1")
                for f in _config_sequence(config, "frequencies_cm1")
            )
        )

    if model_key == "harmonic_adsorbate":
        return HarmonicAdsorbateThermo(
            frequencies_cm1=tuple(
                _coerce_float(f, field_name="thermo evaluator frequencies_cm1")
                for f in _config_sequence(config, "frequencies_cm1")
            )
        )

    if model_key == "ideal_gas":
        inertia_raw = config.get("inertia_amu_ang2")
        if isinstance(inertia_raw, (list, tuple)):
            inertia = tuple(
                _coerce_float(v, field_name="thermo evaluator inertia_amu_ang2")
                for v in inertia_raw
            )
            inertia_amu_ang2: float | tuple[float, float, float] | None = (
                (inertia[0], inertia[1], inertia[2]) if len(inertia) == 3 else float(inertia[0])
            )
        elif inertia_raw is not None:
            inertia_amu_ang2 = _coerce_float(
                inertia_raw, field_name="thermo evaluator inertia_amu_ang2"
            )
        else:
            inertia_amu_ang2 = None
        return IdealGasThermo(
            frequencies_cm1=tuple(
                _coerce_float(f, field_name="thermo evaluator frequencies_cm1")
                for f in _config_sequence(config, "frequencies_cm1")
            ),
            mass_amu=_config_float(config, "mass_amu"),
            geometry=str(config.get("geometry", "nonlinear")),
            symmetry_number=_config_int(config, "symmetry_number", 1),
            spin=_config_float(config, "spin", 0.0),
            inertia_amu_ang2=inertia_amu_ang2,
        )

    if model_key == "fixed_entropy_gas":
        return FixedEntropyGasThermo(
            entropy_ev_per_k=_config_float(config, "entropy_ev_per_k", 0.002),
            zero_point_energy_ev=_config_float_or_none(config, "zero_point_energy_ev"),
            frequencies_cm1=_config_frequency_tuple(config),
        )

    if model_key == "fixed_entropy_adsorbate":
        return FixedEntropyAdsorbateThermo(
            entropy_ev_per_k=_config_float(config, "entropy_ev_per_k", 0.002),
            zero_point_energy_ev=_config_float_or_none(config, "zero_point_energy_ev"),
            frequencies_cm1=_config_frequency_tuple(config),
        )

    if model_key == "shomate_gas":
        return ShomateGasThermo(
            A=_config_float(config, "A"),
            B=_config_float(config, "B"),
            C=_config_float(config, "C"),
            D=_config_float(config, "D"),
            E=_config_float(config, "E"),
            F=_config_float(config, "F"),
            G=_config_float(config, "G"),
            H=_config_float(config, "H"),
            T_min=_config_float(config, "T_min", 298.0),
            T_max=_config_float(config, "T_max", 6000.0),
        )

    if model_key == "nasa_gas":
        raw_segments = _config_sequence(config, "segments")
        segments: list[tuple[float, float, tuple[float, ...]]] = []
        for item in raw_segments:
            if not isinstance(item, Mapping):
                raise SchemaValidationError("thermo evaluator nasa_gas segments must be mappings")
            coeffs_raw = _config_sequence(item, "coeffs")
            coeffs = tuple(
                _coerce_float(value, field_name="thermo evaluator nasa_gas coeffs")
                for value in coeffs_raw
            )
            if len(coeffs) != 7:
                raise SchemaValidationError(
                    "thermo evaluator nasa_gas coeffs must contain 7 values"
                )
            segments.append(
                (
                    _config_float(item, "T_min"),
                    _config_float(item, "T_max"),
                    coeffs,
                )
            )
        return NasaGasThermo(segments=tuple(segments))

    if model_key == "janaf_gas":
        raise SchemaValidationError(
            "inline runtime thermo model construction does not support janaf_gas. "
            "Use ThermoSource(kind='registry') with JANAF-backed records."
        )

    if model_key == "hindered_adsorbate":
        return HinderedAdsorbateThermo(
            vib_frequencies_cm1=tuple(
                _coerce_float(f, field_name="thermo evaluator vib_frequencies_cm1")
                for f in _config_sequence(config, "vib_frequencies_cm1")
            ),
            trans_barrier_ev=_config_float(config, "trans_barrier_ev"),
            rot_barrier_ev=_config_float(config, "rot_barrier_ev"),
            mass_amu=_config_float(config, "mass_amu"),
            site_area_ang2=_config_float(config, "site_area_ang2"),
        )

    raise SchemaValidationError(
        f"unknown thermo model {model_key!r}. "
        "Valid models: frozen, zero_point, harmonic_adsorbate, ideal_gas, "
        "shomate_gas, nasa_gas, janaf_gas, hindered_adsorbate, "
        "fixed_entropy_gas, fixed_entropy_adsorbate"
    )


def _config_sequence(config: Mapping[str, object], key: str) -> Sequence[object]:
    value = config[key]
    if not isinstance(value, (list, tuple)):
        raise SchemaValidationError(f"thermo evaluator {key!r} must be a list or tuple")
    return value


def _config_float_or_none(config: Mapping[str, object], key: str) -> float | None:
    value = config.get(key)
    if value is None:
        return None
    return _coerce_float(value, field_name=f"thermo evaluator {key!r}")


def _config_frequency_tuple(config: Mapping[str, object]) -> tuple[float, ...]:
    raw = config.get("frequencies_cm1", ())
    if not isinstance(raw, (list, tuple)):
        raise SchemaValidationError("thermo evaluator frequencies_cm1 must be a list or tuple")
    return tuple(
        _coerce_float(value, field_name="thermo evaluator frequencies_cm1") for value in raw
    )


def _coerce_float(value: object, *, field_name: str) -> float:
    if not isinstance(value, (int, float, str)):
        raise SchemaValidationError(f"{field_name} must be a scalar numeric value")
    return float(value)


def _coerce_int(value: object, *, field_name: str) -> int:
    if not isinstance(value, (int, float, str)):
        raise SchemaValidationError(f"{field_name} must be an integer-like scalar value")
    return int(value)


def _config_float(
    config: Mapping[str, object],
    key: str,
    default: float | None = None,
) -> float:
    value = config.get(key, default)
    if value is None:
        raise SchemaValidationError(f"thermo evaluator {key!r} is required")
    return _coerce_float(value, field_name=f"thermo evaluator {key!r}")


def _config_int(
    config: Mapping[str, object],
    key: str,
    default: int | None = None,
) -> int:
    value = config.get(key, default)
    if value is None:
        raise SchemaValidationError(f"thermo evaluator {key!r} is required")
    return _coerce_int(value, field_name=f"thermo evaluator {key!r}")


__all__ = [
    "CompiledThermoBundle",
    "build_runtime_thermo_model",
    "compile_thermo_bundle",
]
