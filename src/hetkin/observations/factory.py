"""Factory and JSON-compatible serialization for observation operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any, cast

import jax
import numpy as np

from .base import IdentityObservationModel, ObservationModel
from .chromatography import GCObservationModel, NMRObservationModel
from .current import CurrentObservationModel, EISObservationModel
from .dems import DEMSObservationModel
from .spectroscopy import IRObservationModel, RamanObservationModel
from .xas import XASObservationModel, XRDObservationModel

_OPERATOR_TYPES: dict[str, type[Any]] = {
    "identity": IdentityObservationModel,
    "raman": RamanObservationModel,
    "ir": IRObservationModel,
    "xas": XASObservationModel,
    "xrd": XRDObservationModel,
    "dems": DEMSObservationModel,
    "gc": GCObservationModel,
    "nmr": NMRObservationModel,
    "current": CurrentObservationModel,
    "eis": EISObservationModel,
}
_OPERATOR_ALIASES = {
    "raman_linear_mixture": "raman",
    "ir_linear_mixture": "ir",
    "xas_phase_mixture": "xas",
    "xrd_peak_areas": "xrd",
    "dems_convolution": "dems",
    "gc_window": "gc",
    "nmr_window": "nmr",
    "current_channel": "current",
    "impedance": "eis",
}


def available_observation_operators() -> tuple[str, ...]:
    return tuple(_OPERATOR_TYPES)


def create_observation_model(operator: str, **config: Any) -> ObservationModel:
    """Create an observation model by its stable operator name."""
    normalized = operator.strip().lower().replace("-", "_")
    normalized = _OPERATOR_ALIASES.get(normalized, normalized)
    if normalized not in _OPERATOR_TYPES:
        raise ValueError(
            f"unsupported observation operator {operator!r}; "
            f"available operators are {available_observation_operators()}"
        )
    model = _OPERATOR_TYPES[normalized](**config)
    return cast(ObservationModel, model)


def observation_model_from_dict(payload: Mapping[str, Any]) -> ObservationModel:
    """Deserialize ``{'operator': name, 'config': {...}}`` or a flat mapping."""
    if "operator" not in payload:
        raise KeyError("serialized observation model requires an operator name")
    operator = str(payload["operator"])
    raw_config = payload.get("config")
    if raw_config is None:
        config = {key: value for key, value in payload.items() if key != "operator"}
    elif isinstance(raw_config, Mapping):
        config = dict(raw_config)
    else:
        raise TypeError("serialized observation model config must be a mapping")
    return create_observation_model(operator, **config)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, (jax.Array, np.ndarray)):
        return np.asarray(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def serialize_observation_model(model: ObservationModel) -> dict[str, Any]:
    """Return a JSON-compatible operator/config mapping."""
    operator = next(
        (name for name, model_type in _OPERATOR_TYPES.items() if type(model) is model_type), None
    )
    if operator is None or not is_dataclass(model):
        raise TypeError(f"cannot serialize observation model type {type(model).__name__}")
    config = {field.name: _json_value(getattr(model, field.name)) for field in fields(model)}
    return {"operator": operator, "config": config}


observation_model_to_dict = serialize_observation_model

__all__ = [
    "available_observation_operators",
    "create_observation_model",
    "observation_model_from_dict",
    "observation_model_to_dict",
    "serialize_observation_model",
]
