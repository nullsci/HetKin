"""Parameter-inference request schema for StudyDefinition."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

from .parameters import ParameterValue, parameter_value_from_mapping
from .validation import SchemaValidationError, copy_metadata, ensure_non_empty_name


class InferenceMethod(str, Enum):
    MAP = "map"
    LAPLACE = "laplace"
    VI = "vi"
    HMC = "hmc"
    NUTS = "nuts"


@dataclass(frozen=True, slots=True)
class InferenceParameterSpec:
    """Inference-local annotations for an existing schema ``ParameterValue``."""

    category: str = "kinetic"
    transform: str | dict[str, object] = "identity"
    prior: object | None = None
    options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "category",
            ensure_non_empty_name("inference parameter category", self.category).lower(),
        )
        if isinstance(self.transform, Mapping):
            object.__setattr__(
                self, "transform", {str(key): value for key, value in self.transform.items()}
            )
        else:
            object.__setattr__(
                self,
                "transform",
                ensure_non_empty_name("inference parameter transform", str(self.transform)).lower(),
            )
        object.__setattr__(
            self, "options", copy_metadata(self.options, field_name="parameter options")
        )


@dataclass(frozen=True, slots=True)
class InferenceDefinition:
    """Parameters, observations, and algorithm requested for one fit."""

    method: InferenceMethod = InferenceMethod.MAP
    parameters: dict[str, ParameterValue] = field(default_factory=dict)
    parameter_specs: dict[str, InferenceParameterSpec] = field(default_factory=dict)
    observation_channels: tuple[str, ...] = ()
    seed: int | None = None
    options: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    experimental: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.method, InferenceMethod):
            try:
                object.__setattr__(
                    self, "method", InferenceMethod(str(self.method).strip().lower())
                )
            except ValueError as exc:
                raise SchemaValidationError(
                    f"unsupported inference method {self.method!r}"
                ) from exc
        parameters = {
            ensure_non_empty_name("inference parameter", str(name)): value
            for name, value in self.parameters.items()
        }
        object.__setattr__(self, "parameters", parameters)
        parameter_specs = {
            ensure_non_empty_name("inference parameter", str(name)): (
                InferenceParameterSpec(**value) if isinstance(value, Mapping) else value
            )
            for name, value in self.parameter_specs.items()
        }
        if any(not isinstance(value, InferenceParameterSpec) for value in parameter_specs.values()):
            raise SchemaValidationError(
                "inference parameter_specs must contain InferenceParameterSpec values"
            )
        unknown_specs = set(parameter_specs) - set(parameters)
        if unknown_specs:
            raise SchemaValidationError(
                "inference parameter_specs contain unknown parameter(s): "
                + ", ".join(sorted(unknown_specs))
            )
        object.__setattr__(self, "parameter_specs", parameter_specs)
        channels = tuple(
            ensure_non_empty_name("inference observation channel", value)
            for value in self.observation_channels
        )
        if len(set(channels)) != len(channels):
            raise SchemaValidationError("inference observation_channels must be unique")
        object.__setattr__(self, "observation_channels", channels)
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise SchemaValidationError("inference seed must be an integer")
        object.__setattr__(
            self, "options", copy_metadata(self.options, field_name="inference options")
        )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="inference metadata")
        )


def inference_from_mapping(payload: Mapping[str, object]) -> InferenceDefinition:
    raw_parameters = payload.get("parameters", {})
    if not isinstance(raw_parameters, Mapping):
        raise TypeError("inference parameters must be a mapping")
    parameters: dict[str, ParameterValue] = {}
    parameter_specs: dict[str, InferenceParameterSpec] = {}
    for name, raw_value in raw_parameters.items():
        if not isinstance(raw_value, Mapping):
            raise TypeError(f"inference.parameters[{name}] must be a mapping")
        parameter_name = str(name)
        parameters[parameter_name] = parameter_value_from_mapping(raw_value)
        raw_parameter_options = raw_value.get("options", {})
        if not isinstance(raw_parameter_options, Mapping):
            raise TypeError(f"inference.parameters[{name}].options must be a mapping")
        parameter_specs[parameter_name] = InferenceParameterSpec(
            category=str(raw_value.get("category", "kinetic")),
            transform=cast(str | dict[str, object], raw_value.get("transform", "identity")),
            prior=raw_value.get("prior", raw_value.get("distribution")),
            options=dict(raw_parameter_options),
        )
    raw_parameter_specs = payload.get("parameter_specs", {})
    if not isinstance(raw_parameter_specs, Mapping):
        raise TypeError("inference parameter_specs must be a mapping")
    for name, raw_spec in raw_parameter_specs.items():
        if not isinstance(raw_spec, Mapping):
            raise TypeError(f"inference.parameter_specs[{name}] must be a mapping")
        raw_spec_options = raw_spec.get("options", {})
        if not isinstance(raw_spec_options, Mapping):
            raise TypeError(f"inference.parameter_specs[{name}].options must be a mapping")
        parameter_specs[str(name)] = InferenceParameterSpec(
            category=str(raw_spec.get("category", "kinetic")),
            transform=cast(str | dict[str, object], raw_spec.get("transform", "identity")),
            prior=raw_spec.get("prior"),
            options=dict(raw_spec_options),
        )
    raw_channels = payload.get("observation_channels", ())
    if not isinstance(raw_channels, (list, tuple)):
        raise TypeError("inference observation_channels must be a sequence")
    raw_options = payload.get("options", {})
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_options, Mapping) or not isinstance(raw_metadata, Mapping):
        raise TypeError("inference options and metadata must be mappings")
    raw_seed = payload.get("seed")
    return InferenceDefinition(
        method=cast(InferenceMethod, str(payload.get("method", "map"))),
        parameters=parameters,
        parameter_specs=parameter_specs,
        observation_channels=tuple(str(value) for value in raw_channels),
        seed=None if raw_seed is None else cast(int, raw_seed),
        options=dict(raw_options),
        metadata=dict(raw_metadata),
        experimental=bool(payload.get("experimental", False)),
    )


__all__ = [
    "InferenceDefinition",
    "InferenceMethod",
    "InferenceParameterSpec",
    "inference_from_mapping",
]
