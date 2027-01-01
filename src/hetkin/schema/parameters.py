"""Typed parameter values and scientific provenance for study schemas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_finite,
    ensure_non_empty_name,
    ensure_non_negative,
)


class ParameterSourceKind(str, Enum):
    """Origin category for a parameter value."""

    LITERATURE = "literature"
    DFT = "dft"
    ML = "ml"
    EXPERIMENT = "experiment"
    FITTED = "fitted"
    ASSUMED = "assumed"


class DistributionKind(str, Enum):
    """Supported prior or uncertainty distribution families."""

    NORMAL = "normal"
    LOGNORMAL = "lognormal"
    UNIFORM = "uniform"
    LOGUNIFORM = "loguniform"
    TRUNCATED_NORMAL = "truncated_normal"
    FIXED = "fixed"


@dataclass(frozen=True, slots=True)
class DistributionSpec:
    """Distribution family plus named numeric parameters."""

    kind: DistributionKind
    parameters: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DistributionKind):
            try:
                object.__setattr__(self, "kind", DistributionKind(str(self.kind)))
            except ValueError as exc:
                raise SchemaValidationError(f"unsupported distribution kind {self.kind!r}") from exc
        normalized = {
            ensure_non_empty_name("distribution parameter", str(name)): ensure_finite(
                value, field_name=f"distribution parameters[{name}]"
            )
            for name, value in self.parameters.items()
        }
        object.__setattr__(self, "parameters", normalized)


@dataclass(frozen=True, slots=True)
class ParameterValue:
    """A unit-bearing value with uncertainty, bounds, source, and provenance."""

    value: float
    unit: str
    uncertainty: float | None = None
    distribution: DistributionSpec | None = None
    bounds: tuple[float | None, float | None] | None = None
    source_kind: ParameterSourceKind = ParameterSourceKind.ASSUMED
    source_id: str | None = None
    provenance: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        value = ensure_finite(self.value, field_name="parameter value")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "unit", ensure_non_empty_name("parameter unit", self.unit))
        if self.uncertainty is not None:
            object.__setattr__(
                self,
                "uncertainty",
                ensure_non_negative(self.uncertainty, field_name="parameter uncertainty"),
            )
        if self.distribution is not None:
            distribution = self.distribution
            if isinstance(distribution, Mapping):
                raw_parameters = distribution.get("parameters", {})
                if not isinstance(raw_parameters, Mapping):
                    raise SchemaValidationError(
                        "parameter distribution.parameters must be a mapping"
                    )
                distribution = DistributionSpec(
                    kind=cast(DistributionKind, str(distribution.get("kind", "fixed"))),
                    parameters={str(key): value for key, value in raw_parameters.items()},
                )
            if not isinstance(distribution, DistributionSpec):
                raise SchemaValidationError(
                    "parameter distribution must be a DistributionSpec or mapping"
                )
            object.__setattr__(self, "distribution", distribution)
        if self.bounds is not None:
            if len(self.bounds) != 2:
                raise SchemaValidationError("parameter bounds must contain lower and upper values")
            raw_lower, raw_upper = self.bounds
            lower = (
                None
                if raw_lower is None
                else ensure_finite(raw_lower, field_name="parameter lower bound")
            )
            upper = (
                None
                if raw_upper is None
                else ensure_finite(raw_upper, field_name="parameter upper bound")
            )
            if lower is not None and upper is not None and lower > upper:
                raise SchemaValidationError("parameter lower bound must not exceed upper bound")
            if lower is not None and value < lower:
                raise SchemaValidationError("parameter value is below its lower bound")
            if upper is not None and value > upper:
                raise SchemaValidationError("parameter value is above its upper bound")
            object.__setattr__(self, "bounds", (lower, upper))
        if not isinstance(self.source_kind, ParameterSourceKind):
            try:
                object.__setattr__(
                    self, "source_kind", ParameterSourceKind(str(self.source_kind).strip().lower())
                )
            except ValueError as exc:
                choices = ", ".join(item.value for item in ParameterSourceKind)
                raise SchemaValidationError(
                    f"parameter source_kind must be one of {choices}"
                ) from exc
        if self.source_id is not None:
            object.__setattr__(
                self, "source_id", ensure_non_empty_name("parameter source_id", self.source_id)
            )
        object.__setattr__(
            self,
            "provenance",
            copy_metadata(self.provenance, field_name="parameter provenance"),
        )


def parameter_value_from_mapping(payload: Mapping[str, object]) -> ParameterValue:
    """Load a :class:`ParameterValue` from a JSON/YAML mapping."""

    raw_distribution = payload.get("distribution")
    distribution: DistributionSpec | None
    if raw_distribution is None:
        distribution = None
    elif isinstance(raw_distribution, str):
        distribution = DistributionSpec(kind=cast(DistributionKind, raw_distribution))
    elif isinstance(raw_distribution, Mapping):
        raw_parameters = raw_distribution.get("parameters", {})
        if not isinstance(raw_parameters, Mapping):
            raise TypeError("parameter distribution.parameters must be a mapping")
        distribution = DistributionSpec(
            kind=cast(DistributionKind, str(raw_distribution.get("kind", "fixed"))),
            parameters={str(key): value for key, value in raw_parameters.items()},
        )
    else:
        raise TypeError("parameter distribution must be a string or mapping")

    raw_bounds = payload.get("bounds")
    bounds: tuple[float | None, float | None] | None = None
    if raw_bounds is not None:
        if not isinstance(raw_bounds, (list, tuple)) or len(raw_bounds) != 2:
            raise TypeError("parameter bounds must be a two-item sequence")
        bounds = (raw_bounds[0], raw_bounds[1])
    raw_provenance = payload.get("provenance", {})
    if not isinstance(raw_provenance, Mapping):
        raise TypeError("parameter provenance must be a mapping")
    raw_source = payload.get("source")
    source_kind = payload.get("source_kind", "assumed")
    source_id = payload.get("source_id")
    if raw_source is not None:
        if not isinstance(raw_source, Mapping):
            raise TypeError("parameter source must be a mapping")
        source_kind = raw_source.get("kind", source_kind)
        source_id = raw_source.get("id", source_id)
        source_metadata = raw_source.get("metadata", {})
        if not isinstance(source_metadata, Mapping):
            raise TypeError("parameter source.metadata must be a mapping")
        raw_provenance = {**dict(source_metadata), **dict(raw_provenance)}
    return ParameterValue(
        value=cast(float, payload.get("value")),
        unit=str(payload.get("unit", "")),
        uncertainty=cast(float | None, payload.get("uncertainty")),
        distribution=distribution,
        bounds=bounds,
        source_kind=cast(ParameterSourceKind, str(source_kind).strip().lower()),
        source_id=None if source_id is None else str(source_id),
        provenance=dict(raw_provenance),
    )


__all__ = [
    "DistributionKind",
    "DistributionSpec",
    "ParameterSourceKind",
    "ParameterValue",
    "parameter_value_from_mapping",
]
