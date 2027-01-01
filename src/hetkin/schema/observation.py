"""Observation-channel and measurement-noise schema definitions."""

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
    ensure_positive,
)


class NoiseKind(str, Enum):
    """Likelihood families supported by the study contract."""

    GAUSSIAN = "gaussian"
    LOGNORMAL = "lognormal"
    STUDENT_T = "student_t"
    POISSON = "poisson"
    CALIBRATED = "calibrated"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class NoiseSpec:
    """Noise model attached to one observation channel."""

    kind: NoiseKind = NoiseKind.GAUSSIAN
    standard_deviation: float | None = None
    relative_standard_deviation: float | None = None
    degrees_of_freedom: float | None = None
    covariance_path: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, NoiseKind):
            try:
                object.__setattr__(self, "kind", NoiseKind(str(self.kind).strip().lower()))
            except ValueError as exc:
                raise SchemaValidationError(f"unsupported noise kind {self.kind!r}") from exc
        if self.standard_deviation is not None:
            object.__setattr__(
                self,
                "standard_deviation",
                ensure_positive(self.standard_deviation, field_name="noise standard_deviation"),
            )
        if self.relative_standard_deviation is not None:
            object.__setattr__(
                self,
                "relative_standard_deviation",
                ensure_non_negative(
                    self.relative_standard_deviation,
                    field_name="noise relative_standard_deviation",
                ),
            )
        if self.degrees_of_freedom is not None:
            dof = ensure_positive(self.degrees_of_freedom, field_name="noise degrees_of_freedom")
            if dof <= 2.0:
                raise SchemaValidationError("Student-t noise degrees_of_freedom must be > 2")
            object.__setattr__(self, "degrees_of_freedom", dof)
        if self.kind is NoiseKind.STUDENT_T and self.degrees_of_freedom is None:
            raise SchemaValidationError("Student-t noise requires degrees_of_freedom")
        if self.covariance_path is not None:
            object.__setattr__(
                self,
                "covariance_path",
                ensure_non_empty_name("noise covariance_path", self.covariance_path),
            )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="noise metadata")
        )


@dataclass(frozen=True, slots=True)
class ObservationChannelSpec:
    """One measured signal and its link to a physical observable."""

    name: str
    observable: str
    unit: str
    times_s: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    data_path: str | None = None
    time_column: str | None = None
    value_column: str | None = None
    operator: str = "identity"
    operator_parameters: dict[str, object] = field(default_factory=dict)
    noise: NoiseSpec = field(default_factory=NoiseSpec)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("observation channel", self.name))
        object.__setattr__(
            self, "observable", ensure_non_empty_name("observation observable", self.observable)
        )
        object.__setattr__(self, "unit", ensure_non_empty_name("observation unit", self.unit))
        times = tuple(
            ensure_finite(value, field_name=f"observation {self.name} times_s[{index}]")
            for index, value in enumerate(self.times_s)
        )
        if any(right <= left for left, right in zip(times, times[1:], strict=False)):
            raise SchemaValidationError(
                f"observation channel {self.name!r} times_s must be strictly increasing"
            )
        values = tuple(
            ensure_finite(value, field_name=f"observation {self.name} values[{index}]")
            for index, value in enumerate(self.values)
        )
        if bool(times) != bool(values) or len(times) != len(values):
            raise SchemaValidationError(
                f"observation channel {self.name!r} times_s and values must have equal length"
            )
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "values", values)
        if self.data_path is not None:
            object.__setattr__(
                self, "data_path", ensure_non_empty_name("observation data_path", self.data_path)
            )
        for field_name in ("time_column", "value_column"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    ensure_non_empty_name(f"observation {field_name}", value),
                )
        if self.data_path is None and (
            self.time_column is not None or self.value_column is not None
        ):
            raise SchemaValidationError(
                f"observation channel {self.name!r} column names require data_path"
            )
        object.__setattr__(
            self, "operator", ensure_non_empty_name("observation operator", self.operator)
        )
        raw_operator_parameters = self.operator_parameters
        if not isinstance(raw_operator_parameters, Mapping):
            raise TypeError("observation operator_parameters must be a mapping")
        object.__setattr__(
            self,
            "operator_parameters",
            {str(key): value for key, value in raw_operator_parameters.items()},
        )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="observation metadata")
        )

    @property
    def operator_config(self) -> dict[str, object]:
        """Compatibility alias for the operator parameter mapping."""

        return dict(self.operator_parameters)


def noise_spec_from_mapping(payload: Mapping[str, object]) -> NoiseSpec:
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, Mapping):
        raise TypeError("noise metadata must be a mapping")
    return NoiseSpec(
        kind=cast(NoiseKind, str(payload.get("kind", "gaussian"))),
        standard_deviation=cast(float | None, payload.get("standard_deviation")),
        relative_standard_deviation=cast(float | None, payload.get("relative_standard_deviation")),
        degrees_of_freedom=cast(float | None, payload.get("degrees_of_freedom")),
        covariance_path=(
            None if payload.get("covariance_path") is None else str(payload["covariance_path"])
        ),
        metadata=dict(raw_metadata),
    )


def observation_channel_from_mapping(payload: Mapping[str, object]) -> ObservationChannelSpec:
    raw_times = payload.get("times_s", ())
    raw_values = payload.get("values", ())
    if not isinstance(raw_times, (list, tuple)) or not isinstance(raw_values, (list, tuple)):
        raise TypeError("observation times_s and values must be sequences")
    raw_noise = payload.get("noise", {})
    if not isinstance(raw_noise, Mapping):
        raise TypeError("observation noise must be a mapping")
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, Mapping):
        raise TypeError("observation metadata must be a mapping")
    operator_parameters = payload.get(
        "operator_parameters", payload.get("operator_config", payload.get("parameters", {}))
    )
    if not isinstance(operator_parameters, Mapping):
        raise TypeError("observation operator_parameters must be a mapping")
    return ObservationChannelSpec(
        name=str(payload.get("name", "")),
        observable=str(payload.get("observable", "")),
        unit=str(payload.get("unit", "")),
        times_s=tuple(raw_times),
        values=tuple(raw_values),
        data_path=None if payload.get("data_path") is None else str(payload["data_path"]),
        time_column=(None if payload.get("time_column") is None else str(payload["time_column"])),
        value_column=(
            None if payload.get("value_column") is None else str(payload["value_column"])
        ),
        operator=str(payload.get("operator", "identity")),
        operator_parameters=dict(operator_parameters),
        noise=noise_spec_from_mapping(raw_noise),
        metadata=dict(raw_metadata),
    )


ObservationChannel = ObservationChannelSpec
NoiseModelSpec = NoiseSpec

__all__ = [
    "NoiseKind",
    "NoiseModelSpec",
    "NoiseSpec",
    "ObservationChannel",
    "ObservationChannelSpec",
    "noise_spec_from_mapping",
    "observation_channel_from_mapping",
]
