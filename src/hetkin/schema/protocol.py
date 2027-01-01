"""Typed time-dependent control protocols for StudyDefinition inputs.

Protocol discontinuities are reported for one non-periodic definition or one
cycle of a periodic definition. Execution layers can translate those locations
by integer multiples of ``period_s`` when segmenting a longer integration.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
import csv
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Protocol, TypeAlias, cast

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_finite,
    ensure_non_empty_name,
    ensure_positive,
)

ProtocolValue: TypeAlias = float | dict[str, float]


class ProtocolDefinition(Protocol):
    """Common runtime interface implemented by every protocol definition."""

    kind: ClassVar[str]

    @property
    def metadata(self) -> dict[str, object]: ...

    @property
    def period_s(self) -> float | None: ...

    def evaluate(self, t: float) -> ProtocolValue: ...

    def discontinuities(self) -> tuple[float, ...]: ...


def _normalize_value(value: object, *, field_name: str) -> ProtocolValue:
    if isinstance(value, Mapping):
        normalized: dict[str, float] = {}
        for raw_name, raw_value in value.items():
            name = ensure_non_empty_name(field_name, str(raw_name))
            normalized[name] = ensure_finite(raw_value, field_name=f"{field_name}[{name}]")
        if not normalized:
            raise SchemaValidationError(f"{field_name} mapping must not be empty")
        return normalized
    return ensure_finite(value, field_name=field_name)


def _normalize_series(
    times_s: tuple[float, ...], values: tuple[object, ...], *, minimum_points: int
) -> tuple[tuple[float, ...], tuple[ProtocolValue, ...]]:
    times = tuple(ensure_finite(value, field_name="protocol times_s") for value in times_s)
    if len(times) < minimum_points:
        raise SchemaValidationError(
            f"protocol requires at least {minimum_points} time point(s); got {len(times)}"
        )
    if any(right <= left for left, right in zip(times, times[1:], strict=False)):
        raise SchemaValidationError("protocol times_s must be strictly increasing")
    normalized_values = tuple(
        _normalize_value(value, field_name=f"protocol values[{index}]")
        for index, value in enumerate(values)
    )
    if len(times) != len(normalized_values):
        raise SchemaValidationError("protocol times_s and values must have equal length")
    first = normalized_values[0]
    if isinstance(first, dict):
        keys = set(first)
        if any(not isinstance(value, dict) or set(value) != keys for value in normalized_values):
            raise SchemaValidationError(
                "mapping-valued protocol entries must all define the same component names"
            )
    elif any(isinstance(value, dict) for value in normalized_values):
        raise SchemaValidationError("protocol values must be uniformly scalar or mapping-valued")
    return times, normalized_values


def _interpolate(left: ProtocolValue, right: ProtocolValue, fraction: float) -> ProtocolValue:
    if isinstance(left, dict) and isinstance(right, dict):
        return {key: left[key] + (right[key] - left[key]) * fraction for key in left}
    if isinstance(left, dict) or isinstance(right, dict):  # guarded during validation
        raise TypeError("cannot interpolate mixed scalar and mapping protocol values")
    return left + (right - left) * fraction


@dataclass(frozen=True, slots=True)
class ConstantProtocol:
    """A control held at one scalar or component-mapping value."""

    value: ProtocolValue
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "constant"

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _normalize_value(self.value, field_name="constant value"))
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> None:
        return None

    def evaluate(self, t: float) -> ProtocolValue:
        ensure_finite(t, field_name="protocol evaluation time")
        return dict(self.value) if isinstance(self.value, dict) else self.value

    def discontinuities(self) -> tuple[float, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class PiecewiseConstantProtocol:
    """A right-continuous step protocol defined by segment start times."""

    times_s: tuple[float, ...]
    values: tuple[ProtocolValue, ...]
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "piecewise_constant"

    def __post_init__(self) -> None:
        times, values = _normalize_series(self.times_s, self.values, minimum_points=1)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> None:
        return None

    def evaluate(self, t: float) -> ProtocolValue:
        time = ensure_finite(t, field_name="protocol evaluation time")
        index = max(0, min(bisect_right(self.times_s, time) - 1, len(self.values) - 1))
        value = self.values[index]
        return dict(value) if isinstance(value, dict) else value

    def discontinuities(self) -> tuple[float, ...]:
        return self.times_s[1:]


@dataclass(frozen=True, slots=True)
class LinearRampProtocol:
    """Piecewise-linear interpolation through time/value control points."""

    times_s: tuple[float, ...]
    values: tuple[ProtocolValue, ...]
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "linear_ramp"

    def __post_init__(self) -> None:
        times, values = _normalize_series(self.times_s, self.values, minimum_points=2)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> None:
        return None

    def evaluate(self, t: float) -> ProtocolValue:
        time = ensure_finite(t, field_name="protocol evaluation time")
        if time <= self.times_s[0]:
            value = self.values[0]
            return dict(value) if isinstance(value, dict) else value
        if time >= self.times_s[-1]:
            value = self.values[-1]
            return dict(value) if isinstance(value, dict) else value
        index = bisect_right(self.times_s, time) - 1
        fraction = (time - self.times_s[index]) / (self.times_s[index + 1] - self.times_s[index])
        return _interpolate(self.values[index], self.values[index + 1], fraction)

    def discontinuities(self) -> tuple[float, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class SplineProtocol:
    """Natural cubic-spline interpolation with endpoint-value extrapolation."""

    times_s: tuple[float, ...]
    values: tuple[ProtocolValue, ...]
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "spline"

    def __post_init__(self) -> None:
        times, values = _normalize_series(self.times_s, self.values, minimum_points=2)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> None:
        return None

    def evaluate(self, t: float) -> ProtocolValue:
        from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]

        time = ensure_finite(t, field_name="protocol evaluation time")
        clipped = min(max(time, self.times_s[0]), self.times_s[-1])
        first = self.values[0]
        if isinstance(first, dict):
            return {
                key: float(
                    CubicSpline(
                        self.times_s,
                        [value[key] for value in self.values if isinstance(value, dict)],
                        bc_type="natural",
                    )(clipped)
                )
                for key in first
            }
        return float(CubicSpline(self.times_s, self.values, bc_type="natural")(clipped))

    def discontinuities(self) -> tuple[float, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class PeriodicProtocol:
    """Repeat a finite base protocol with a fixed period and optional phase."""

    protocol: ProtocolDefinition
    period_s: float
    phase_s: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "periodic"

    def __post_init__(self) -> None:
        if isinstance(self.protocol, PeriodicProtocol):
            raise SchemaValidationError("nested periodic protocols are not supported")
        object.__setattr__(self, "period_s", ensure_positive(self.period_s, field_name="period_s"))
        phase_s = ensure_finite(self.phase_s, field_name="phase_s") % self.period_s
        object.__setattr__(self, "phase_s", phase_s)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )
        outside = [
            value
            for value in self.protocol.discontinuities()
            if value < 0.0 or value >= self.period_s
        ]
        if outside:
            raise SchemaValidationError(
                "base protocol discontinuities must lie in the interval [0, period_s)"
            )

    def evaluate(self, t: float) -> ProtocolValue:
        time = ensure_finite(t, field_name="protocol evaluation time")
        local_time = (time - self.phase_s) % self.period_s
        return self.protocol.evaluate(local_time)

    def discontinuities(self) -> tuple[float, ...]:
        points: set[float] = set()
        for discontinuity in self.protocol.discontinuities():
            shifted = (discontinuity + self.phase_s) % self.period_s
            points.add(self.period_s if shifted == 0.0 else shifted)

        epsilon = max(self.period_s * 1.0e-12, 1.0e-12)
        left = self.protocol.evaluate(max(0.0, self.period_s - epsilon))
        right = self.protocol.evaluate(0.0)
        if left != right:
            points.add(self.period_s if self.phase_s == 0.0 else self.phase_s)
        return tuple(sorted(points))


@dataclass(frozen=True, slots=True)
class FileDrivenProtocol:
    """Protocol read from a delimited text file on first evaluation."""

    path: str
    time_column: str = "time_s"
    value_columns: tuple[str, ...] = ("value",)
    interpolation: str = "linear"
    delimiter: str = ","
    metadata: dict[str, object] = field(default_factory=dict)
    kind: ClassVar[str] = "file_driven"

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", ensure_non_empty_name("protocol file path", self.path))
        object.__setattr__(
            self, "time_column", ensure_non_empty_name("protocol time column", self.time_column)
        )
        columns = tuple(
            ensure_non_empty_name("protocol value column", value) for value in self.value_columns
        )
        if not columns:
            raise SchemaValidationError("file-driven protocol requires at least one value column")
        object.__setattr__(self, "value_columns", columns)
        interpolation = str(self.interpolation).strip().lower()
        if interpolation not in {"piecewise_constant", "linear", "spline"}:
            raise SchemaValidationError(
                "file-driven interpolation must be piecewise_constant, linear, or spline"
            )
        object.__setattr__(self, "interpolation", interpolation)
        if len(self.delimiter) != 1:
            raise SchemaValidationError("file-driven delimiter must be one character")
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> None:
        return None

    def _resolved(self) -> ProtocolDefinition:
        times, values = _read_protocol_file(
            str(Path(self.path).expanduser().resolve()),
            self.time_column,
            self.value_columns,
            self.delimiter,
        )
        if self.interpolation == "piecewise_constant":
            return PiecewiseConstantProtocol(times_s=times, values=values)
        if self.interpolation == "spline":
            return SplineProtocol(times_s=times, values=values)
        return LinearRampProtocol(times_s=times, values=values)

    def evaluate(self, t: float) -> ProtocolValue:
        return self._resolved().evaluate(t)

    def discontinuities(self) -> tuple[float, ...]:
        return self._resolved().discontinuities()


@lru_cache(maxsize=32)
def _read_protocol_file(
    path: str, time_column: str, value_columns: tuple[str, ...], delimiter: str
) -> tuple[tuple[float, ...], tuple[ProtocolValue, ...]]:
    rows: list[dict[str, str]] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if reader.fieldnames is None:
            raise SchemaValidationError(f"protocol file {path!r} has no header")
        missing = [name for name in (time_column, *value_columns) if name not in reader.fieldnames]
        if missing:
            raise SchemaValidationError(
                f"protocol file {path!r} is missing column(s): {', '.join(missing)}"
            )
        rows.extend(reader)
    if not rows:
        raise SchemaValidationError(f"protocol file {path!r} contains no data rows")
    times = tuple(
        ensure_finite(row[time_column], field_name=f"{path}:{time_column}") for row in rows
    )
    if len(value_columns) == 1:
        values: tuple[ProtocolValue, ...] = tuple(
            ensure_finite(row[value_columns[0]], field_name=f"{path}:{value_columns[0]}")
            for row in rows
        )
    else:
        values = tuple(
            {name: ensure_finite(row[name], field_name=f"{path}:{name}") for name in value_columns}
            for row in rows
        )
    return times, values


ProtocolSpec: TypeAlias = (
    ConstantProtocol
    | PiecewiseConstantProtocol
    | LinearRampProtocol
    | SplineProtocol
    | PeriodicProtocol
    | FileDrivenProtocol
)


@dataclass(frozen=True, slots=True)
class _ProtocolWrapper:
    protocol: ProtocolSpec
    unit: str
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit", ensure_non_empty_name("protocol unit", self.unit))
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="protocol metadata")
        )

    @property
    def period_s(self) -> float | None:
        return self.protocol.period_s

    def evaluate(self, t: float) -> ProtocolValue:
        return self.protocol.evaluate(t)

    def discontinuities(self) -> tuple[float, ...]:
        return self.protocol.discontinuities()


@dataclass(frozen=True, slots=True)
class PotentialProtocol(_ProtocolWrapper):
    """Applied or interfacial potential protocol."""

    unit: str = "V"
    reference: str | None = None
    kind: ClassVar[str] = "potential"

    def __post_init__(self) -> None:
        super(PotentialProtocol, self).__post_init__()
        if self.reference is not None:
            object.__setattr__(
                self, "reference", ensure_non_empty_name("potential reference", self.reference)
            )


@dataclass(frozen=True, slots=True)
class TemperatureProtocol(_ProtocolWrapper):
    unit: str = "K"
    kind: ClassVar[str] = "temperature"


@dataclass(frozen=True, slots=True)
class FeedProtocol(_ProtocolWrapper):
    unit: str = "mole_fraction"
    kind: ClassVar[str] = "feed"


@dataclass(frozen=True, slots=True)
class PressureProtocol(_ProtocolWrapper):
    unit: str = "bar"
    kind: ClassVar[str] = "pressure"


@dataclass(frozen=True, slots=True)
class FlowProtocol(_ProtocolWrapper):
    unit: str = "mol/s"
    kind: ClassVar[str] = "flow"


@dataclass(frozen=True, slots=True)
class IsotopeProtocol(_ProtocolWrapper):
    unit: str = "fraction"
    kind: ClassVar[str] = "isotope"


@dataclass(frozen=True, slots=True)
class PhProtocol(_ProtocolWrapper):
    unit: str = "dimensionless"
    kind: ClassVar[str] = "ph"


ProtocolWrapper: TypeAlias = (
    PotentialProtocol
    | TemperatureProtocol
    | FeedProtocol
    | PressureProtocol
    | FlowProtocol
    | IsotopeProtocol
    | PhProtocol
)


def protocol_to_mapping(protocol: ProtocolDefinition) -> dict[str, object]:
    """Return a discriminator-bearing, stable serialization mapping."""

    payload: dict[str, object] = {"kind": protocol.kind}
    if isinstance(protocol, ConstantProtocol):
        payload["value"] = protocol.value
    elif isinstance(protocol, (PiecewiseConstantProtocol, LinearRampProtocol, SplineProtocol)):
        payload["times_s"] = list(protocol.times_s)
        payload["values"] = list(protocol.values)
    elif isinstance(protocol, PeriodicProtocol):
        payload.update(
            {
                "period_s": protocol.period_s,
                "phase_s": protocol.phase_s,
                "protocol": protocol_to_mapping(protocol.protocol),
            }
        )
    elif isinstance(protocol, FileDrivenProtocol):
        payload.update(
            {
                "path": protocol.path,
                "time_column": protocol.time_column,
                "value_columns": list(protocol.value_columns),
                "interpolation": protocol.interpolation,
                "delimiter": protocol.delimiter,
            }
        )
    else:  # pragma: no cover - exhaustiveness guard for third-party objects
        raise TypeError(f"unsupported protocol type: {type(protocol).__name__}")
    if protocol.metadata:
        payload["metadata"] = dict(protocol.metadata)
    return payload


def protocol_from_mapping(payload: Mapping[str, object]) -> ProtocolSpec:
    """Load one concrete protocol from a discriminator-bearing mapping."""

    kind = str(payload.get("kind", payload.get("type", ""))).strip().lower()
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise TypeError("protocol.metadata must be a mapping")
    if kind == "constant":
        return ConstantProtocol(
            value=cast(ProtocolValue, payload.get("value")), metadata=dict(metadata)
        )
    if kind in {"piecewise_constant", "linear_ramp", "spline"}:
        raw_times = payload.get("times_s")
        raw_values = payload.get("values")
        if not isinstance(raw_times, (list, tuple)) or not isinstance(raw_values, (list, tuple)):
            raise TypeError(f"{kind} protocol requires sequence times_s and values")
        times_s = tuple(cast(float, value) for value in raw_times)
        values = tuple(cast(ProtocolValue, value) for value in raw_values)
        if kind == "piecewise_constant":
            return PiecewiseConstantProtocol(
                times_s=times_s,
                values=values,
                metadata=dict(metadata),
            )
        if kind == "linear_ramp":
            return LinearRampProtocol(
                times_s=times_s,
                values=values,
                metadata=dict(metadata),
            )
        return SplineProtocol(
            times_s=times_s,
            values=values,
            metadata=dict(metadata),
        )
    if kind == "periodic":
        nested = payload.get("protocol")
        if not isinstance(nested, Mapping):
            raise TypeError("periodic protocol requires a nested protocol mapping")
        return PeriodicProtocol(
            protocol=protocol_from_mapping(nested),
            period_s=cast(float, payload.get("period_s")),
            phase_s=cast(float, payload.get("phase_s", 0.0)),
            metadata=dict(metadata),
        )
    if kind == "file_driven":
        raw_columns = payload.get("value_columns", ("value",))
        if not isinstance(raw_columns, (list, tuple)):
            raise TypeError("file-driven value_columns must be a sequence")
        return FileDrivenProtocol(
            path=str(payload.get("path", "")),
            time_column=str(payload.get("time_column", "time_s")),
            value_columns=tuple(str(value) for value in raw_columns),
            interpolation=str(payload.get("interpolation", "linear")),
            delimiter=str(payload.get("delimiter", ",")),
            metadata=dict(metadata),
        )
    raise SchemaValidationError(
        "protocol kind must be constant, piecewise_constant, linear_ramp, spline, "
        "periodic, or file_driven"
    )


def protocol_wrapper_to_mapping(wrapper: ProtocolWrapper) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": wrapper.kind,
        "unit": wrapper.unit,
        "protocol": protocol_to_mapping(wrapper.protocol),
    }
    if isinstance(wrapper, PotentialProtocol) and wrapper.reference is not None:
        payload["reference"] = wrapper.reference
    if wrapper.metadata:
        payload["metadata"] = dict(wrapper.metadata)
    return payload


def protocol_wrapper_from_mapping(payload: Mapping[str, object]) -> ProtocolWrapper:
    kind = str(payload.get("kind", payload.get("type", ""))).strip().lower()
    nested = payload.get("protocol", payload.get("definition"))
    if not isinstance(nested, Mapping):
        raise TypeError(f"{kind or 'control'} wrapper requires a protocol mapping")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise TypeError("protocol wrapper metadata must be a mapping")
    wrapper_types = {
        "potential": PotentialProtocol,
        "temperature": TemperatureProtocol,
        "feed": FeedProtocol,
        "pressure": PressureProtocol,
        "flow": FlowProtocol,
        "isotope": IsotopeProtocol,
        "ph": PhProtocol,
    }
    if kind not in wrapper_types:
        raise SchemaValidationError(
            "protocol wrapper kind must be potential, temperature, feed, pressure, "
            "flow, isotope, or ph"
        )
    protocol = protocol_from_mapping(nested)
    unit = None if payload.get("unit") is None else str(payload["unit"])
    if kind == "potential":
        return PotentialProtocol(
            protocol=protocol,
            unit="V" if unit is None else unit,
            reference=(None if payload.get("reference") is None else str(payload["reference"])),
            metadata=dict(metadata),
        )
    if kind == "temperature":
        return TemperatureProtocol(
            protocol=protocol,
            unit="K" if unit is None else unit,
            metadata=dict(metadata),
        )
    if kind == "feed":
        return FeedProtocol(
            protocol=protocol,
            unit="mole_fraction" if unit is None else unit,
            metadata=dict(metadata),
        )
    if kind == "pressure":
        return PressureProtocol(
            protocol=protocol,
            unit="bar" if unit is None else unit,
            metadata=dict(metadata),
        )
    if kind == "flow":
        return FlowProtocol(
            protocol=protocol,
            unit="mol/s" if unit is None else unit,
            metadata=dict(metadata),
        )
    if kind == "isotope":
        return IsotopeProtocol(
            protocol=protocol,
            unit="fraction" if unit is None else unit,
            metadata=dict(metadata),
        )
    return PhProtocol(
        protocol=protocol,
        unit="dimensionless" if unit is None else unit,
        metadata=dict(metadata),
    )


__all__ = [
    "ConstantProtocol",
    "FeedProtocol",
    "FileDrivenProtocol",
    "FlowProtocol",
    "IsotopeProtocol",
    "LinearRampProtocol",
    "PeriodicProtocol",
    "PhProtocol",
    "PiecewiseConstantProtocol",
    "PotentialProtocol",
    "PressureProtocol",
    "ProtocolDefinition",
    "ProtocolSpec",
    "ProtocolValue",
    "ProtocolWrapper",
    "SplineProtocol",
    "TemperatureProtocol",
    "protocol_from_mapping",
    "protocol_to_mapping",
    "protocol_wrapper_from_mapping",
    "protocol_wrapper_to_mapping",
]
