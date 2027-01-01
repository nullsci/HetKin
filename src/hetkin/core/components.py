"""Shared contracts for coupled HetKin physics components."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast, runtime_checkable

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.schema.protocol import (
    ConstantProtocol,
    FileDrivenProtocol,
    LinearRampProtocol,
    PeriodicProtocol,
    PiecewiseConstantProtocol,
    SplineProtocol,
)
from hetkin.schema.validation import ensure_integer

StateKind = Literal["differential", "algebraic"]
StateInputScope = Literal["global", "local"]


def _immutable_mapping(values: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType({} if values is None else dict(values))


@dataclass(frozen=True, slots=True)
class StateSpec:
    """Static declaration of one component-owned state block."""

    name: str
    unit: str
    owner: str
    shape: tuple[int, ...] | None = None
    size: int | None = None
    kind: StateKind = "differential"
    constraints: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        owner = str(self.owner).strip()
        unit = str(self.unit).strip()
        if not name:
            raise ValueError("state name must not be empty")
        if not owner:
            raise ValueError("state owner must not be empty")
        if not unit:
            raise ValueError("state unit must not be empty")
        if self.kind not in {"differential", "algebraic"}:
            raise ValueError("state kind must be 'differential' or 'algebraic'")

        shape = (
            None
            if self.shape is None
            else tuple(
                ensure_integer(value, field_name="state shape dimension") for value in self.shape
            )
        )
        if shape is not None and any(value <= 0 for value in shape):
            raise ValueError("state shape dimensions must be positive")
        shape_size = None if shape is None else math.prod(shape)
        size = None if self.size is None else ensure_integer(self.size, field_name="state size")
        if size is not None and size <= 0:
            raise ValueError("state size must be positive")
        if shape_size is None and size is None:
            raise ValueError("state requires shape or size")
        if shape_size is not None and size is not None and shape_size != size:
            raise ValueError(
                f"state shape {shape} has size {shape_size}, which does not match size {size}"
            )
        resolved_size = shape_size if size is None else size
        assert resolved_size is not None
        resolved_shape = (resolved_size,) if shape is None else shape

        constraints = {str(key): float(value) for key, value in self.constraints.items()}
        unknown = set(constraints) - {"minimum", "maximum"}
        if unknown:
            raise ValueError(f"unsupported state constraints: {sorted(unknown)}")
        if any(not math.isfinite(value) for value in constraints.values()):
            raise ValueError("state constraints must be finite")
        if (
            "minimum" in constraints
            and "maximum" in constraints
            and constraints["minimum"] > constraints["maximum"]
        ):
            raise ValueError("state minimum must not exceed maximum")

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "shape", resolved_shape)
        object.__setattr__(self, "size", resolved_size)
        object.__setattr__(self, "constraints", MappingProxyType(constraints))

    @property
    def differential(self) -> bool:
        return self.kind == "differential"


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    """Compile-time/runtime objects made available during component initialization."""

    problem: object | None = None
    compiled_problem: object | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _immutable_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class RuntimeParameters:
    """Named coupled-model parameters kept separate from the static state layout."""

    values: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _immutable_mapping(self.values))

    def __getitem__(self, name: str) -> object:
        return self.values[name]

    def get(self, name: str, default: object = None) -> object:
        return self.values.get(name, default)


class _RuntimeProtocol(Protocol):
    def evaluate(self, time: jax.Array | float) -> object: ...


class _ControlDefinition(Protocol):
    @property
    def period_s(self) -> float | None: ...

    def discontinuities(self) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class _ConstantRuntimeProtocol:
    value: object

    def evaluate(self, time: jax.Array | float) -> object:
        del time
        return self.value


@dataclass(frozen=True, slots=True)
class _SeriesRuntimeProtocol:
    times: jax.Array
    values: object
    interpolation: Literal["step", "linear"]

    def evaluate(self, time: jax.Array | float) -> object:
        index = jnp.clip(
            jnp.searchsorted(self.times, time, side="right") - 1, 0, self.times.size - 1
        )
        if self.interpolation == "step" or self.times.size == 1:
            return _take_value(self.values, index)
        right_index = jnp.minimum(index + 1, self.times.size - 1)
        left_time = self.times[index]
        right_time = self.times[right_index]
        denominator = jnp.where(right_time > left_time, right_time - left_time, 1.0)
        fraction = jnp.where(right_index > index, (time - left_time) / denominator, 0.0)
        fraction = jnp.clip(fraction, 0.0, 1.0)
        return _interpolate_value(self.values, index, right_index, fraction)


@dataclass(frozen=True, slots=True)
class _SplineRuntimeProtocol:
    times: jax.Array
    coefficients: object

    def evaluate(self, time: jax.Array | float) -> object:
        clipped = jnp.clip(time, self.times[0], self.times[-1])
        index = jnp.clip(
            jnp.searchsorted(self.times, clipped, side="right") - 1, 0, self.times.size - 2
        )
        delta = clipped - self.times[index]
        return _evaluate_spline_value(self.coefficients, index, delta)


@dataclass(frozen=True, slots=True)
class _PeriodicRuntimeProtocol:
    protocol: _RuntimeProtocol
    period_s: float
    phase_s: float

    def evaluate(self, time: jax.Array | float) -> object:
        local_time = jnp.mod(time - self.phase_s, self.period_s)
        return self.protocol.evaluate(local_time)


def _as_runtime_value(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): jnp.asarray(item) for key, item in value.items()})
    return jnp.asarray(value)


def _stack_runtime_values(values: tuple[object, ...]) -> object:
    if isinstance(values[0], Mapping):
        keys = tuple(values[0])
        return MappingProxyType(
            {
                key: jnp.asarray([value[key] for value in values if isinstance(value, Mapping)])
                for key in keys
            }
        )
    return jnp.asarray(values)


def _take_value(values: object, index: jax.Array) -> object:
    if isinstance(values, Mapping):
        return {key: cast(jax.Array, value)[index] for key, value in values.items()}
    return cast(jax.Array, values)[index]


def _interpolate_value(
    values: object, left: jax.Array, right: jax.Array, fraction: jax.Array
) -> object:
    if isinstance(values, Mapping):
        return {
            key: cast(jax.Array, value)[left]
            + (cast(jax.Array, value)[right] - cast(jax.Array, value)[left]) * fraction
            for key, value in values.items()
        }
    array = cast(jax.Array, values)
    return array[left] + (array[right] - array[left]) * fraction


def _spline_coefficients(times: tuple[float, ...], values: tuple[object, ...]) -> object:
    from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]

    if isinstance(values[0], Mapping):
        keys = tuple(values[0])
        return MappingProxyType(
            {
                key: jnp.asarray(
                    CubicSpline(
                        times,
                        [value[key] for value in values if isinstance(value, Mapping)],
                        bc_type="natural",
                    ).c
                )
                for key in keys
            }
        )
    return jnp.asarray(CubicSpline(times, values, bc_type="natural").c)


def _evaluate_spline_value(coefficients: object, index: jax.Array, delta: jax.Array) -> object:
    if isinstance(coefficients, Mapping):
        return {
            key: (
                (cast(jax.Array, value)[0, index] * delta + cast(jax.Array, value)[1, index])
                * delta
                + cast(jax.Array, value)[2, index]
            )
            * delta
            + cast(jax.Array, value)[3, index]
            for key, value in coefficients.items()
        }
    array = cast(jax.Array, coefficients)
    return ((array[0, index] * delta + array[1, index]) * delta + array[2, index]) * delta + array[
        3, index
    ]


def _compile_runtime_protocol(protocol: object) -> _RuntimeProtocol:
    if isinstance(protocol, ConstantProtocol):
        return _ConstantRuntimeProtocol(_as_runtime_value(protocol.value))
    if isinstance(protocol, PiecewiseConstantProtocol):
        return _SeriesRuntimeProtocol(
            jnp.asarray(protocol.times_s), _stack_runtime_values(protocol.values), "step"
        )
    if isinstance(protocol, LinearRampProtocol):
        return _SeriesRuntimeProtocol(
            jnp.asarray(protocol.times_s), _stack_runtime_values(protocol.values), "linear"
        )
    if isinstance(protocol, SplineProtocol):
        return _SplineRuntimeProtocol(
            times=jnp.asarray(protocol.times_s),
            coefficients=_spline_coefficients(protocol.times_s, protocol.values),
        )
    if isinstance(protocol, PeriodicProtocol):
        return _PeriodicRuntimeProtocol(
            protocol=_compile_runtime_protocol(protocol.protocol),
            period_s=protocol.period_s,
            phase_s=protocol.phase_s,
        )
    if isinstance(protocol, FileDrivenProtocol):
        return _compile_runtime_protocol(protocol._resolved())
    raise TypeError(f"unsupported runtime protocol type {type(protocol).__name__}")


@dataclass(frozen=True, slots=True)
class RuntimeControls:
    """JAX-evaluable named study protocols and their exact discontinuities."""

    protocols: Mapping[str, object] = field(default_factory=dict)
    _compiled: Mapping[str, _RuntimeProtocol] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        protocols = {str(name): value for name, value in self.protocols.items()}
        compiled: dict[str, _RuntimeProtocol] = {}
        for name, wrapper in protocols.items():
            protocol = getattr(wrapper, "protocol", wrapper)
            compiled[name] = _compile_runtime_protocol(protocol)
        object.__setattr__(self, "protocols", MappingProxyType(protocols))
        object.__setattr__(self, "_compiled", MappingProxyType(compiled))

    def value(self, name: str, time: jax.Array | float) -> object:
        return self._compiled[name].evaluate(time)

    def evaluate(self, time: jax.Array | float) -> dict[str, object]:
        return {name: protocol.evaluate(time) for name, protocol in self._compiled.items()}

    def discontinuities(self, start_time: float, end_time: float) -> tuple[float, ...]:
        """Return every unique jump strictly inside ``(start_time, end_time)``."""

        if not math.isfinite(start_time) or not math.isfinite(end_time):
            raise ValueError("control interval endpoints must be finite")
        if end_time < start_time:
            raise ValueError("control interval end must not precede its start")
        points: set[float] = set()
        for wrapper in self.protocols.values():
            control = cast(_ControlDefinition, wrapper)
            base_points = tuple(float(value) for value in control.discontinuities())
            period = control.period_s
            if period is None:
                points.update(value for value in base_points if start_time < value < end_time)
                continue
            for base_point in base_points:
                first_cycle = math.floor((start_time - base_point) / period) + 1
                cycle = first_cycle
                while True:
                    value = base_point + cycle * period
                    if value >= end_time:
                        break
                    if value > start_time:
                        points.add(value)
                    cycle += 1
        return tuple(sorted(points))


@runtime_checkable
class PhysicsComponent(Protocol):
    """Runtime-checkable contract for one statically allocated physics block.

    Components may optionally declare ``state_input_scope`` as ``"local"`` to
    receive only their owner-local state block. The default graph dispatch scope
    is ``"global"`` for backwards compatibility.
    """

    def state_spec(self) -> StateSpec: ...

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array: ...

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array: ...

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
    ) -> Mapping[str, jax.Array]: ...

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]: ...


__all__ = [
    "PhysicsComponent",
    "RuntimeContext",
    "RuntimeControls",
    "RuntimeParameters",
    "StateInputScope",
    "StateKind",
    "StateSpec",
]
