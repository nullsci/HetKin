"""Immutable allocation of component states into one JAX-static vector."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import jax
import jax.numpy as jnp

from hetkin.core.components import StateKind, StateSpec


@dataclass(frozen=True, slots=True)
class StateSlice:
    """One named, component-owned slice of a global state vector."""

    name: str
    owner: str
    start: int
    stop: int
    shape: tuple[int, ...]
    unit: str
    kind: StateKind
    constraints: Mapping[str, float]

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("state slice offsets must define a non-empty forward interval")
        if self.stop - self.start != self.size:
            raise ValueError("state slice offsets do not match its shape")
        object.__setattr__(self, "constraints", MappingProxyType(dict(self.constraints)))

    @property
    def size(self) -> int:
        size = 1
        for dimension in self.shape:
            size *= dimension
        return size

    @property
    def index(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True, slots=True)
class StateLayout:
    """Deterministic, immutable state allocation with a static total size."""

    slices: tuple[StateSlice, ...]
    total_size: int

    def __post_init__(self) -> None:
        expected_start = 0
        names: set[str] = set()
        owners: set[str] = set()
        for state_slice in self.slices:
            if state_slice.start != expected_start:
                raise ValueError("state layout slices must be contiguous and ordered")
            if state_slice.name in names:
                raise ValueError(f"duplicate state name {state_slice.name!r}")
            if state_slice.owner in owners:
                raise ValueError(f"overlapping state ownership for {state_slice.owner!r}")
            names.add(state_slice.name)
            owners.add(state_slice.owner)
            expected_start = state_slice.stop
        if self.total_size != expected_start:
            raise ValueError("state layout total size does not match allocated slices")

    @classmethod
    def allocate(cls, specs: Iterable[StateSpec]) -> StateLayout:
        """Allocate specs in input order using deterministic contiguous offsets."""

        offset = 0
        slices: list[StateSlice] = []
        for spec in specs:
            assert spec.shape is not None
            assert spec.size is not None
            slices.append(
                StateSlice(
                    name=spec.name,
                    owner=spec.owner,
                    start=offset,
                    stop=offset + spec.size,
                    shape=spec.shape,
                    unit=spec.unit,
                    kind=spec.kind,
                    constraints=spec.constraints,
                )
            )
            offset += spec.size
        return cls(slices=tuple(slices), total_size=offset)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(state_slice.name for state_slice in self.slices)

    @property
    def owners(self) -> tuple[str, ...]:
        return tuple(state_slice.owner for state_slice in self.slices)

    def by_name(self, name: str) -> StateSlice:
        for state_slice in self.slices:
            if state_slice.name == name:
                return state_slice
        raise KeyError(name)

    def by_owner(self, owner: str) -> StateSlice:
        for state_slice in self.slices:
            if state_slice.owner == owner:
                return state_slice
        raise KeyError(owner)

    def extract(self, vector: jax.Array, name: str) -> jax.Array:
        state_slice = self.by_name(name)
        checked = self.validate_vector(vector)
        return checked[state_slice.index].reshape(state_slice.shape)

    def pack(self, values: Mapping[str, object]) -> jax.Array:
        """Pack exactly one correctly shaped value for every named state."""

        missing = set(self.names) - set(values)
        unexpected = set(values) - set(self.names)
        if missing or unexpected:
            details: list[str] = []
            if missing:
                details.append(f"missing {sorted(missing)}")
            if unexpected:
                details.append(f"unexpected {sorted(unexpected)}")
            raise ValueError("state values do not match layout: " + ", ".join(details))
        arrays: list[jax.Array] = []
        for state_slice in self.slices:
            value = jnp.asarray(values[state_slice.name])
            if value.shape != state_slice.shape:
                raise ValueError(
                    f"state {state_slice.name!r} has shape {value.shape}; "
                    f"expected {state_slice.shape}"
                )
            arrays.append(value.reshape(-1))
        if not arrays:
            return jnp.empty((0,), dtype=float)
        dtype = jnp.result_type(*arrays)
        return jnp.concatenate([array.astype(dtype) for array in arrays])

    def unpack(self, vector: jax.Array) -> dict[str, jax.Array]:
        checked = self.validate_vector(vector)
        return {
            state_slice.name: checked[state_slice.index].reshape(state_slice.shape)
            for state_slice in self.slices
        }

    def validate_vector(self, vector: jax.Array) -> jax.Array:
        array = jnp.asarray(vector)
        if array.ndim != 1 or array.shape[0] != self.total_size:
            raise ValueError(f"global state has shape {array.shape}; expected ({self.total_size},)")
        return array


__all__ = ["StateLayout", "StateSlice"]
