"""Compiled coupled runtime graph over statically owned component states."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import inspect
from types import MappingProxyType
from typing import cast

import jax
import jax.numpy as jnp

from hetkin.core.components import (
    PhysicsComponent,
    RuntimeContext,
    RuntimeControls,
    RuntimeParameters,
    StateInputScope,
)

from .state_layout import StateLayout, StateSlice

_VALID_STATE_INPUT_SCOPES = frozenset(("global", "local"))


def _state_input_scope(component: PhysicsComponent) -> StateInputScope:
    scope = getattr(component, "state_input_scope", "global")
    if not isinstance(scope, str) or scope not in _VALID_STATE_INPUT_SCOPES:
        raise ValueError(
            f"component {type(component).__name__} has unsupported state input scope {scope!r}; "
            "expected 'global' or 'local'"
        )
    return cast(StateInputScope, scope)


def _accepts_controls_in_observables(component: PhysicsComponent) -> bool:
    try:
        params = inspect.signature(component.observables).parameters
    except (TypeError, ValueError):
        return False
    if "controls" in params:
        return True
    positional = [
        p
        for p in params.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
    ]
    return (
        any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in positional) or len(positional) >= 4
    )


def _component_state(
    component: PhysicsComponent,
    global_state: jax.Array,
    state_slice: StateSlice,
) -> jax.Array:
    if _state_input_scope(component) == "global":
        return global_state
    local_state = global_state[state_slice.index].reshape(state_slice.shape)
    if local_state.shape != state_slice.shape:
        raise ValueError(
            f"component {state_slice.owner!r} received local state shape {local_state.shape}; "
            f"expected {state_slice.shape}"
        )
    return local_state


@dataclass(frozen=True, slots=True)
class RuntimeGraphDiagnostics:
    """Namespaced invariant values and state-constraint violation magnitudes."""

    invariants: Mapping[str, float | jax.Array] = field(default_factory=dict)
    constraint_violations: Mapping[str, jax.Array] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "invariants", MappingProxyType(dict(self.invariants)))
        object.__setattr__(
            self,
            "constraint_violations",
            MappingProxyType(dict(self.constraint_violations)),
        )


@dataclass(frozen=True, slots=True)
class CompiledRuntimeGraph:
    """Components, their static state layout, and coupled dispatch operations."""

    components: tuple[PhysicsComponent, ...]
    state_layout: StateLayout = field(init=False)

    def __post_init__(self) -> None:
        components = tuple(self.components)
        for component in components:
            if not isinstance(component, PhysicsComponent):
                raise TypeError(
                    f"component {type(component).__name__} does not implement PhysicsComponent"
                )
            _state_input_scope(component)
        specs = tuple(component.state_spec() for component in components)
        layout = StateLayout.allocate(specs)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "state_layout", layout)

    @classmethod
    def compile(cls, components: Sequence[PhysicsComponent]) -> CompiledRuntimeGraph:
        return cls(components=tuple(components))

    def initialize(self, context: RuntimeContext | None = None) -> jax.Array:
        """Initialize every component and pack the results into one global vector."""

        resolved_context = RuntimeContext() if context is None else context
        values: dict[str, jax.Array] = {}
        for component in self.components:
            spec = component.state_spec()
            value = jnp.asarray(component.initialize(resolved_context.problem, resolved_context))
            if value.shape != spec.shape:
                raise ValueError(
                    f"component {spec.owner!r} initialized state {spec.name!r} with shape "
                    f"{value.shape}; expected {spec.shape}"
                )
            values[spec.name] = value
        return self.state_layout.pack(values)

    def rhs(
        self,
        time: jax.Array | float,
        global_state: jax.Array,
        parameters: RuntimeParameters | None = None,
        controls: RuntimeControls | None = None,
    ) -> jax.Array:
        """Dispatch component RHS calls and place each result in its owned slice."""

        state = self.state_layout.validate_vector(global_state)
        resolved_parameters = RuntimeParameters() if parameters is None else parameters
        resolved_controls = RuntimeControls() if controls is None else controls
        derivative = jnp.zeros_like(state)
        for component in self.components:
            spec = component.state_spec()
            state_slice = self.state_layout.by_owner(spec.owner)
            component_state = _component_state(component, state, state_slice)
            local_rhs = jnp.asarray(
                component.rhs(
                    jnp.asarray(time),
                    component_state,
                    resolved_parameters,
                    resolved_controls,
                )
            )
            if local_rhs.shape != state_slice.shape:
                raise ValueError(
                    f"component {spec.owner!r} returned RHS shape {local_rhs.shape}; "
                    f"expected {state_slice.shape}"
                )
            derivative = derivative.at[state_slice.index].set(local_rhs.reshape(-1))
        return derivative

    def observables(
        self,
        time: jax.Array | float,
        global_state: jax.Array,
        parameters: RuntimeParameters | None = None,
        controls: RuntimeControls | None = None,
    ) -> dict[str, jax.Array]:
        """Aggregate component observables under stable ``owner.name`` keys."""

        state = self.state_layout.validate_vector(global_state)
        resolved_parameters = RuntimeParameters() if parameters is None else parameters
        resolved_controls = RuntimeControls() if controls is None else controls
        aggregated: dict[str, jax.Array] = {}
        for component in self.components:
            spec = component.state_spec()
            owner = spec.owner
            state_slice = self.state_layout.by_owner(owner)
            component_state = _component_state(component, state, state_slice)
            if _accepts_controls_in_observables(component):
                local = component.observables(  # type: ignore[call-arg]
                    jnp.asarray(time),
                    component_state,
                    resolved_parameters,
                    resolved_controls,
                )
            else:
                local = component.observables(
                    jnp.asarray(time), component_state, resolved_parameters
                )
            if not isinstance(local, Mapping):
                raise TypeError(f"component {owner!r} observables must return a mapping")
            for name, value in local.items():
                key = f"{owner}.{name}"
                if key in aggregated:
                    raise ValueError(f"duplicate observable name {key!r}")
                aggregated[key] = jnp.asarray(value)
        return aggregated

    def invariants(self, global_state: jax.Array) -> dict[str, float | jax.Array]:
        """Aggregate component invariants under stable ``owner.name`` keys."""

        state = self.state_layout.validate_vector(global_state)
        aggregated: dict[str, float | jax.Array] = {}
        for component in self.components:
            spec = component.state_spec()
            owner = spec.owner
            state_slice = self.state_layout.by_owner(owner)
            component_state = _component_state(component, state, state_slice)
            local = component.invariants(component_state)
            if not isinstance(local, Mapping):
                raise TypeError(f"component {owner!r} invariants must return a mapping")
            for name, value in local.items():
                key = f"{owner}.{name}"
                if key in aggregated:
                    raise ValueError(f"duplicate invariant name {key!r}")
                aggregated[key] = value
        return aggregated

    def diagnostics(self, global_state: jax.Array) -> RuntimeGraphDiagnostics:
        state = self.state_layout.validate_vector(global_state)
        violations: dict[str, jax.Array] = {}
        for state_slice in self.state_layout.slices:
            local = state[state_slice.index].reshape(state_slice.shape)
            minimum = state_slice.constraints.get("minimum")
            if minimum is not None:
                violations[f"{state_slice.owner}.{state_slice.name}.minimum"] = jnp.max(
                    jnp.maximum(minimum - local, 0.0)
                )
            maximum = state_slice.constraints.get("maximum")
            if maximum is not None:
                violations[f"{state_slice.owner}.{state_slice.name}.maximum"] = jnp.max(
                    jnp.maximum(local - maximum, 0.0)
                )
        return RuntimeGraphDiagnostics(
            invariants=self.invariants(state),
            constraint_violations=violations,
        )


__all__ = ["CompiledRuntimeGraph", "RuntimeGraphDiagnostics"]
