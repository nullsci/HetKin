"""Coupled phase-fraction, adsorbate-inventory, and hysteresis dynamics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, cast

import jax
import jax.numpy as jnp

from hetkin.core.components import (
    RuntimeContext,
    RuntimeControls,
    RuntimeParameters,
    StateInputScope,
    StateSpec,
)

from .phases import SurfacePhaseDef
from .transitions import SurfaceTransitionDef


@dataclass(frozen=True, slots=True)
class HysteresisDef:
    """Bounded first-order hysteresis target ``dh/dt = (h_eq - h) / tau``."""

    relaxation_time_s: float = 1.0
    initial_value: float = 0.0
    potential_midpoint_v: float = 0.0
    potential_scale_v: float = 0.1
    coverage_couplings: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = (
            self.relaxation_time_s,
            self.initial_value,
            self.potential_midpoint_v,
            self.potential_scale_v,
        )
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("hysteresis parameters must be finite")
        if float(self.relaxation_time_s) <= 0.0:
            raise ValueError("hysteresis relaxation_time_s must be > 0")
        if float(self.potential_scale_v) <= 0.0:
            raise ValueError("hysteresis potential_scale_v must be > 0")
        if not 0.0 <= float(self.initial_value) <= 1.0:
            raise ValueError("hysteresis initial_value must lie in [0, 1]")
        couplings = {
            str(name).strip(): float(value) for name, value in self.coverage_couplings.items()
        }
        if any(not name for name in couplings):
            raise ValueError("hysteresis coverage coupling names must be non-empty")
        if any(not math.isfinite(value) for value in couplings.values()):
            raise ValueError("hysteresis coverage couplings must be finite")
        object.__setattr__(self, "relaxation_time_s", float(self.relaxation_time_s))
        object.__setattr__(self, "initial_value", float(self.initial_value))
        object.__setattr__(self, "potential_midpoint_v", float(self.potential_midpoint_v))
        object.__setattr__(self, "potential_scale_v", float(self.potential_scale_v))
        object.__setattr__(self, "coverage_couplings", MappingProxyType(couplings))


@dataclass(frozen=True, slots=True)
class SurfaceDynamicsState:
    """Canonical dynamic-surface state.

    Adsorbates are integrated as per-area inventories instead of raw coverages. This
    avoids a singular coverage ODE when a phase fraction starts at zero. The model's
    :meth:`SurfaceDynamicsModel.phase_coverages` method exposes ``theta[phase, species]``.
    """

    phase_fractions: jax.Array
    adsorbate_inventories: jax.Array
    released_adsorbates: jax.Array
    trapped_adsorbates: jax.Array
    hysteresis: jax.Array

    def __post_init__(self) -> None:
        object.__setattr__(self, "phase_fractions", jnp.asarray(self.phase_fractions))
        object.__setattr__(self, "adsorbate_inventories", jnp.asarray(self.adsorbate_inventories))
        object.__setattr__(self, "released_adsorbates", jnp.asarray(self.released_adsorbates))
        object.__setattr__(self, "trapped_adsorbates", jnp.asarray(self.trapped_adsorbates))
        object.__setattr__(self, "hysteresis", jnp.asarray(self.hysteresis).reshape(()))


@dataclass(frozen=True, slots=True)
class SurfaceDynamicsDiagnostics:
    """Numerical and physical diagnostics for one dynamic-surface state."""

    phase_simplex_error: jax.Array
    phase_rhs_sum: jax.Array
    minimum_phase_fraction: jax.Array
    minimum_coverage: jax.Array
    maximum_site_occupancy: jax.Array
    site_capacity_excess: jax.Array
    hysteresis: jax.Array
    hysteresis_equilibrium: jax.Array
    hysteresis_bound_violation: jax.Array
    accounted_adsorbates: jax.Array


@dataclass(frozen=True, slots=True)
class SurfaceTrajectory:
    """Fixed-step trajectory returned by :meth:`SurfaceDynamicsModel.simulate`."""

    times_s: jax.Array
    potentials_v: jax.Array
    phase_fractions: jax.Array
    phase_coverages: jax.Array
    released_adsorbates: jax.Array
    trapped_adsorbates: jax.Array
    hysteresis: jax.Array


class SurfaceDynamicsModel:
    """Dynamic surface phases with explicit adsorbate conservation paths.

    The packed component state is ordered as phase fractions, phase adsorbate
    inventories, released inventory, trapped inventory, and the scalar hysteresis
    variable. Core rate and bookkeeping operations are JAX compatible.
    """

    state_input_scope: StateInputScope = "local"

    def __init__(
        self,
        phases: Sequence[SurfacePhaseDef],
        transitions: Sequence[SurfaceTransitionDef],
        adsorbates: Sequence[str],
        *,
        temperature_k: float,
        hysteresis: HysteresisDef | None = None,
        potential_control_name: str = "potential",
        ph_control_name: str = "ph",
    ) -> None:
        self.phases = tuple(phases)
        self.transitions = tuple(transitions)
        self.adsorbates = tuple(str(name).strip() for name in adsorbates)
        self.temperature_k = float(temperature_k)
        self.hysteresis_def = HysteresisDef() if hysteresis is None else hysteresis
        self.potential_control_name = str(potential_control_name)
        self.ph_control_name = str(ph_control_name)
        self.local_slice_start: int = 0
        self.external_coverage_indices: Mapping[str, int] = MappingProxyType({})
        self.external_ph_resolver: (
            Callable[[jax.Array, jax.Array, RuntimeParameters, RuntimeControls], jax.Array] | None
        ) = None
        self.external_potential_index: int | None = None
        if not self.phases:
            raise ValueError("SurfaceDynamicsModel requires at least one phase")
        if not math.isfinite(self.temperature_k) or self.temperature_k <= 0.0:
            raise ValueError("temperature_k must be finite and > 0")
        phase_names = tuple(phase.name for phase in self.phases)
        if len(set(phase_names)) != len(phase_names):
            raise ValueError(f"duplicate dynamic surface phase names: {phase_names}")
        if any(not name for name in self.adsorbates) or len(set(self.adsorbates)) != len(
            self.adsorbates
        ):
            raise ValueError("adsorbate names must be non-empty and unique")
        self._phase_indices = {name: index for index, name in enumerate(phase_names)}
        self._adsorbate_indices = {name: index for index, name in enumerate(self.adsorbates)}
        transition_names: set[str] = set()
        for transition in self.transitions:
            if transition.name in transition_names:
                raise ValueError(f"duplicate surface transition name {transition.name!r}")
            transition_names.add(transition.name)
            if transition.from_phase not in self._phase_indices:
                raise ValueError(f"unknown transition source phase {transition.from_phase!r}")
            if transition.to_phase not in self._phase_indices:
                raise ValueError(f"unknown transition destination phase {transition.to_phase!r}")
            unknown_adsorbates = set(transition.coverage_couplings_ev) - set(self.adsorbates)
            if unknown_adsorbates:
                raise ValueError(
                    f"transition {transition.name!r} has unknown coverage couplings: "
                    f"{sorted(unknown_adsorbates)}"
                )
            unknown_destinations = set(transition.adsorbate_transfer.redistribution_weights) - set(
                self._phase_indices
            )
            if unknown_destinations:
                raise ValueError(
                    f"transition {transition.name!r} redistributes to unknown phases: "
                    f"{sorted(unknown_destinations)}"
                )
        unknown_hysteresis = set(self.hysteresis_def.coverage_couplings) - set(self.adsorbates)
        if unknown_hysteresis:
            raise ValueError(f"unknown hysteresis coverage couplings: {sorted(unknown_hysteresis)}")
        initial = jnp.asarray([phase.initial_fraction for phase in self.phases], dtype=float)
        initial_sum = float(jnp.sum(initial))
        if initial_sum <= 0.0:
            raise ValueError("surface phase initial fractions must sum to a positive value")
        self._initial_fractions = initial / initial_sum
        self._site_densities = jnp.asarray(
            [phase.site_density for phase in self.phases], dtype=float
        )

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    @property
    def n_adsorbates(self) -> int:
        return len(self.adsorbates)

    @property
    def state_size(self) -> int:
        return self.n_phases + self.n_phases * self.n_adsorbates + 2 * self.n_adsorbates + 1

    @property
    def phase_names(self) -> tuple[str, ...]:
        return tuple(phase.name for phase in self.phases)

    @property
    def site_densities(self) -> jax.Array:
        return self._site_densities

    def initial_state(
        self,
        phase_coverages: Mapping[str, Mapping[str, float]] | jax.Array | None = None,
    ) -> SurfaceDynamicsState:
        """Build the normalized initial state from optional per-phase coverages."""
        if phase_coverages is None:
            theta = jnp.zeros((self.n_phases, self.n_adsorbates), dtype=float)
        elif isinstance(phase_coverages, Mapping):
            theta = jnp.asarray(
                [
                    [
                        float(phase_coverages.get(phase.name, {}).get(species, 0.0))
                        for species in self.adsorbates
                    ]
                    for phase in self.phases
                ],
                dtype=float,
            )
        else:
            theta = jnp.asarray(phase_coverages, dtype=float)
        if theta.shape != (self.n_phases, self.n_adsorbates):
            raise ValueError(
                "phase_coverages must have shape "
                f"({self.n_phases}, {self.n_adsorbates}), got {theta.shape}"
            )
        if bool(jnp.any(theta < 0.0)) or bool(jnp.any(jnp.sum(theta, axis=1) > 1.0)):
            raise ValueError("initial per-phase coverages must be non-negative and sum to <= 1")
        capacity = self._initial_fractions[:, None] * self._site_densities[:, None]
        inventory = capacity * theta
        zeros = jnp.zeros(self.n_adsorbates, dtype=float)
        return SurfaceDynamicsState(
            phase_fractions=self._initial_fractions,
            adsorbate_inventories=inventory,
            released_adsorbates=zeros,
            trapped_adsorbates=zeros,
            hysteresis=jnp.asarray(self.hysteresis_def.initial_value),
        )

    def pack_state(self, state: SurfaceDynamicsState) -> jax.Array:
        """Pack a structured state for the coupled runtime graph."""
        self._validate_state_shapes(state)
        return jnp.concatenate(
            [
                state.phase_fractions,
                state.adsorbate_inventories.reshape(-1),
                state.released_adsorbates,
                state.trapped_adsorbates,
                state.hysteresis.reshape(1),
            ]
        )

    def unpack_state(self, packed: jax.Array) -> SurfaceDynamicsState:
        """Unpack the leading component-local block from a packed state vector.

        The public packed-state API historically accepted vectors with trailing data;
        only the leading ``state_size`` entries belong to this model. Runtime-graph
        local dispatch still supplies an exact owner-local block.
        """
        values = jnp.asarray(packed)
        if values.ndim != 1:
            raise ValueError(
                "surface dynamics packed state must be one-dimensional; "
                f"got shape {values.shape}"
            )
        if values.size < self.state_size:
            raise ValueError(
                "surface dynamics packed state is undersized; "
                f"got size {values.size}, expected at least {self.state_size}"
            )
        values = values[: self.state_size]
        phase_end = self.n_phases
        inventory_end = phase_end + self.n_phases * self.n_adsorbates
        released_end = inventory_end + self.n_adsorbates
        trapped_end = released_end + self.n_adsorbates
        return SurfaceDynamicsState(
            phase_fractions=values[:phase_end],
            adsorbate_inventories=values[phase_end:inventory_end].reshape(
                self.n_phases, self.n_adsorbates
            ),
            released_adsorbates=values[inventory_end:released_end],
            trapped_adsorbates=values[released_end:trapped_end],
            hysteresis=values[trapped_end],
        )

    def _validate_state_shapes(self, state: SurfaceDynamicsState) -> None:
        expected_inventory = (self.n_phases, self.n_adsorbates)
        if state.phase_fractions.shape != (self.n_phases,):
            raise ValueError("phase_fractions shape does not match the model")
        if state.adsorbate_inventories.shape != expected_inventory:
            raise ValueError("adsorbate_inventories shape does not match the model")
        if state.released_adsorbates.shape != (self.n_adsorbates,):
            raise ValueError("released_adsorbates shape does not match the model")
        if state.trapped_adsorbates.shape != (self.n_adsorbates,):
            raise ValueError("trapped_adsorbates shape does not match the model")

    def phase_coverages(self, state: SurfaceDynamicsState) -> jax.Array:
        """Return ``theta[phase, adsorbate]`` from conserved inventories."""
        capacity = state.phase_fractions[:, None] * self._site_densities[:, None]
        return jnp.where(capacity > 0.0, state.adsorbate_inventories / capacity, 0.0)

    def averaged_coverages(self, state: SurfaceDynamicsState) -> jax.Array:
        """Return site-density and phase-fraction weighted adsorbate coverages."""
        active_capacity = jnp.sum(state.phase_fractions * self._site_densities)
        return jnp.sum(state.adsorbate_inventories, axis=0) / jnp.maximum(
            active_capacity, jnp.finfo(float).tiny
        )

    def _coverage_mapping(self, state: SurfaceDynamicsState) -> dict[str, jax.Array]:
        averaged = self.averaged_coverages(state)
        return {name: averaged[index] for index, name in enumerate(self.adsorbates)}

    def hysteresis_equilibrium(
        self,
        state: SurfaceDynamicsState,
        *,
        potential_v: float | jax.Array,
    ) -> jax.Array:
        """Return the bounded logistic equilibrium target ``h_eq(U, theta)``."""
        definition = self.hysteresis_def
        argument = (potential_v - definition.potential_midpoint_v) / definition.potential_scale_v
        coverages = self._coverage_mapping(state)
        for species, coefficient in definition.coverage_couplings.items():
            argument = argument + coefficient * coverages[species]
        return jax.nn.sigmoid(argument)

    def equilibrium_fractions(
        self,
        *,
        potential_v: float | jax.Array = 0.0,
        ph: float | jax.Array = 0.0,
        coverages: Mapping[str, float | jax.Array] | None = None,
    ) -> jax.Array:
        """Solve the stationary phase distribution for fixed environmental values.

        Coverage-dependent transition energies are evaluated at the explicitly supplied
        aggregate coverages. The resulting linear generator is solved with its last
        equation replaced by the simplex normalization constraint.
        """
        coverage_map = {} if coverages is None else coverages
        generator = jnp.zeros((self.n_phases, self.n_phases), dtype=float)
        for transition in self.transitions:
            source = self._phase_indices[transition.from_phase]
            destination = self._phase_indices[transition.to_phase]
            forward_rate, reverse_rate = transition.rate_constants(
                temperature_k=self.temperature_k,
                potential_v=potential_v,
                ph=ph,
                coverages=coverage_map,
            )
            generator = generator.at[source, destination].add(forward_rate)
            generator = generator.at[destination, source].add(reverse_rate)
        generator = generator - jnp.diag(jnp.sum(generator, axis=1))
        system = generator.T.at[-1, :].set(jnp.ones(self.n_phases))
        right_hand_side = jnp.zeros(self.n_phases).at[-1].set(1.0)
        return cast(jax.Array, jnp.linalg.solve(system, right_hand_side))

    def phase_fraction_rhs(
        self,
        state: SurfaceDynamicsState,
        *,
        potential_v: float | jax.Array = 0.0,
        ph: float | jax.Array = 0.0,
    ) -> jax.Array:
        """Return the conservative phase-fraction master equation."""
        net = jnp.zeros(self.n_phases, dtype=state.phase_fractions.dtype)
        coverage_map = self._coverage_mapping(state)
        for transition in self.transitions:
            source = self._phase_indices[transition.from_phase]
            destination = self._phase_indices[transition.to_phase]
            forward_rate, reverse_rate = transition.rate_constants(
                temperature_k=self.temperature_k,
                potential_v=potential_v,
                ph=ph,
                coverages=coverage_map,
            )
            forward_flux = forward_rate * state.phase_fractions[source]
            reverse_flux = reverse_rate * state.phase_fractions[destination]
            signed_flux = forward_flux - reverse_flux
            net = net.at[source].add(-signed_flux)
            net = net.at[destination].add(signed_flux)
        return net

    def _apply_transfer(
        self,
        inventory_rhs: jax.Array,
        released_rhs: jax.Array,
        trapped_rhs: jax.Array,
        state: SurfaceDynamicsState,
        *,
        source: int,
        destination: int,
        phase_flux: jax.Array,
        transition: SurfaceTransitionDef,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        theta_source = self.phase_coverages(state)[source]
        moved = phase_flux * self._site_densities[source] * theta_source
        inventory_rhs = inventory_rhs.at[source].add(-moved)
        rule = transition.adsorbate_transfer
        if rule.mode == "retain":
            inventory_rhs = inventory_rhs.at[destination].add(moved)
        elif rule.mode == "desorb":
            released_rhs = released_rhs + moved
        elif rule.mode == "trap":
            trapped_rhs = trapped_rhs + moved
        else:
            for phase_name, weight in rule.redistribution_weights.items():
                inventory_rhs = inventory_rhs.at[self._phase_indices[phase_name]].add(
                    weight * moved
                )
        return inventory_rhs, released_rhs, trapped_rhs

    def derivatives(
        self,
        state: SurfaceDynamicsState,
        *,
        potential_v: float | jax.Array = 0.0,
        ph: float | jax.Array = 0.0,
        reaction_coverage_rates: jax.Array | None = None,
        external_coverages: Mapping[str, jax.Array] | None = None,
        transition_barrier_shifts_ev: jax.Array | None = None,
        transition_prefactor_scales: jax.Array | None = None,
    ) -> SurfaceDynamicsState:
        """Return all state derivatives with explicit adsorbate bookkeeping.

        ``reaction_coverage_rates`` has shape ``(n_phases, n_adsorbates)`` and is
        interpreted as a local ``d theta / dt`` before phase conversion. Conversion
        transfers are applied to inventories, so retain/redistribute conserve active
        adsorbates and desorb/trap increase their respective accounting pools.
        """
        self._validate_state_shapes(state)
        coverage_rates = (
            jnp.zeros((self.n_phases, self.n_adsorbates), dtype=float)
            if reaction_coverage_rates is None
            else jnp.asarray(reaction_coverage_rates)
        )
        if coverage_rates.shape != (self.n_phases, self.n_adsorbates):
            raise ValueError("reaction_coverage_rates shape does not match the model")
        phase_rhs = jnp.zeros(self.n_phases, dtype=state.phase_fractions.dtype)
        inventory_rhs = (
            state.phase_fractions[:, None] * self._site_densities[:, None] * coverage_rates
        )
        released_rhs = jnp.zeros(self.n_adsorbates, dtype=inventory_rhs.dtype)
        trapped_rhs = jnp.zeros(self.n_adsorbates, dtype=inventory_rhs.dtype)
        coverage_map = self._coverage_mapping(state)
        if external_coverages:
            coverage_map.update(external_coverages)
        for trans_idx, transition in enumerate(self.transitions):
            source = self._phase_indices[transition.from_phase]
            destination = self._phase_indices[transition.to_phase]
            barrier_shift = (
                0.0
                if transition_barrier_shifts_ev is None
                else transition_barrier_shifts_ev[trans_idx]
            )
            scale = (
                1.0
                if transition_prefactor_scales is None
                else transition_prefactor_scales[trans_idx]
            )
            forward_rate, reverse_rate = transition.rate_constants(
                temperature_k=self.temperature_k,
                potential_v=potential_v,
                ph=ph,
                coverages=coverage_map,
                barrier_shift_ev=barrier_shift,
            )
            forward_rate = forward_rate * scale
            reverse_rate = reverse_rate * scale
            forward_flux = forward_rate * state.phase_fractions[source]
            reverse_flux = reverse_rate * state.phase_fractions[destination]
            phase_rhs = phase_rhs.at[source].add(-forward_flux + reverse_flux)
            phase_rhs = phase_rhs.at[destination].add(forward_flux - reverse_flux)
            inventory_rhs, released_rhs, trapped_rhs = self._apply_transfer(
                inventory_rhs,
                released_rhs,
                trapped_rhs,
                state,
                source=source,
                destination=destination,
                phase_flux=forward_flux,
                transition=transition,
            )
            if transition.reversible:
                inventory_rhs, released_rhs, trapped_rhs = self._apply_transfer(
                    inventory_rhs,
                    released_rhs,
                    trapped_rhs,
                    state,
                    source=destination,
                    destination=source,
                    phase_flux=reverse_flux,
                    transition=transition,
                )
        h_eq = self.hysteresis_equilibrium(state, potential_v=potential_v)
        h_rhs = (h_eq - state.hysteresis) / self.hysteresis_def.relaxation_time_s
        return SurfaceDynamicsState(
            phase_fractions=phase_rhs,
            adsorbate_inventories=inventory_rhs,
            released_adsorbates=released_rhs,
            trapped_adsorbates=trapped_rhs,
            hysteresis=h_rhs,
        )

    def weighted_total_rates(
        self,
        per_phase_rates: jax.Array,
        phase_fractions: jax.Array | SurfaceDynamicsState,
    ) -> jax.Array:
        """Return ``sum_m phi_m * Gamma_m * r_m`` without renormalization."""
        rates = jnp.asarray(per_phase_rates)
        fractions = (
            phase_fractions.phase_fractions
            if isinstance(phase_fractions, SurfaceDynamicsState)
            else jnp.asarray(phase_fractions)
        )
        if rates.shape[0] != self.n_phases:
            raise ValueError("per_phase_rates leading dimension must equal n_phases")
        weights = fractions * self._site_densities
        return jnp.tensordot(weights, rates, axes=((0,), (0,)))

    def diagnostics(
        self,
        state: SurfaceDynamicsState,
        *,
        potential_v: float | jax.Array = 0.0,
        ph: float | jax.Array = 0.0,
    ) -> SurfaceDynamicsDiagnostics:
        """Return simplex, capacity, hysteresis, and adsorbate-accounting diagnostics."""
        theta = self.phase_coverages(state)
        occupancies = jnp.sum(theta, axis=1)
        h_eq = self.hysteresis_equilibrium(state, potential_v=potential_v)
        h_violation = jnp.maximum(-state.hysteresis, 0.0) + jnp.maximum(state.hysteresis - 1.0, 0.0)
        accounted = (
            jnp.sum(state.adsorbate_inventories, axis=0)
            + state.released_adsorbates
            + state.trapped_adsorbates
        )
        return SurfaceDynamicsDiagnostics(
            phase_simplex_error=jnp.abs(jnp.sum(state.phase_fractions) - 1.0),
            phase_rhs_sum=jnp.sum(self.phase_fraction_rhs(state, potential_v=potential_v, ph=ph)),
            minimum_phase_fraction=jnp.min(state.phase_fractions),
            minimum_coverage=jnp.min(theta) if self.n_adsorbates else jnp.asarray(0.0),
            maximum_site_occupancy=(
                jnp.max(occupancies) if self.n_adsorbates else jnp.asarray(0.0)
            ),
            site_capacity_excess=(
                jnp.max(jnp.maximum(occupancies - 1.0, 0.0))
                if self.n_adsorbates
                else jnp.asarray(0.0)
            ),
            hysteresis=state.hysteresis,
            hysteresis_equilibrium=h_eq,
            hysteresis_bound_violation=h_violation,
            accounted_adsorbates=accounted,
        )

    def _packed_derivative(
        self,
        packed: jax.Array,
        *,
        potential_v: float | jax.Array,
        ph: float | jax.Array,
        reaction_coverage_rates: jax.Array | None = None,
        external_coverages: Mapping[str, jax.Array] | None = None,
        transition_barrier_shifts_ev: jax.Array | None = None,
        transition_prefactor_scales: jax.Array | None = None,
    ) -> jax.Array:
        return self.pack_state(
            self.derivatives(
                self.unpack_state(packed),
                potential_v=potential_v,
                ph=ph,
                reaction_coverage_rates=reaction_coverage_rates,
                external_coverages=external_coverages,
                transition_barrier_shifts_ev=transition_barrier_shifts_ev,
                transition_prefactor_scales=transition_prefactor_scales,
            )
        )

    def _state_is_physical(self, packed: jax.Array, *, tolerance: float = 1.0e-8) -> bool:
        """Return whether a concrete helper state satisfies its physical bounds."""
        state = self.unpack_state(packed)
        dtype_tolerance = 32.0 * float(jnp.finfo(state.phase_fractions.dtype).eps)
        simplex_tolerance = max(tolerance, dtype_tolerance)
        arrays = (
            state.phase_fractions,
            state.adsorbate_inventories,
            state.released_adsorbates,
            state.trapped_adsorbates,
            state.hysteresis,
        )
        if any(not bool(jnp.all(jnp.isfinite(values))) for values in arrays):
            return False
        if bool(jnp.any(state.phase_fractions < -tolerance)):
            return False
        if abs(float(jnp.sum(state.phase_fractions)) - 1.0) > simplex_tolerance:
            return False
        if bool(jnp.any(state.adsorbate_inventories < -tolerance)):
            return False
        if bool(jnp.any(state.released_adsorbates < -tolerance)):
            return False
        if bool(jnp.any(state.trapped_adsorbates < -tolerance)):
            return False
        if not -tolerance <= float(state.hysteresis) <= 1.0 + tolerance:
            return False
        if self.n_adsorbates:
            capacity = state.phase_fractions * self._site_densities
            occupied = jnp.sum(state.adsorbate_inventories, axis=1)
            scale = jnp.maximum(1.0, jnp.abs(capacity))
            if bool(jnp.any(occupied > capacity + tolerance * scale)):
                return False
        return True

    def _rk4_trial_step(
        self,
        packed: jax.Array,
        *,
        dt: jax.Array,
        potential_start: jax.Array,
        potential_end: jax.Array,
        ph_start: jax.Array,
        ph_end: jax.Array,
        reaction_coverage_rates: jax.Array | None,
    ) -> jax.Array | None:
        """Return one RK4 trial, or ``None`` if a stage leaves physical bounds."""
        potential_mid = 0.5 * (potential_start + potential_end)
        ph_mid = 0.5 * (ph_start + ph_end)
        k1 = self._packed_derivative(
            packed,
            potential_v=potential_start,
            ph=ph_start,
            reaction_coverage_rates=reaction_coverage_rates,
        )
        stage2 = packed + 0.5 * dt * k1
        if not self._state_is_physical(stage2):
            return None
        k2 = self._packed_derivative(
            stage2,
            potential_v=potential_mid,
            ph=ph_mid,
            reaction_coverage_rates=reaction_coverage_rates,
        )
        stage3 = packed + 0.5 * dt * k2
        if not self._state_is_physical(stage3):
            return None
        k3 = self._packed_derivative(
            stage3,
            potential_v=potential_mid,
            ph=ph_mid,
            reaction_coverage_rates=reaction_coverage_rates,
        )
        stage4 = packed + dt * k3
        if not self._state_is_physical(stage4):
            return None
        k4 = self._packed_derivative(
            stage4,
            potential_v=potential_end,
            ph=ph_end,
            reaction_coverage_rates=reaction_coverage_rates,
        )
        trial = packed + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        return trial if self._state_is_physical(trial) else None

    def simulate(
        self,
        times_s: jax.Array,
        potentials_v: jax.Array,
        *,
        ph: float | jax.Array = 0.0,
        initial_state: SurfaceDynamicsState | None = None,
        reaction_coverage_rates: jax.Array | None = None,
    ) -> SurfaceTrajectory:
        """Integrate a sampled potential protocol with bounded adaptive RK4 steps.

        Protocol samples are linearly interpolated inside each output interval. Trial
        steps that leave the phase simplex, adsorbate capacities, or hysteresis bounds
        are rejected and retried with uniform subdivisions. This helper is intended for
        focused dynamic-surface studies; the Phase 1 segmented coupled runner remains
        the canonical integration path for full studies.
        """
        times = jnp.asarray(times_s)
        potentials = jnp.asarray(potentials_v)
        if times.ndim != 1 or potentials.shape != times.shape or times.size < 2:
            raise ValueError("times_s and potentials_v must be equal one-dimensional arrays")
        if bool(jnp.any(jnp.diff(times) <= 0.0)):
            raise ValueError("times_s must be strictly increasing")
        ph_values = jnp.broadcast_to(jnp.asarray(ph), times.shape)
        packed = self.pack_state(self.initial_state() if initial_state is None else initial_state)
        if not self._state_is_physical(packed):
            raise ValueError("initial_state violates dynamic-surface physical bounds")
        packed_states = [packed]
        max_subdivision_levels = 12
        for index in range(int(times.size) - 1):
            interval = times[index + 1] - times[index]
            accepted: jax.Array | None = None
            for level in range(max_subdivision_levels + 1):
                substeps = 1 << level
                dt = interval / substeps
                trial = packed
                valid = True
                for substep in range(substeps):
                    start_fraction = substep / substeps
                    end_fraction = (substep + 1) / substeps
                    potential_start = potentials[index] + start_fraction * (
                        potentials[index + 1] - potentials[index]
                    )
                    potential_end = potentials[index] + end_fraction * (
                        potentials[index + 1] - potentials[index]
                    )
                    ph_start = ph_values[index] + start_fraction * (
                        ph_values[index + 1] - ph_values[index]
                    )
                    ph_end = ph_values[index] + end_fraction * (
                        ph_values[index + 1] - ph_values[index]
                    )
                    next_trial = self._rk4_trial_step(
                        trial,
                        dt=dt,
                        potential_start=potential_start,
                        potential_end=potential_end,
                        ph_start=ph_start,
                        ph_end=ph_end,
                        reaction_coverage_rates=reaction_coverage_rates,
                    )
                    if next_trial is None:
                        valid = False
                        break
                    trial = next_trial
                if valid:
                    accepted = trial
                    break
            if accepted is None:
                raise ValueError(
                    "dynamic-surface integration could not preserve physical bounds; "
                    "refine times_s or reduce imposed reaction rates"
                )
            packed = accepted
            packed_states.append(packed)
        states = [self.unpack_state(value) for value in packed_states]
        return SurfaceTrajectory(
            times_s=times,
            potentials_v=potentials,
            phase_fractions=jnp.stack([state.phase_fractions for state in states]),
            phase_coverages=jnp.stack([self.phase_coverages(state) for state in states]),
            released_adsorbates=jnp.stack([state.released_adsorbates for state in states]),
            trapped_adsorbates=jnp.stack([state.trapped_adsorbates for state in states]),
            hysteresis=jnp.stack([state.hysteresis for state in states]),
        )

    # PhysicsComponent bridge -------------------------------------------------

    def state_spec(self) -> StateSpec:
        return StateSpec(
            name="surface_dynamics",
            size=self.state_size,
            unit="mixed",
            owner="surface_dynamics",
        )

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array:
        del problem, context
        return self.pack_state(self.initial_state())

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        if self.external_potential_index is not None and self.state_input_scope == "global":
            potential: Any = global_state[self.external_potential_index]
        else:
            potential = (
                controls.value(self.potential_control_name, time)
                if self.potential_control_name in controls.protocols
                else parameters.get("potential_v", 0.0)
            )
        if self.ph_control_name in controls.protocols:
            ph: Any = controls.value(self.ph_control_name, time)
        elif self.external_ph_resolver is not None and self.state_input_scope == "global":
            ph = self.external_ph_resolver(global_state, time, parameters, controls)
        else:
            ph = parameters.get("ph", 0.0)
        rates = parameters.get("surface_reaction_coverage_rates")
        barrier_shifts = parameters.get("surface_transition_barrier_shifts_ev")
        prefactor_scales = parameters.get("surface_transition_prefactor_scales")
        local_state = (
            global_state
            if self.state_input_scope == "local"
            else global_state[self.local_slice_start : self.local_slice_start + self.state_size]
        )
        ext_covs = (
            {name: global_state[idx] for name, idx in self.external_coverage_indices.items()}
            if self.state_input_scope == "global" and self.external_coverage_indices
            else None
        )
        return self._packed_derivative(
            local_state,
            potential_v=jnp.asarray(potential),
            ph=jnp.asarray(ph),
            reaction_coverage_rates=None if rates is None else jnp.asarray(rates),
            external_coverages=ext_covs,
            transition_barrier_shifts_ev=(
                None if barrier_shifts is None else jnp.asarray(barrier_shifts)
            ),
            transition_prefactor_scales=(
                None if prefactor_scales is None else jnp.asarray(prefactor_scales)
            ),
        )

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
    ) -> Mapping[str, jax.Array]:
        del time, parameters
        local_state = (
            global_state
            if self.state_input_scope == "local"
            else global_state[self.local_slice_start : self.local_slice_start + self.state_size]
        )
        state = self.unpack_state(local_state)
        theta = self.phase_coverages(state)
        values: dict[str, jax.Array] = {"hysteresis": state.hysteresis}
        for phase_index, phase in enumerate(self.phases):
            values[f"phase_fraction.{phase.name}"] = state.phase_fractions[phase_index]
            for adsorbate_index, adsorbate in enumerate(self.adsorbates):
                values[f"coverage.{phase.name}.{adsorbate}"] = theta[phase_index, adsorbate_index]
        for index, adsorbate in enumerate(self.adsorbates):
            values[f"released.{adsorbate}"] = state.released_adsorbates[index]
            values[f"trapped.{adsorbate}"] = state.trapped_adsorbates[index]
        return values

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]:
        local_state = (
            global_state
            if self.state_input_scope == "local"
            else global_state[self.local_slice_start : self.local_slice_start + self.state_size]
        )
        state = self.unpack_state(local_state)
        diagnostics = self.diagnostics(state)
        return {
            "phase_simplex_error": diagnostics.phase_simplex_error,
            "site_capacity_excess": diagnostics.site_capacity_excess,
            "hysteresis_bound_violation": diagnostics.hysteresis_bound_violation,
            "finite": jnp.asarray(
                jnp.all(jnp.isfinite(jnp.asarray(local_state)[: self.state_size])), dtype=float
            ),
        }


__all__ = [
    "HysteresisDef",
    "SurfaceDynamicsDiagnostics",
    "SurfaceDynamicsModel",
    "SurfaceDynamicsState",
    "SurfaceTrajectory",
]
