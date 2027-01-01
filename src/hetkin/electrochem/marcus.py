"""Marcus electron-transfer activation barriers."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from hetkin.core.electrochem_kinetics import (
    marcus_hush_chidsey_barrier_ev,
    marcus_hush_chidsey_log_rate_factor,
)

from .barriers import ElectrochemicalState


def marcus_activation_barrier(
    reaction_free_energy_ev: float | jax.Array,
    reorganization_energy_ev: float | jax.Array,
) -> jax.Array:
    """Return ``Delta G^‡ = (lambda + Delta G)^2 / (4 lambda)`` in eV.

    The expression is left unclipped so it retains the Marcus inverted region:
    the barrier is minimal at ``Delta G = -lambda`` and rises again for more
    exergonic reactions.
    """

    delta_g = jnp.asarray(reaction_free_energy_ev, dtype=float)
    reorganization = jnp.asarray(reorganization_energy_ev, dtype=float)
    if not isinstance(reorganization, jax.core.Tracer) and bool(jnp.any(reorganization <= 0.0)):
        raise ValueError("reorganization_energy_ev must be positive")
    return jnp.square(reorganization + delta_g) / (4.0 * reorganization)


@dataclass(frozen=True, slots=True)
class MarcusBarrierProvider:
    """Potential-, pH-, and coverage-dependent Marcus barrier provider.

    ``reaction_free_energy_at_equilibrium_ev`` is the reaction free energy at
    zero overpotential and ``reference_ph``. Positive ``electron_count`` means
    the forward reaction consumes electrons, giving the CHE-compatible shift
    ``Delta G = Delta G_eq + n * eta``. Additional pH and coverage terms are
    explicit rather than hidden in a reference-scale conversion.
    """

    reorganization_energy_ev: float
    reaction_free_energy_at_equilibrium_ev: float = 0.0
    electron_count: int = 1
    reference_ph: float = 0.0
    ph_coefficient_ev_per_ph: float = 0.0
    coverage_coefficients_ev: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.reorganization_energy_ev <= 0.0:
            raise ValueError("reorganization_energy_ev must be positive")
        if self.electron_count < 0:
            raise ValueError("electron_count must be non-negative")

    def reaction_free_energy_ev(self, state: ElectrochemicalState) -> jax.Array:
        delta_g = jnp.asarray(self.reaction_free_energy_at_equilibrium_ev, dtype=float)
        delta_g = delta_g + self.electron_count * state.overpotential_v
        delta_g = delta_g + self.ph_coefficient_ev_per_ph * (
            jnp.asarray(state.ph, dtype=float) - self.reference_ph
        )
        if self.coverage_coefficients_ev:
            coverages = state.coverages or {}
            for species, coefficient in self.coverage_coefficients_ev.items():
                delta_g = delta_g + float(coefficient) * jnp.asarray(
                    coverages.get(species, 0.0), dtype=float
                )
        return delta_g

    def forward_barrier_ev(self, state: ElectrochemicalState) -> jax.Array:
        return marcus_activation_barrier(
            self.reaction_free_energy_ev(state),
            self.reorganization_energy_ev,
        )


@dataclass(frozen=True, slots=True)
class MarcusHushChidseyBarrierProvider(MarcusBarrierProvider):
    """Metal-electrode Fermi-Dirac-weighted Marcus-Hush-Chidsey barrier provider."""

    def forward_barrier_ev(self, state: ElectrochemicalState) -> jax.Array:
        return marcus_hush_chidsey_barrier_ev(
            self.reaction_free_energy_ev(state),
            self.reorganization_energy_ev,
            state.temperature_k,
        )

    def log_rate_factor(self, state: ElectrochemicalState) -> jax.Array:
        return marcus_hush_chidsey_log_rate_factor(
            self.reaction_free_energy_ev(state),
            self.reorganization_energy_ev,
            state.temperature_k,
        )


__all__ = [
    "MarcusBarrierProvider",
    "MarcusHushChidseyBarrierProvider",
    "marcus_activation_barrier",
    "marcus_hush_chidsey_barrier_ev",
    "marcus_hush_chidsey_log_rate_factor",
]
