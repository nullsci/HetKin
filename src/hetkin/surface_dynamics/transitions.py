"""Thermodynamically consistent surface phase transition definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

import jax
import jax.numpy as jnp

from hetkin.core.units import K_B_EV

from .adsorbate_transfer import AdsorbateTransferRule

_BOLTZMANN_EV_PER_K = K_B_EV


@dataclass(frozen=True, slots=True)
class SurfaceTransitionDef:
    """A directed phase transition with optional reversible semantics.

    Environmental couplings shift the transition free energy ``delta_g``. The
    activation barriers use a symmetric Butler-Volmer-like partition,
    ``G_f = barrier + alpha * delta_g`` and
    ``G_r = barrier - (1 - alpha) * delta_g``. Consequently a reversible transition
    satisfies ``k_f / k_r = exp(-delta_g / (k_B T))`` exactly.
    """

    name: str
    from_phase: str
    to_phase: str
    prefactor: float
    barrier_ev: float
    adsorbate_transfer: AdsorbateTransferRule
    reversible: bool = False
    reaction_energy_ev: float = 0.0
    potential_coupling_ev_per_v: float = 0.0
    ph_coupling_ev: float = 0.0
    coverage_couplings_ev: Mapping[str, float] = field(default_factory=dict)
    transfer_coefficient: float = 0.5
    reference_potential_v: float = 0.0
    reference_ph: float = 0.0

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        from_phase = str(self.from_phase).strip()
        to_phase = str(self.to_phase).strip()
        if not name or not from_phase or not to_phase:
            raise ValueError("transition name and phase names must be non-empty")
        if from_phase == to_phase:
            raise ValueError(f"surface transition {name!r} must connect different phases")
        finite_values = {
            "prefactor": self.prefactor,
            "barrier_ev": self.barrier_ev,
            "reaction_energy_ev": self.reaction_energy_ev,
            "potential_coupling_ev_per_v": self.potential_coupling_ev_per_v,
            "ph_coupling_ev": self.ph_coupling_ev,
            "transfer_coefficient": self.transfer_coefficient,
            "reference_potential_v": self.reference_potential_v,
            "reference_ph": self.reference_ph,
        }
        if any(not math.isfinite(float(value)) for value in finite_values.values()):
            raise ValueError(f"surface transition {name!r} parameters must be finite")
        if float(self.prefactor) <= 0.0:
            raise ValueError(f"surface transition {name!r} prefactor must be > 0")
        if not 0.0 <= float(self.transfer_coefficient) <= 1.0:
            raise ValueError("transfer_coefficient must lie in [0, 1]")
        couplings = {
            str(key).strip(): float(value) for key, value in self.coverage_couplings_ev.items()
        }
        if any(not key for key in couplings):
            raise ValueError("coverage coupling names must be non-empty")
        if any(not math.isfinite(value) for value in couplings.values()):
            raise ValueError("coverage couplings must be finite")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "from_phase", from_phase)
        object.__setattr__(self, "to_phase", to_phase)
        object.__setattr__(self, "prefactor", float(self.prefactor))
        object.__setattr__(self, "barrier_ev", float(self.barrier_ev))
        object.__setattr__(self, "reaction_energy_ev", float(self.reaction_energy_ev))
        object.__setattr__(
            self, "potential_coupling_ev_per_v", float(self.potential_coupling_ev_per_v)
        )
        object.__setattr__(self, "ph_coupling_ev", float(self.ph_coupling_ev))
        object.__setattr__(self, "transfer_coefficient", float(self.transfer_coefficient))
        object.__setattr__(self, "reference_potential_v", float(self.reference_potential_v))
        object.__setattr__(self, "reference_ph", float(self.reference_ph))
        object.__setattr__(self, "coverage_couplings_ev", MappingProxyType(couplings))

    def free_energy_change(
        self,
        *,
        potential_v: float | jax.Array,
        ph: float | jax.Array,
        coverages: Mapping[str, float | jax.Array] | None = None,
    ) -> jax.Array:
        """Return the environment-dependent forward free-energy change in eV."""
        delta_g = jnp.asarray(self.reaction_energy_ev)
        delta_g = delta_g + self.potential_coupling_ev_per_v * (
            potential_v - self.reference_potential_v
        )
        delta_g = delta_g + self.ph_coupling_ev * (ph - self.reference_ph)
        values = {} if coverages is None else coverages
        for species, coefficient in self.coverage_couplings_ev.items():
            delta_g = delta_g + coefficient * jnp.asarray(values.get(species, 0.0))
        return delta_g

    def rate_constants(
        self,
        *,
        temperature_k: float | jax.Array,
        potential_v: float | jax.Array = 0.0,
        ph: float | jax.Array = 0.0,
        coverages: Mapping[str, float | jax.Array] | None = None,
        barrier_shift_ev: float | jax.Array = 0.0,
    ) -> tuple[jax.Array, jax.Array]:
        """Return forward and reverse rate constants in ``s^-1``.

        Irreversible transitions return an exact zero reverse rate. Reversible rates
        share one prefactor, which is required for the documented detailed-balance
        ratio rather than allowing an independent reverse parameter to drift.
        """
        temperature = jnp.asarray(temperature_k)
        delta_g = self.free_energy_change(
            potential_v=potential_v,
            ph=ph,
            coverages=coverages,
        )
        base_barrier = self.barrier_ev + jnp.asarray(barrier_shift_ev)
        forward_barrier = base_barrier + self.transfer_coefficient * delta_g
        forward = self.prefactor * jnp.exp(-forward_barrier / (_BOLTZMANN_EV_PER_K * temperature))
        if not self.reversible:
            return forward, jnp.zeros_like(forward)
        reverse_barrier = base_barrier - (1.0 - self.transfer_coefficient) * delta_g
        reverse = self.prefactor * jnp.exp(-reverse_barrier / (_BOLTZMANN_EV_PER_K * temperature))
        return forward, reverse


__all__ = ["SurfaceTransitionDef"]
