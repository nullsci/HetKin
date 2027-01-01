"""Dynamic surface state and phase transitions (HetKin-Dyn core).

This package models the *dynamic active site*: the surface is not a fixed
lattice of identical sites but a composition of inequivalent site types (Cu
terrace, Cu defect/(n10), Cu+, CuOx, ...) whose fractions evolve in time under
the applied potential, the adsorbate coverages, and the local environment.

The first-class objects:

* :class:`DynamicSurfaceState` -- the instantaneous surface composition
  (fractions of each site type) plus the history needed for hysteresis.
* :class:`SurfacePhaseTransition` -- a transition between two site types with a
  potential-dependent (Butler-Volmer-like) rate law.
* :class:`DynamicSurfaceModel` -- evolves the composition over time, coupled to
  the adsorbate coverages.

The composition ODE is::

    d phi_i / dt = sum_{j->i} k_{j->i}(V, theta) phi_j - sum_{i->j} k_{i->j}(V, theta) phi_i

so the surface composition relaxes toward a potential-dependent equilibrium,
and the *time* it takes to reach that equilibrium (the phase-transition time
constant) is what creates the phase-lag resonance in the flagship pulse
Cu-CO2RR system.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp

from hetkin.core.units import FARADAY, K_B_EV as _K_B_EV

if TYPE_CHECKING:
    from hetkin.surface_dynamics import SurfaceDynamicsModel

# Faraday constant (C/mol) and Boltzmann constant (eV/K) for the rate laws.
_FARADAY_C_PER_MOL = FARADAY


@dataclass
class DynamicSurfaceState:
    """The instantaneous dynamic surface composition.

    Parameters
    ----------
    site_type_fractions:
        A vector of length ``n_site_types`` giving the fraction of each site
        type. The fractions sum to 1.
    history:
        An optional scalar history variable (e.g. a slow oxidized fraction) used
        to encode hysteresis. Defaults to 0.
    """

    site_type_fractions: jax.Array
    history: jax.Array = field(default_factory=lambda: jnp.zeros(1, dtype=float))

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "site_type_fractions", jnp.asarray(self.site_type_fractions, dtype=float)
        )
        object.__setattr__(self, "history", jnp.asarray(self.history, dtype=float))

    @property
    def n_site_types(self) -> int:
        return int(self.site_type_fractions.shape[0])

    def as_vector(self) -> jax.Array:
        """The full state vector (fractions + history) for the ODE integrator."""
        return jnp.concatenate([self.site_type_fractions, self.history])


@dataclass(frozen=True)
class SurfacePhaseTransition:
    """A transition between two site types with a potential-dependent rate law.

    The rate constant follows a Butler-Volmer-like form::

        k(V) = prefactor * exp(-alpha * F * (V - V0) / (k_B * T))

    so a positive transfer coefficient ``alpha`` makes the transition faster at
    more positive potentials (oxidation) and a negative one faster at more
    negative potentials (reduction). ``V0`` is the potential at which the rate
    equals the prefactor.

    Parameters
    ----------
    from_type:
        Index of the source site type.
    to_type:
        Index of the destination site type.
    prefactor:
        Rate constant (1/s) at ``V = V0``.
    transfer_coefficient:
        The (signed) transfer coefficient ``alpha``.
    v0:
        The reference potential ``V0`` (V vs RHE).
    coverage_coupling:
        Optional multiplicative coupling to an adsorbate coverage (e.g. the
        transition is catalysed by a co-adsorbed species). Maps an adsorbate
        name to a coefficient; the rate is scaled by
        ``prod(1 + c * theta_species)``.
    """

    from_type: int
    to_type: int
    prefactor: float
    transfer_coefficient: float = 0.5
    v0: float = 0.0
    coverage_coupling: Mapping[str, float] = field(default_factory=dict)

    def rate_constant(self, potential_v: float, temperature_k: float) -> jax.Array:
        """The potential-dependent rate constant (1/s).

        ``k(V) = prefactor * exp(+alpha * (V - V0) / (k_B T))``: a positive
        transfer coefficient makes the transition faster at more positive
        potentials (oxidation), a negative one faster at more negative
        potentials (reduction). In eV units the overpotential ``(V - V0)`` is
        already an energy per unit charge, so the exponent is dimensionless.
        """
        overpotential = potential_v - self.v0
        exponent = self.transfer_coefficient * overpotential / (_K_B_EV * temperature_k)
        return self.prefactor * jnp.exp(exponent)


@dataclass
class DynamicSurfaceModel:
    """Evolves the surface composition, coupled to the adsorbate coverages.

    Parameters
    ----------
    site_type_names:
        Ordered names of the site types (e.g. ``("Cu_terrace", "Cu_plus")``).
    transitions:
        The :class:`SurfacePhaseTransition` objects.
    temperature_k:
        Temperature (K).
    initial_fractions:
        Initial site-type fractions (defaults to all in the first type).
    """

    site_type_names: tuple[str, ...]
    transitions: tuple[SurfacePhaseTransition, ...]
    temperature_k: float
    initial_fractions: Sequence[float] | None = None

    def __post_init__(self) -> None:
        n = len(self.site_type_names)
        if self.initial_fractions is None:
            fractions = [1.0] + [0.0] * (n - 1)
        else:
            fractions = list(self.initial_fractions)
        if len(fractions) != n:
            raise ValueError(f"initial_fractions must have length {n}, got {len(fractions)}")
        total = sum(fractions)
        if total <= 0.0:
            raise ValueError("initial_fractions must sum to a positive value")
        self._initial_fractions = jnp.asarray([f / total for f in fractions], dtype=float)

    @property
    def n_site_types(self) -> int:
        return len(self.site_type_names)

    def initial_state(self) -> DynamicSurfaceState:
        return DynamicSurfaceState(site_type_fractions=self._initial_fractions)

    def surface_source_terms(
        self,
        state: DynamicSurfaceState,
        *,
        potential_v: float,
        coverages: Mapping[str, float] | None = None,
    ) -> jax.Array:
        """The composition ODE ``d phi_i / dt`` (the surface source terms).

        Returns a vector of length ``n_site_types`` (the history derivative is
        zero in this first version).
        """
        phi = state.site_type_fractions
        coverages = coverages or {}
        n = self.n_site_types
        # Accumulate the net rate into each site type.
        net = jnp.zeros(n, dtype=float)
        for transition in self.transitions:
            k = transition.rate_constant(potential_v, self.temperature_k)
            # Optional coverage coupling: scale the rate by prod(1 + c*theta).
            for species, coefficient in transition.coverage_coupling.items():
                theta = coverages.get(species, 0.0)
                k = k * (1.0 + coefficient * theta)
            source = phi[transition.from_type]
            net = net.at[transition.to_type].add(k * source)
            net = net.at[transition.from_type].add(-k * source)
        return net

    def equilibrium_fractions(self, potential_v: float) -> jax.Array:
        """The potential-dependent equilibrium composition (d phi/dt = 0).

        The stationary distribution of the rate generator ``Q`` (``Q[i, j]`` the
        rate from ``i`` to ``j``, diagonal the negative row sum) satisfies
        ``Q^T phi = 0`` with ``sum(phi) = 1``. Solved by replacing the last row
        of ``Q^T`` with the normalization constraint.
        """
        n = self.n_site_types
        q_matrix = jnp.zeros((n, n), dtype=float)
        for transition in self.transitions:
            k = transition.rate_constant(potential_v, self.temperature_k)
            q_matrix = q_matrix.at[transition.from_type, transition.to_type].add(k)
        # Diagonal: negative row sum (the total out-rate from each state).
        row_sums = jnp.sum(q_matrix, axis=1)
        q_matrix = q_matrix - jnp.diag(row_sums)
        # Solve Q^T phi = 0 with sum(phi) = 1: replace the last row of Q^T with
        # the all-ones vector and set the last RHS entry to 1.
        generator_transpose = q_matrix.T
        system = generator_transpose.at[n - 1, :].set(jnp.ones(n, dtype=float))
        rhs = jnp.zeros(n, dtype=float).at[n - 1].set(1.0)
        return cast(jax.Array, jnp.linalg.solve(system, rhs))

    def to_surface_dynamics_model(
        self,
        *,
        adsorbates: Sequence[str] = (),
        site_density: float = 2.4e-5,
        potential_control_name: str = "potential",
    ) -> SurfaceDynamicsModel:
        """Convert this model to the inventory-conserving :class:`SurfaceDynamicsModel`.

        The source rate law ``k(V) = prefactor * exp(+alpha * (V - V0) / (k_B T))``
        maps exactly onto the target convention
        ``forward_barrier = barrier + alpha_def * potential_coupling * (V - V0)``:
        ``barrier_ev = 0``, ``transfer_coefficient = 1`` and
        ``potential_coupling_ev_per_v = -alpha`` at ``reference_potential_v = V0``.

        Raises
        ------
        NotImplementedError
            If a transition carries a multiplicative coverage coupling
            ``prod(1 + c * theta)``, which has no additive-free-energy
            equivalent in :class:`SurfaceTransitionDef`.
        """
        from hetkin.surface_dynamics import (
            AdsorbateTransferRule,
            SurfaceDynamicsModel,
            SurfacePhaseDef,
            SurfaceTransitionDef,
        )

        for idx, trans in enumerate(self.transitions):
            if trans.coverage_coupling:
                raise NotImplementedError(
                    "to_surface_dynamics_model cannot represent the multiplicative "
                    f"coverage coupling {dict(trans.coverage_coupling)!r} of transition "
                    f"{idx} ({self.site_type_names[trans.from_type]} -> "
                    f"{self.site_type_names[trans.to_type]}): SurfaceTransitionDef only "
                    "supports additive free-energy coverage couplings"
                )

        fractions = [float(v) for v in self._initial_fractions.tolist()]
        phases = tuple(
            SurfacePhaseDef(
                name=name,
                site_families=(name,),
                initial_fraction=frac,
                site_density=site_density,
            )
            for name, frac in zip(self.site_type_names, fractions, strict=True)
        )
        all_adsorbates: list[str] = list(dict.fromkeys(adsorbates))
        transitions = tuple(
            SurfaceTransitionDef(
                name=f"{self.site_type_names[trans.from_type]}_to_{self.site_type_names[trans.to_type]}_{idx}",
                from_phase=self.site_type_names[trans.from_type],
                to_phase=self.site_type_names[trans.to_type],
                prefactor=float(trans.prefactor),
                barrier_ev=0.0,
                adsorbate_transfer=AdsorbateTransferRule("retain"),
                reversible=False,
                potential_coupling_ev_per_v=-float(trans.transfer_coefficient),
                coverage_couplings_ev={},
                transfer_coefficient=1.0,
                reference_potential_v=float(trans.v0),
            )
            for idx, trans in enumerate(self.transitions)
        )
        return SurfaceDynamicsModel(
            phases=phases,
            transitions=transitions,
            adsorbates=tuple(all_adsorbates),
            temperature_k=self.temperature_k,
            potential_control_name=potential_control_name,
        )
