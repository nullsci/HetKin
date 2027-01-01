"""Coupling the dynamic surface to the mean-field coverages.

A :class:`CoupledDynamicModel` couples a mean-field microkinetic model to a
:class:`~hetkin.surface_dynamics.surface.DynamicSurfaceModel`. The coupling is the
physical mechanism behind the *phase-lag resonance* in the flagship pulse
Cu-CO2RR system:

1. The applied potential drives the surface composition ``phi`` toward a new
   potential-dependent equilibrium (the dynamic surface ODE).
2. The composition relaxes with a phase-transition time constant.
3. The *active* site-type fraction ``phi_active`` scales the mean-field reaction
   rates (the active sites catalyse the reaction).
4. The reaction rate (and hence the Faradaic current) therefore *lags* behind
   the potential pulse by the phase-transition time constant.

The combined ODE is::

    d theta / dt = f(theta, phi_active, V)   (mean-field, rates scaled by phi_active)
    d phi   / dt = g(phi, V, theta)          (dynamic surface, coverage-coupled)

This first version scales the *forward* mean-field rates by the active fraction
and passes the adsorbate coverages into the dynamic-surface transitions (via
their ``coverage_coupling``).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters
from hetkin.meanfield import MicrokineticModel

from .surface import DynamicSurfaceModel, DynamicSurfaceState

_MAX_COUPLED_JIT_CACHE = 32


@dataclass
class CoupledDynamicModel:
    """Couples a mean-field model to a dynamic surface model.

    Parameters
    ----------
    meanfield_model:
        A compiled mean-field :class:`~hetkin.meanfield.model.MicrokineticModel`.
    surface_model:
        The :class:`DynamicSurfaceModel`.
    active_site_type:
        The name of the site type whose fraction scales the reaction rates
        (e.g. ``"Cu_plus"``).
    active_reactions:
        The reaction labels whose forward rates are scaled by the active
        fraction. Defaults to all reactions.
    """

    meanfield_model: MicrokineticModel
    surface_model: DynamicSurfaceModel
    active_site_type: str
    active_reactions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.active_site_type not in self.surface_model.site_type_names:
            raise ValueError(
                f"active_site_type {self.active_site_type!r} not in {self.surface_model.site_type_names}"
            )
        if self.active_reactions is None:
            self.active_reactions = tuple(self.meanfield_model.network.reaction_labels)
        labels = tuple(self.meanfield_model.network.reaction_labels)
        for label in self.active_reactions:
            if label not in labels:
                raise ValueError(f"active reaction {label!r} not in the mean-field network")
        active_set = set(self.active_reactions)
        self._active_mask = jnp.asarray([label in active_set for label in labels], dtype=bool)
        if self.meanfield_model.n_adsorbates > 0:
            ads_idx = jnp.asarray(self.meanfield_model.adsorbate_indices, dtype=jnp.int32)
            self._adsorbate_stoich_rxn: jax.Array | None = (
                self.meanfield_model.network.stoichiometric_matrix[ads_idx, :]
            )
        else:
            self._adsorbate_stoich_rxn = None
        self._adsorbate_species_names = tuple(
            self.meanfield_model.network.species_names[idx]
            for idx in self.meanfield_model.adsorbate_indices
        )
        self._integrate_jit_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    @property
    def active_site_index(self) -> int:
        return self.surface_model.site_type_names.index(self.active_site_type)

    def active_fraction(self, state: DynamicSurfaceState) -> jax.Array:
        """The active site-type fraction (scales the reaction rates)."""
        return state.site_type_fractions[self.active_site_index]

    def _active_rate_mask(self) -> jax.Array:
        """A boolean mask over the reactions whose forward rates are scaled."""
        cached = getattr(self, "_active_mask", None)
        if cached is not None:
            return cast(jax.Array, cached)
        labels = tuple(self.meanfield_model.network.reaction_labels)
        active = self.active_reactions
        if active is None:
            active = labels
        return jnp.asarray([label in active for label in labels], dtype=bool)

    def combined_source_terms(
        self,
        theta: jax.Array,
        state: DynamicSurfaceState,
        *,
        potential_v: float,
        parameters: ThermoKineticParameters | None,
        temperature: float,
        gas_partial_pressures: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """The combined ODE ``(d theta/dt, d phi/dt)``.

        Returns a tuple of the mean-field source terms (scaled by the active
        fraction) and the dynamic-surface source terms (coverage-coupled).
        """
        phi_active = self.active_fraction(state)
        # Scale the active-reaction contribution. The source terms are a linear
        # combination of the per-reaction net rates, so we rescale the active
        # reactions' net rates by phi_active and recompute the source terms.
        rates = self.meanfield_model.net_rates_array(
            theta,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        mask = self._active_rate_mask()
        scaled_rates = jnp.where(mask, rates * phi_active, rates)
        # Reconstruct the source terms directly from precomputed stoichiometry.
        if self._adsorbate_stoich_rxn is not None:
            scaled_source = self._adsorbate_stoich_rxn @ scaled_rates
        else:
            scaled_source = jnp.zeros(0, dtype=float)
        # Dynamic-surface source terms, coupled to the adsorbate coverages.
        coverages = {name: theta[i] for i, name in enumerate(self._adsorbate_species_names)}
        surface_source = self.surface_model.surface_source_terms(
            state, potential_v=potential_v, coverages=cast(Mapping[str, float], coverages)
        )
        return scaled_source, surface_source

    def _source_from_rates(
        self,
        theta: jax.Array,
        rates: jax.Array,
        parameters: object,
        temperature: float,
        gas_partial_pressures: jax.Array,
    ) -> jax.Array:
        """Reconstruct the adsorbate source terms from per-reaction net rates."""
        del theta, parameters, temperature, gas_partial_pressures
        if self._adsorbate_stoich_rxn is None:
            return jnp.zeros(0, dtype=float)
        return self._adsorbate_stoich_rxn @ rates

    def _adsorbate_stoichiometry(self) -> jax.Array:
        """The adsorbate x reaction net stoichiometric matrix."""
        if self._adsorbate_stoich_rxn is None:
            return jnp.zeros((0, len(self.meanfield_model.reactions)), dtype=float)
        return self._adsorbate_stoich_rxn

    def _build_adsorbate_source_matrix(self) -> jax.Array:
        """Build the identity slice mapping species production to adsorbate rows."""
        model = self.meanfield_model
        adsorbate_indices = model.adsorbate_indices
        n_adsorbates = len(adsorbate_indices)
        n_species = len(model.network.species_names)
        matrix = jnp.zeros((n_adsorbates, n_species), dtype=float)
        for row, adsorbate_idx in enumerate(adsorbate_indices):
            matrix = matrix.at[row, adsorbate_idx].set(1.0)
        return matrix

    def _species_production(self, rates: jax.Array) -> jax.Array:
        """The net production of each species from per-reaction net rates."""
        return self.meanfield_model.network.stoichiometric_matrix @ rates

    def integrate(
        self,
        *,
        final_time: float,
        num_points: int,
        initial_coverages: Mapping[str, float] | None = None,
        initial_state: DynamicSurfaceState | None = None,
        potential_v: float = 0.0,
        parameters: ThermoKineticParameters | None = None,
        temperature: float | None = None,
        gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
        solver: str = "kvaerno5",
        rtol: float = 1.0e-6,
        atol: float = 1.0e-8,
        max_steps: int = 100_000,
    ) -> CoupledTransientSolution:
        """Integrate the coupled (coverages + composition) ODE.

        Uses an adaptive stiff-capable solver (``Kvaerno5`` + ``PIDController`` by
        default) and scales active-reaction output rates by ``phi_active(t)`` so
        ``CoupledTransientSolution.net_rates`` agrees strictly with
        ``combined_source_terms``.
        """
        from diffrax import Kvaerno5, ODETerm, PIDController, SaveAt, Tsit5, diffeqsolve

        from hetkin.analysis.sensitivity import _resolve_gas_pressures

        model = self.meanfield_model
        resolved_temperature = model.temperature if temperature is None else temperature
        resolved_parameters = model._resolve_kinetic_parameters(parameters, resolved_temperature)
        gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
        state0 = initial_state if initial_state is not None else self.surface_model.initial_state()

        y0_coverages = model._project_adsorbates(
            model._coerce_adsorbate_coverages(initial_coverages)
        )
        y0_state = state0.as_vector()
        n_coverages = int(y0_coverages.shape[0])
        n_state = int(y0_state.shape[0])
        n_points_int = int(num_points)
        n_site_types = self.surface_model.n_site_types
        n_history = n_state - n_site_types
        y0 = jnp.concatenate([y0_coverages, y0_state])
        final_time_f = float(final_time)
        times = jnp.linspace(0.0, final_time_f, n_points_int)
        dt_grid = final_time_f / max(n_points_int - 1, 1)
        dt0_val = max(min(dt_grid, 1.0e-4 * max(final_time_f, 1.0e-3)), 1.0e-12)
        solver_key = str(solver).strip().lower()
        if solver_key not in {"kvaerno5", "implicit", "tsit5", "explicit"}:
            raise ValueError(f"unsupported coupled solver {solver!r}")

        param_leaves_list, param_treedef = jax.tree_util.tree_flatten(resolved_parameters)
        param_leaves = tuple(param_leaves_list)
        # Use treedef directly as part of hashable key (PyTreeDef is value-hashable)
        cache_key_hashable = (
            n_coverages,
            n_state,
            n_points_int,
            solver_key,
            float(rtol),
            float(atol),
            int(max_steps),
            param_treedef,
        )
        compiled_solve = self._integrate_jit_cache.get(cache_key_hashable)
        if compiled_solve is None:
            diffrax_solver: Any = Tsit5() if solver_key in {"tsit5", "explicit"} else Kvaerno5()
            controller = PIDController(rtol=float(rtol), atol=float(atol))
            active_idx = self.active_site_index
            active_mask = self._active_rate_mask()

            def rhs(_time: float, y: jax.Array, args: tuple[Any, ...]) -> jax.Array:
                v_pot, p_leaves, temp, gpp = args
                params = jax.tree_util.tree_unflatten(param_treedef, p_leaves)
                theta = y[:n_coverages]
                state_vec = y[n_coverages:]
                state = DynamicSurfaceState(
                    site_type_fractions=state_vec[:n_site_types],
                    history=state_vec[n_site_types:],
                )
                d_theta, d_phi = self.combined_source_terms(
                    theta,
                    state,
                    potential_v=v_pot,
                    parameters=params,
                    temperature=temp,
                    gas_partial_pressures=gpp,
                )
                d_history = jnp.zeros(n_history, dtype=float)
                return jnp.concatenate([d_theta, d_phi, d_history])

            term = ODETerm(rhs)  # type: ignore[arg-type]

            @jax.jit
            def _run(
                y0_in: jax.Array,
                t1_in: jax.Array,
                dt0_in: jax.Array,
                save_ts: jax.Array,
                args: tuple[Any, ...],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                sol = diffeqsolve(
                    term,
                    solver=diffrax_solver,
                    t0=0.0,
                    t1=t1_in,
                    dt0=dt0_in,
                    y0=y0_in,
                    args=args,
                    stepsize_controller=controller,
                    max_steps=int(max_steps),
                    saveat=SaveAt(ts=save_ts),
                )
                ys = cast(jax.Array, sol.ys)
                cov = ys[:, :n_coverages]
                frac = ys[:, n_coverages : n_coverages + n_site_types]
                _, p_leaves, temp, gpp = args
                params = jax.tree_util.tree_unflatten(param_treedef, p_leaves)

                def _scaled_rates(th: jax.Array, site_frac: jax.Array) -> jax.Array:
                    raw = model.net_rates_array(
                        th,
                        parameters=params,
                        temperature=temp,
                        gas_partial_pressures=gpp,
                    )
                    return jnp.where(active_mask, raw * site_frac[active_idx], raw)

                rates_out = jax.vmap(_scaled_rates)(cov, frac)
                return cov, frac, rates_out

            compiled_solve = _run
            if len(self._integrate_jit_cache) >= _MAX_COUPLED_JIT_CACHE:
                self._integrate_jit_cache.popitem(last=False)
            self._integrate_jit_cache[cache_key_hashable] = compiled_solve

        coverages, fractions, rates = cast(Any, compiled_solve)(
            y0,
            jnp.asarray(final_time, dtype=float),
            jnp.asarray(dt0_val, dtype=float),
            times,
            (
                jnp.asarray(potential_v, dtype=float),
                param_leaves,
                jnp.asarray(resolved_temperature, dtype=float),
                gas_pressures,
            ),
        )
        return CoupledTransientSolution(
            times=times,
            coverages=coverages,
            net_rates=rates,
            site_type_fractions=fractions,
            adsorbate_names=self._adsorbate_species_names,
            site_type_names=tuple(self.surface_model.site_type_names),
            reaction_labels=tuple(model.network.reaction_labels),
        )


@dataclass(frozen=True)
class CoupledTransientSolution:
    """The solution of the coupled (coverages + composition) ODE."""

    times: jax.Array
    coverages: jax.Array
    net_rates: jax.Array
    site_type_fractions: jax.Array
    adsorbate_names: tuple[str, ...]
    site_type_names: tuple[str, ...]
    reaction_labels: tuple[str, ...]
