#!/usr/bin/env python3
"""SSITKA isotope-switch transient analysis (experimental).

Steady-State Isotopic Transient Kinetic Analysis: a reactor at steady state
has the isotopic composition of one gas species switched (e.g. 12CO -> 13CO);
the label then propagates through the surface mechanism and the labelled
fraction of the products relaxes to a new steady state.  The relaxation
timescale carries the surface residence-time information.

Model (no kinetic isotope effect)

- The pre-switch steady state (coverages, amounts, per-reaction forward and
  reverse rates) is frozen; only label fractions evolve.
- Each elementary reaction transfers label atoms of the tracked element
  between species in proportion to the atoms each product receives.  For a
  reaction ``j`` with forward rate ``r_f``, reverse rate ``r_r``, reactant
  atom vector ``d_j`` and product atom vector ``p_j`` (atoms of the label
  element per event):

  ``dL_s/dt = sum_j [ r_f * (p_sj/D_j) * sum_r d_rj f_r  - r_f * d_sj f_s
                     + r_r * (d_sj/D_j) * sum_p p_pj f_p - r_r * p_sj f_s ]``

  with ``D_j = sum_r d_rj``; reactions that do not move the element are
  skipped.  Because the total label inventory ``sum_s N_s * comp_s * f_s``
  is conserved by every event, the transient conserves labels exactly.
- The switch is an isotope step at ``t = 0`` in one of two gas closures
  (``gas_reservoir``): in the closed-cell closure (default) the gas inventory
  of ``label_species`` is replaced by a feed carrying ``switch_fractions[v]``
  of the label and the cell then exchanges nothing with the surroundings —
  the total labelled inventory is conserved exactly and the label fractions
  relax to the stationary distribution of the tracer graph
  (:meth:`IsotopeSwitchExperiment.stationary_fractions`; uniform only at
  dynamic equilibrium — under net conversion the labels concentrate in the
  downstream pools).  In the open-reservoir closure each gas pool is a
  steady CSTR: consumed species are made up by a feed at the switched
  composition and produced species are drained at the pool's net production
  rate — the classic SSITKA limit in which the product label fraction
  relaxes to the feed fraction.
- ``jax.vmap`` integrates the label dynamics across the isotope variants in
  one trace, using the Diffrax transient integrator.

Reference

- Shannon & Goodwin, "Characterization of Catalytic Surfaces by
  Isotopic-Transient Kinetics", Chem. Rev. 95 (1995) 677.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import diffrax
import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters
from hetkin.core.energies import formula_element_counts, formula_element_order

from .model import MicrokineticModel

_EPS = 1.0e-12


@dataclass(slots=True)
class IsotopeSteadyState:
    """Frozen pre-switch steady state used by the label dynamics.

    ``species_amounts`` holds the steady-state inventory per species
    (adsorbates and site species in per-site coverage units, gas species in
    ``partial_pressure * gas_scale`` moles), and ``label_composition`` the
    atoms of the tracked element per molecule.  ``forward_rates`` and
    ``reverse_rates`` are the per-reaction rates used by the label transfer.
    """

    adsorbate_coverages: jax.Array
    full_coverages: jax.Array
    net_rates: jax.Array
    forward_rates: jax.Array
    reverse_rates: jax.Array
    species_amounts: jax.Array
    label_composition: jax.Array
    partial_pressures: jax.Array
    species_names: tuple[str, ...]
    reaction_labels: tuple[str, ...]
    gas_scale: float


@dataclass(slots=True)
class IsotopeSwitchProfile:
    """Isotope-switch transient: labelled fractions vs time per variant.

    ``label_fractions`` has shape ``(n_variants, n_points, n_species)`` and
    is aligned to ``species`` (the network species order; species without
    atoms of the tracked element stay at their initial fraction).
    ``total_label_inventory`` is conserved after the switch.
    """

    time: jax.Array
    label_fractions: jax.Array
    species: tuple[str, ...]
    switch_fractions: tuple[float, ...]
    total_label_inventory: jax.Array
    steady_state: IsotopeSteadyState


class IsotopeSwitchExperiment:
    """SSITKA isotope-switch experiment on one ``MicrokineticModel``.

    Parameters
    ----------
    model:
        Mean-field model whose gas phase contains ``label_species``.
    label_species:
        Gas species whose isotopic composition is switched (e.g. ``"CO"``).
    label_element:
        Element carrying the label (e.g. ``"C"`` for 12C/13C switching).
    gas_scale:
        Moles of gas inventory per site per bar: the gas amounts are
        ``partial_pressure * gas_scale``.  Larger values make the gas phase a
        bigger reservoir, so the final uniform label fraction approaches the
        switched feed fraction.
    parameters:
        Optional explicit kinetic parameters (defaults to the model's).
    composition:
        Optional explicit ``{species: {element: count}}`` mapping; when
        omitted the model's ``species_formulas`` are parsed.
    """

    def __init__(
        self,
        model: MicrokineticModel,
        *,
        label_species: str,
        label_element: str,
        gas_scale: float = 1.0,
        parameters: ThermoKineticParameters | None = None,
        composition: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        if not isinstance(model, MicrokineticModel):
            raise TypeError("IsotopeSwitchExperiment requires a MicrokineticModel")
        if label_species not in model.gas_species:
            raise ValueError(
                f"label_species {label_species!r} is not a gas species "
                f"(available: {list(model.gas_species)})"
            )
        if gas_scale <= 0.0:
            raise ValueError("gas_scale must be > 0")
        self.model = model
        self.label_species = str(label_species)
        self.label_element = str(label_element)
        self.gas_scale = float(gas_scale)
        self.parameters = parameters
        formulas: list[str]
        if composition is not None:
            species_names = tuple(model.network.species_names)
            missing = [name for name in species_names if name not in composition]
            if missing:
                raise ValueError(
                    f"explicit composition must cover every species; missing: {missing}"
                )
            formulas = [
                "".join(
                    f"{element}{int(count)}" if int(count) > 1 else element
                    for element, count in composition[name].items()
                )
                for name in species_names
            ]
        elif model.species_formulas:
            species_names = tuple(model.network.species_names)
            missing = [name for name in species_names if name not in model.species_formulas]
            if missing:
                raise ValueError(
                    "species_formulas must cover every species; missing: "
                    f"{missing} (pass an explicit composition mapping)"
                )
            formulas = list(model.species_formulas[name] for name in species_names)
        else:
            raise ValueError(
                "the model has no species_formulas and no explicit composition "
                "mapping was given; pass composition={species: {element: count}}"
            )
        element_order = formula_element_order(formulas)
        if self.label_element not in element_order:
            raise ValueError(
                f"label element {self.label_element!r} not found in the species "
                f"composition (available elements: {list(element_order)})"
            )
        self.species_names = tuple(model.network.species_names)
        self._composition_matrix = formula_element_counts(formulas, elements=element_order)
        self._label_column = int(element_order.index(self.label_element))
        # The composition matrix rows follow the network species order (not
        # the gas-only order), so locate the label species by network index.
        network_position = int(model.network.species_names.index(self.label_species))
        self._label_species_count = float(
            self._composition_matrix[network_position, self._label_column]
        )
        if self._label_species_count <= 0.0:
            raise ValueError(
                f"label_species {self.label_species!r} contains no atoms of "
                f"element {self.label_element!r}"
            )

    def steady_state(self) -> IsotopeSteadyState:
        """Solve and freeze the pre-switch steady state.

        Uses the status-returning solve and refuses to build the frozen
        steady state from an unconverged one: the label dynamics are linear
        in the *frozen* rates, so an off-root state would silently poison
        every downstream fraction.
        """

        model = self.model
        partial_pressures = model.gas_partial_pressures
        theta_ads, status = model.solve_steady_state_coverages_with_status(
            parameters=self.parameters,
            gas_partial_pressures=partial_pressures,
        )
        if not bool(status.converged):
            residual = status.residual_norm
            rho = getattr(status, "scaled_residual", None)
            raise RuntimeError(
                "SSITKA pre-switch steady state did not converge "
                f"(method={status.method!r}, iterations={status.iterations}, "
                f"absolute residual norm="
                f"{'unknown' if residual is None else format(float(residual), '.3e')}, "
                f"scaled residual rho="
                f"{'unknown' if rho is None else format(float(rho), '.3e')}); "
                "refusing to compute isotope dynamics on an unverified state"
            )
        full_coverages = model.full_coverages(theta_ads)
        activities = model.activity_vector(theta_ads, gas_partial_pressures=partial_pressures)
        log_activities = jnp.log(activities)
        reactant_activity = jnp.exp(model.network.reactant_matrix.T @ log_activities)
        product_activity = jnp.exp(model.network.product_matrix.T @ log_activities)
        k_forward = model.forward_rate_constants_array(theta_ads, parameters=self.parameters)
        k_reverse = model.reverse_rate_constants_array(theta_ads, parameters=self.parameters)
        forward_rates = k_forward * reactant_activity
        reverse_rates = k_reverse * product_activity
        net_rates = forward_rates - reverse_rates
        amounts = jnp.asarray(full_coverages, dtype=float)
        gas_indices = jnp.asarray(model.network.gas_indices, dtype=int)
        if gas_indices.size:
            gas_amounts = jnp.asarray(partial_pressures, dtype=float) * self.gas_scale
            amounts = amounts.at[gas_indices].set(gas_amounts)
        label_composition = self._composition_matrix[:, self._label_column]
        return IsotopeSteadyState(
            adsorbate_coverages=theta_ads,
            full_coverages=full_coverages,
            net_rates=jnp.asarray(net_rates, dtype=float),
            forward_rates=jnp.asarray(forward_rates, dtype=float),
            reverse_rates=jnp.asarray(reverse_rates, dtype=float),
            species_amounts=jnp.asarray(amounts, dtype=float),
            label_composition=jnp.asarray(label_composition, dtype=float),
            partial_pressures=jnp.asarray(partial_pressures, dtype=float),
            species_names=self.species_names,
            reaction_labels=tuple(str(label) for label in model.network.reaction_labels),
            gas_scale=self.gas_scale,
        )

    def _build_label_operator(
        self, steady: IsotopeSteadyState, *, gas_reservoir: bool
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Build the linear label dynamics ``df/dt = A @ f + c * f_feed``.

        ``A`` carries the reaction label transfer and, in the open-reservoir
        closure, the gas drain terms; ``c`` is the per-unit-feed-fraction
        feed coupling of the open closure (zero in the closed-cell closure,
        where the reaction transfer conserves the total label inventory).
        ``state_mask`` is the full-species boolean mask of species carrying
        the label element (positive amount and composition).
        """

        comp = steady.label_composition
        amounts = steady.species_amounts
        state_mask = (comp > 0.0) & (amounts > 0.0)
        state_indices = jnp.flatnonzero(state_mask)
        n_state = int(state_indices.shape[0])
        n_reactions = int(steady.net_rates.shape[0])
        # Dense atom-flux matrix in full-species order, then restrict.
        atom_matrix = jnp.zeros(
            (self.model.network.n_species, self.model.network.n_species), dtype=float
        )
        reactant_matrix = jnp.asarray(self.model.network.reactant_matrix, dtype=float)
        product_matrix = jnp.asarray(self.model.network.product_matrix, dtype=float)
        for j in range(n_reactions):
            d_j = reactant_matrix[:, j] * comp
            p_j = product_matrix[:, j] * comp
            total_d = float(jnp.sum(d_j))
            if total_d <= 0.0:
                continue
            r_f = float(steady.forward_rates[j])
            r_r = float(steady.reverse_rates[j])
            # Forward: reactants -> products; label arriving in s from r.
            arriving_f = r_f * jnp.outer(p_j, d_j) / total_d
            leaving_f = r_f * jnp.diag(d_j)
            # Reverse: products -> reactants; label arriving in s from p.
            arriving_r = r_r * jnp.outer(d_j, p_j) / total_d
            leaving_r = r_r * jnp.diag(p_j)
            atom_matrix = atom_matrix + arriving_f - leaving_f + arriving_r - leaving_r
        restricted = atom_matrix[jnp.ix_(state_indices, state_indices)]
        row_scale = 1.0 / jnp.maximum(amounts[state_indices] * comp[state_indices], _EPS)
        A = restricted * row_scale[:, None]
        feed_coupling = jnp.zeros((n_state,), dtype=float)
        gas_rows = tuple(self.model.network.gas_indices)
        if gas_rows and gas_reservoir:
            gas_stoich = jnp.asarray(
                self.model.network.stoichiometric_matrix[jnp.asarray(gas_rows, dtype=int), :],
                dtype=float,
            )
            gas_production = gas_stoich @ steady.net_rates
            for gas_position, production in zip(
                gas_rows, [float(value) for value in gas_production], strict=False
            ):
                # The open closure makes each gas pool a steady CSTR: produced
                # species are drained at the net production rate (drain of
                # labels at the pool fraction) and consumed species are made
                # up by a feed at the switched fraction (feed of labels).
                # Gas species without label atoms are not part of the state
                # and must be skipped (their labels never change).
                if int(jnp.sum(state_indices == gas_position)) == 0:
                    continue
                row = int(jnp.argmax(state_indices == gas_position))
                if float(production) > 0.0:
                    A = A.at[row, row].add(-float(production) * float(row_scale[row]))
                elif float(production) < 0.0:
                    feed_coupling = feed_coupling.at[row].add(
                        -float(production) * float(row_scale[row])
                    )
        return A, feed_coupling, state_mask

    def stationary_fractions(self) -> jax.Array:
        """Stationary label-fraction distribution of the closed cell.

        The closed-cell closure is a conservative tracer random walk with the
        net fluxes of the frozen steady state, so its steady state is the
        stationary distribution of the label graph (uniform only at dynamic
        equilibrium — with net conversion the labels concentrate in the
        downstream pools).  Returns the full-species fraction vector
        normalized to one unit of total labelled inventory
        (``sum_s N_s * comp_s * f_s = 1``).
        """

        steady = self.steady_state()
        A, _, state_mask = self._build_label_operator(steady, gas_reservoir=False)
        _, _, vt = jnp.linalg.svd(A)
        raw = vt[-1]
        state_indices = jnp.flatnonzero(state_mask)
        amounts = steady.species_amounts[state_indices]
        comp = steady.label_composition[state_indices]
        weighted_sum = float(jnp.sum(raw * amounts * comp))
        if abs(weighted_sum) < _EPS:
            raise ValueError("label graph has no stationary distribution (disconnected)")
        # SVD eigenvectors carry an arbitrary sign; fix it so that the
        # normalized distribution has a positive weighted sum of +1.
        if weighted_sum < 0.0:
            raw = -raw
            weighted_sum = -weighted_sum
        raw = raw / weighted_sum
        full = jnp.zeros((int(state_mask.shape[0]),), dtype=float)
        return full.at[state_indices].set(raw)

    def run_switch(
        self,
        *,
        switch_fractions: Sequence[float] = (1.0,),
        final_time: float,
        num_points: int = 128,
        initial_label_fraction: float = 0.0,
        gas_reservoir: bool = False,
        rtol: float = 1.0e-6,
        atol: float = 1.0e-8,
    ) -> IsotopeSwitchProfile:
        """Integrate the label dynamics after the isotope switch.

        Parameters
        ----------
        switch_fractions:
            Post-switch labelled fraction of the ``label_species`` gas
            inventory; one transient per variant is integrated and vmap'ed.
        final_time:
            Integration horizon (s); long enough for the surface label
            fractions to relax to their new steady state.
        num_points:
            Number of recorded time points.
        initial_label_fraction:
            Pre-switch labelled fraction of every species (typically 0.0).
        gas_reservoir:
            ``False`` (default): closed cell — the total labelled inventory
            is conserved exactly after the switch and the fractions relax to
            the stationary distribution of the tracer graph.  ``True``: open
            reservoir — consumed gas is made up at the switched fraction and
            produced gas is drained at the pool fraction, so the product
            label fraction relaxes to the switched feed fraction (classic
            SSITKA limit).
        rtol, atol:
            Diffrax tolerance for the transient integrator.

        Returns
        -------
        :class:`IsotopeSwitchProfile` with per-variant labelled fractions and
        the total label inventory trajectory.
        """
        if final_time <= 0.0:
            raise ValueError("final_time must be > 0")
        variants = tuple(float(fraction) for fraction in switch_fractions)
        if not variants:
            raise ValueError("switch_fractions must be non-empty")
        if any(not 0.0 <= fraction <= 1.0 for fraction in variants):
            raise ValueError("switch_fractions must be in [0, 1]")
        if not 0.0 <= initial_label_fraction <= 1.0:
            raise ValueError("initial_label_fraction must be in [0, 1]")

        steady = self.steady_state()
        reservoir = bool(gas_reservoir)
        A, feed_coupling, state_mask = self._build_label_operator(steady, gas_reservoir=reservoir)
        state_indices = jnp.flatnonzero(state_mask)
        n_state = int(state_indices.shape[0])
        n_species = int(state_mask.shape[0])
        time = jnp.linspace(0.0, float(final_time), int(num_points))

        gas_index = int(self.model.network.species_names.index(self.label_species))
        base_f0 = jnp.full((n_state,), float(initial_label_fraction), dtype=float)
        variant_f0s = []
        variant_feed = []
        for fraction in variants:
            f0 = jnp.asarray(base_f0)
            position = int(jnp.argmax(state_indices == gas_index))
            f0 = f0.at[position].set(fraction)
            variant_f0s.append(f0)
            variant_feed.append(
                feed_coupling * float(fraction) if reservoir else jnp.zeros_like(feed_coupling)
            )
        f0_stack = jnp.stack(variant_f0s)
        feed_stack = jnp.stack(variant_feed)

        def integrate_variant(f0: jax.Array, feed: jax.Array) -> jax.Array:
            def rhs(_t: Any, f: Any, _args: Any) -> Any:
                return A @ f + feed

            solution = diffrax.diffeqsolve(
                diffrax.ODETerm(rhs),
                solver=diffrax.Kvaerno5(),
                t0=float(time[0]),
                t1=float(time[-1]),
                dt0=max(float(time[1] - time[0]), 1.0e-8),
                y0=f0,
                saveat=diffrax.SaveAt(ts=time),
                stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
                max_steps=262144,
            )
            return cast(jax.Array, solution.ys)

        state_trajectories = jax.vmap(integrate_variant)(f0_stack, feed_stack)
        full_trajectories = jnp.zeros((len(variants), int(num_points), n_species), dtype=float)
        full_trajectories = full_trajectories.at[:, :, state_indices].set(state_trajectories)
        amounts = steady.species_amounts
        comp = steady.label_composition
        inventory = jnp.sum(
            state_trajectories * amounts[state_indices] * comp[state_indices], axis=-1
        )
        return IsotopeSwitchProfile(
            time=time,
            label_fractions=full_trajectories,
            species=self.species_names,
            switch_fractions=variants,
            total_label_inventory=inventory,
            steady_state=steady,
        )


__all__ = [
    "IsotopeSteadyState",
    "IsotopeSwitchExperiment",
    "IsotopeSwitchProfile",
]
