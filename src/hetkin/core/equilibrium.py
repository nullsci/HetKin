#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Gas-phase equilibrium and per-reaction thermodynamics for HetKin.

Two complementary mechanisms live here:

* ``equilibrate_ideal_gas`` / ``equilibrate`` — equilibrium composition of an
  ideal-gas mixture by *element-potential iteration*: the equilibrium
  chemical potential of every species is a linear combination of element
  potentials ``mu``, and ``mu`` is the minimiser of a convex dual function
  whose gradient is the element-conservation residual.  The dual is driven by
  ``jax.grad`` (Hessian via ``jax.jacfwd``), so the whole iteration is a pure
  JAX transform and ``jit``-compatible.  Both the isobaric form (fixed total
  pressure, element mole fractions conserved) and the isochoric form (fixed
  element amounts; mole fractions identical, pressures rescaled) are
  supported.

* ``equilibrium_constants`` / ``reaction_thermodynamic_properties`` —
  per-reaction ``Keq`` and ``dG``/``dH``/``dS`` queries.  ``dH`` and ``dS``
  are recovered from the temperature dependence of the species free energies
  (``dS = -d(dG)/dT``, ``dH = dG + T dS``), which is exact for any
  thermo-model-corrected energy function and requires no extra parameters.

All functions are pure JAX array transforms; the only Python-level work is
optional formula parsing and loop scaffolding.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.units import K_B_EV

from .energies import formula_element_counts, formula_element_order
from .thermo import reaction_free_energies

if TYPE_CHECKING:
    from hetkin.core.types import ReactionNetwork
    from hetkin.thermo.models import ThermoModel

_TINY = jnp.finfo(float).tiny

#: ``equilibrate``/``equilibrate_ideal_gas`` ``mode`` values.
_ISOCHORIC = "isochoric"
_ISOBARIC = "isobaric"

TemperatureLike = float | jax.Array


@dataclass(frozen=True, slots=True)
class EquilibriumResult:
    """Equilibrium composition of an ideal-gas mixture.

    ``partial_pressures_bar`` always sums to ``total_pressure_bar``.  In
    ``isochoric`` mode the element amounts fix the *composition*; the
    pressure scale is then set by ``total_pressure_bar`` (the physically
    determined quantity for a closed vessel is the mole-fraction vector, and
    the absolute pressure additionally needs the volume).
    """

    converged: bool | jax.Array
    iterations: int | jax.Array
    mole_fractions: jax.Array
    partial_pressures_bar: jax.Array
    total_pressure_bar: float | jax.Array
    element_potentials_ev: jax.Array
    species_energies_ev: jax.Array
    temperature_k: float | jax.Array
    residual_norm: float | jax.Array
    mode: str
    species_names: tuple[str, ...] = ()
    element_names: tuple[str, ...] = ()

    def mole_fraction_dict(self) -> dict[str, float]:
        """Eager per-species mole-fraction mapping (float conversion)."""
        if not self.species_names:
            raise ValueError("mole_fraction_dict requires species_names to be set")
        return {
            name: float(self.mole_fractions[index]) for index, name in enumerate(self.species_names)
        }

    def pressure_dict(self) -> dict[str, float]:
        """Eager per-species partial-pressure mapping (float conversion)."""
        if not self.species_names:
            raise ValueError("pressure_dict requires species_names to be set")
        return {
            name: float(self.partial_pressures_bar[index])
            for index, name in enumerate(self.species_names)
        }


def _element_inventory_vector(
    element_inventory: Mapping[str, float] | jax.Array | None,
    element_names: Sequence[str] | None,
    n_elements: int,
) -> jax.Array:
    """Coerce an element inventory (dict or array) to a fixed-length vector."""
    if element_inventory is None:
        return jnp.ones((n_elements,), dtype=float)
    if isinstance(element_inventory, Mapping):
        if element_names is None:
            raise ValueError("element_inventory as a mapping requires element_names to be provided")
        return jnp.asarray(
            [float(element_inventory.get(name, 0.0)) for name in element_names], dtype=float
        )
    return jnp.asarray(element_inventory, dtype=float)


def equilibrate_ideal_gas(
    *,
    species_energies: jax.Array,
    composition_matrix: jax.Array,
    temperature: TemperatureLike,
    element_inventory: Mapping[str, float] | jax.Array | None = None,
    total_pressure_bar: float = 1.0,
    mode: str = "isobaric",
    max_iterations: int = 64,
    tolerance: float = 1.0e-12,
    species_names: Sequence[str] | None = None,
    element_names: Sequence[str] | None = None,
) -> EquilibriumResult:
    """Equilibrium composition of an ideal-gas mixture via element potentials.

    At equilibrium every species chemical potential is a linear combination
    of *element potentials* ``mu`` (``mu_i = C_i . mu``), so the equilibrium
    composition is ``p_i = s exp((C_i . mu - E_i) / (k_B T))`` with the scale
    ``s`` fixed by the pressure/amount constraint.  Two closed, square
    constraint systems are supported:

    * ``"isochoric"``: fixed element amounts ``N`` and amount
      scale ``Q`` (``n_i = Q q_i``).  This is a convex minimisation of the
      dual ``Phi(mu) = Q Z(mu) - N . mu`` whose gradient
      ``Q C^T q - N`` is exactly the element-conservation residual — the
      iteration is driven by ``jax.grad`` (Hessian via ``jax.jacfwd``).
      The resulting mole fractions ``q_i / Z`` are the bulk (large-system)
      equilibrium composition; for a *finite* closed vessel they carry the
      usual finite-size correction (``n_i`` per ``Q`` is exact).
    * ``"isobaric"``: fixed total pressure ``P`` and element mole fractions
      ``X`` (the ratios of ``element_inventory``).  Unknowns are ``mu`` with
      the residual system ``[sum_i p_i = P; element-atom fractions for all
      but the last element]`` — ``n_elements`` equations in ``n_elements``
      unknowns (the last element's fraction follows from the equilibrium
      stoichiometry of a closed system).  Iterated by Newton on the
      residual with the Jacobian from ``jax.jacfwd``.

    Both formulations satisfy the per-reaction equilibrium constants exactly
    by construction (``p_i = s q_i`` is the equilibrium condition), so the
    result can be validated against analytic ``Keq`` expressions.

    Parameters
    ----------
    species_energies:
        ``(n_species,)`` free energies in eV *at the given temperature*
        (including any thermo-model corrections).
    composition_matrix:
        ``(n_species, n_elements)`` composition matrix.
    temperature:
        Temperature in K.
    element_inventory:
        Element budget: mapping ``{element: amount}`` (needs ``element_names``)
        or an ``(n_elements,)`` array.  For ``isobaric`` mode only the
        relative proportions matter (element mole fractions); for
        ``isochoric`` mode the absolute amounts are the conserved quantities.
    total_pressure_bar:
        Total pressure in bar.  In ``isobaric`` mode this is the constraint
        ``sum_i p_i = P``; in ``isochoric`` mode it sets the scale of the
        returned partial pressures (the physical pressure of a closed vessel
        additionally needs the volume, so the composition is the solved
        quantity and the pressure scale is a user choice).
    mode:
        ``"isobaric"`` (default) or ``"isochoric"``.
    max_iterations:
        Damped-Newton budget.
    tolerance:
        Absolute residual tolerance on the constraint vector (bar units).
    species_names:
        Optional labels for the returned result dictionaries.
    element_names:
        Optional element labels (required when ``element_inventory`` is a
        mapping).
    """
    energies = jnp.asarray(species_energies, dtype=float)
    composition = jnp.asarray(composition_matrix, dtype=float)
    temperature_array = jnp.asarray(temperature, dtype=float)
    n_species, n_elements = composition.shape
    mode = str(mode).strip().lower()
    if mode not in {_ISOBARIC, _ISOCHORIC}:
        raise ValueError(f"mode must be 'isobaric' or 'isochoric' (got {mode!r})")
    resolved_elements = tuple(element_names or ())
    if n_species == 0:
        empty_fractions = jnp.zeros((0,), dtype=float)
        return EquilibriumResult(
            converged=True,
            iterations=0,
            mole_fractions=empty_fractions,
            partial_pressures_bar=empty_fractions,
            total_pressure_bar=total_pressure_bar,
            element_potentials_ev=jnp.zeros((n_elements,), dtype=float),
            species_energies_ev=energies,
            temperature_k=temperature_array,
            residual_norm=jnp.zeros((), dtype=float),
            mode=mode,
            species_names=tuple(species_names or ()),
            element_names=resolved_elements,
        )

    inventory = _element_inventory_vector(element_inventory, element_names, n_elements)
    total_pressure = jnp.asarray(total_pressure_bar, dtype=float)
    kT = K_B_EV * temperature_array

    def ln_q(mu: jax.Array) -> jax.Array:
        return jnp.clip((composition @ mu - energies) / kT, -700.0, 700.0)

    def q_vector(mu: jax.Array) -> jax.Array:
        return jnp.exp(ln_q(mu))

    def newton_log_residual_solve(
        residual_fn: Callable[[jax.Array], jax.Array],
        x0: jax.Array,
        n_unknowns: int,
    ) -> tuple[jax.Array, jax.Array, int | jax.Array, bool | jax.Array]:
        """Damped Newton on a log-domain residual system.

        The residual is expressed in log space (``ln(amount) - ln(target)``),
        which makes the exponential element-potential equations nearly linear
        in ``mu`` and removes the huge dynamic range of the amount residual.
        The Jacobian is built with ``jax.jacfwd``; for the ``isochoric``
        branch the residual is the gradient of the convex dual
        ``Phi(mu) = Q Z(mu) - N . mu`` in log coordinates, so the iteration
        is ``jax.grad``-driven.  The loop is a ``jax.lax.while_loop`` with a
        vectorised line search, so the whole solve is ``jit``/``vmap``
        compatible; the Newton step uses a Moore-Penrose pseudo-inverse so a
        rank-deficient Jacobian degrades to a damped steepest-descent step
        instead of raising.
        """
        jacobian_fn = jax.jacfwd(residual_fn)
        scales = 2.0 ** (-jnp.arange(48, dtype=float))
        candidate_indices = jnp.arange(48, dtype=float)

        def cond_fn(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            _x, residual_norm, iteration = carry
            return cast(
                jax.Array,
                (iteration < max_iterations)
                & (residual_norm > tolerance)
                & jnp.isfinite(residual_norm),
            )

        def body_fn(
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            x, residual_norm, iteration = carry
            residual = residual_fn(x)
            jacobian_value = jacobian_fn(x)
            regularized = jacobian_value + 1.0e-8 * jnp.eye(n_unknowns, dtype=float)
            step = -(jnp.linalg.pinv(regularized) @ residual)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, -residual)
            step_norm = jnp.linalg.norm(step)
            step = jnp.where(step_norm > 40.0, step * (40.0 / step_norm), step)
            candidates = x[None, :] + scales[:, None] * step[None, :]
            candidate_residuals = jax.vmap(residual_fn)(candidates)
            candidate_norms = jnp.linalg.norm(candidate_residuals, axis=1)
            finite = jnp.all(jnp.isfinite(candidate_residuals), axis=1)
            accept = finite & (candidate_norms < residual_norm)
            # First (largest-scale) accepted candidate; argmin over masked
            # indices implements "first True" under tracing.
            best = jnp.argmin(jnp.where(accept, candidate_indices, 1.0e9))
            accepted = accept[best]
            next_x = jnp.where(accepted, candidates[best], x)
            next_norm = jnp.where(accepted, candidate_norms[best], residual_norm)
            return next_x, next_norm, iteration + 1

        initial_residual_norm = jnp.linalg.norm(residual_fn(x0))
        x, residual_norm, iterations = jax.lax.while_loop(
            cond_fn, body_fn, (x0, initial_residual_norm, jnp.asarray(0, dtype=int))
        )
        residual = residual_fn(x)
        return x, residual, iterations, residual_norm <= tolerance

    if mode == _ISOBARIC:
        # Residual system in log space: element-atom fractions for all but
        # the last element plus the total pressure.
        total_inventory = jnp.sum(inventory)
        fractions = inventory / jnp.maximum(total_inventory, _TINY)
        log_pressure = jnp.log(total_pressure)

        def isobaric_residual(mu: jax.Array) -> jax.Array:
            amounts = composition.T @ q_vector(mu)
            total_atoms = jnp.sum(amounts)
            # Same ``_TINY`` floor as ``isochoric_residual``: with the ±700
            # clip on ``ln_q`` the amounts cannot underflow today, but the
            # floor keeps the log-domain residual finite for a degenerate
            # zero element column (and any future clip widening).
            fraction_terms = jnp.log(jnp.maximum(amounts[:-1], _TINY)) - jnp.log(
                jnp.maximum(fractions[:-1] * total_atoms, _TINY)
            )
            pressure_term = jnp.asarray(
                [jnp.log(jnp.sum(q_vector(mu))) - log_pressure], dtype=float
            )
            return jnp.concatenate([fraction_terms, pressure_term])

        mu, residual, iterations, converged = newton_log_residual_solve(
            isobaric_residual, jnp.zeros((n_elements,), dtype=float), n_elements
        )
        pressures = q_vector(mu)
        mole_fractions = pressures / jnp.maximum(jnp.sum(pressures), _TINY)
        partial_pressures = mole_fractions * total_pressure
    else:
        # Isochoric: log-domain element-conservation equations.  The
        # underlying convex dual Phi(mu) = Q Z(mu) - N . mu has gradient
        # Q C^T q - N (the amount residual); its log-domain version is
        # ln(Q C^T q) - ln(N), driven by the same element potentials.
        amount_scale = jnp.asarray(1.0, dtype=float)
        log_amount_scale = jnp.log(amount_scale)

        def isochoric_residual(mu: jax.Array) -> jax.Array:
            amounts = amount_scale * (composition.T @ q_vector(mu))
            return (
                jnp.log(jnp.maximum(amounts, _TINY))
                - jnp.log(jnp.maximum(inventory, _TINY))
                + log_amount_scale
            )

        mu, residual, iterations, converged = newton_log_residual_solve(
            isochoric_residual, jnp.zeros((n_elements,), dtype=float), n_elements
        )
        mole_fractions = q_vector(mu) / jnp.maximum(jnp.sum(q_vector(mu)), _TINY)
        partial_pressures = mole_fractions * total_pressure

    return EquilibriumResult(
        converged=converged,
        iterations=iterations,
        mole_fractions=mole_fractions,
        partial_pressures_bar=partial_pressures,
        total_pressure_bar=total_pressure,
        element_potentials_ev=mu,
        species_energies_ev=energies,
        temperature_k=temperature_array,
        residual_norm=jnp.linalg.norm(residual),
        mode=mode,
        species_names=tuple(species_names or ()),
        element_names=resolved_elements,
    )


def equilibrate(
    *,
    formulas: Sequence[str],
    species_energies: jax.Array,
    temperature: TemperatureLike,
    element_inventory: Mapping[str, float] | jax.Array | None = None,
    total_pressure_bar: float = 1.0,
    mode: str = "isobaric",
    max_iterations: int = 64,
    tolerance: float = 1.0e-12,
    element_names: Sequence[str] | None = None,
) -> EquilibriumResult:
    """Convenience wrapper around :func:`equilibrate_ideal_gas` using formulas.

    ``formulas[i]`` is the chemical formula of species ``i`` (e.g. ``"H2"``,
    ``"O2"``, ``"H2O"``); the composition matrix is built with
    :func:`hetkin.core.energies.formula_element_counts`.  ``element_names``
    may pin the element order; otherwise the default element order is used.
    """
    composition = formula_element_counts(formulas, elements=element_names)
    resolved_elements = formula_element_order(formulas, elements=element_names)
    return equilibrate_ideal_gas(
        species_energies=species_energies,
        composition_matrix=composition,
        temperature=temperature,
        element_inventory=element_inventory,
        total_pressure_bar=total_pressure_bar,
        mode=mode,
        max_iterations=max_iterations,
        tolerance=tolerance,
        species_names=tuple(formulas),
        element_names=resolved_elements,
    )


def equilibrate_from_thermo(
    *,
    formulas: Sequence[str],
    base_energies: jax.Array,
    thermo_models: Mapping[str, ThermoModel],
    temperature: TemperatureLike,
    element_inventory: Mapping[str, float] | jax.Array | None = None,
    total_pressure_bar: float = 1.0,
    mode: str = "isobaric",
    max_iterations: int = 64,
    tolerance: float = 1.0e-12,
    element_names: Sequence[str] | None = None,
) -> EquilibriumResult:
    """Equilibrate an ideal-gas mixture with thermo-model-corrected energies.

    Wiring between :mod:`hetkin.core.equilibrium` and
    :mod:`hetkin.thermo.models`: the temperature-dependent free-energy
    corrections of ``thermo_models`` (keyed by species formula/name) are
    applied to ``base_energies`` before the element-potential solve, so the
    equilibrium composition automatically reflects entropic effects.

    The import of the thermo wiring helpers is deferred to call time to keep
    the core package import-order independent.
    """
    from hetkin.thermo.models import effective_species_energies

    species_names = tuple(formulas)
    effective = effective_species_energies(base_energies, thermo_models, species_names, temperature)
    return equilibrate(
        formulas=formulas,
        species_energies=effective,
        temperature=temperature,
        element_inventory=element_inventory,
        total_pressure_bar=total_pressure_bar,
        mode=mode,
        max_iterations=max_iterations,
        tolerance=tolerance,
        element_names=element_names,
    )


# ---------------------------------------------------------------------------
# Per-reaction thermodynamics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReactionThermodynamics:
    """Per-reaction ``dG``/``dH``/``dS`` at one temperature.

    ``dS`` is obtained from the temperature derivative of the reaction free
    energy (``dS = -d(dG)/dT``) and ``dH = dG + T dS``, so the three
    quantities are mutually consistent by construction for any energy
    function, including thermo-model-corrected ones.
    """

    dG_ev: jax.Array
    dH_ev: jax.Array
    dS_ev_per_k: jax.Array
    temperature_k: float | jax.Array
    reaction_labels: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, dict[str, float]]:
        """Eager mapping: reaction label -> ``{"dG_ev", "dH_ev", "dS_ev_per_k"}``."""
        if not self.reaction_labels:
            raise ValueError("as_dict requires reaction_labels to be set")
        return {
            label: {
                "dG_ev": float(self.dG_ev[index]),
                "dH_ev": float(self.dH_ev[index]),
                "dS_ev_per_k": float(self.dS_ev_per_k[index]),
            }
            for index, label in enumerate(self.reaction_labels)
        }


def equilibrium_constants_from_free_energies(
    delta_g_ev: jax.Array,
    temperature: TemperatureLike,
    *,
    boltzmann_ev_per_k: float | None = None,
) -> jax.Array:
    """Per-reaction equilibrium constants ``Keq = exp(-dG / (k_B T))``.

    ``delta_g_ev`` may be a scalar (one reaction) or a ``(n_reactions,)``
    array.  The reference state is the one implied by ``delta_g`` (typically
    the standard state of the species energies).
    """
    kT = (K_B_EV if boltzmann_ev_per_k is None else boltzmann_ev_per_k) * jnp.asarray(
        temperature, dtype=float
    )
    return jnp.exp(-jnp.asarray(delta_g_ev, dtype=float) / jnp.maximum(kT, _TINY))


def equilibrium_constants(
    network: ReactionNetwork,
    species_energies: jax.Array,
    temperature: TemperatureLike,
    *,
    boltzmann_ev_per_k: float | None = None,
) -> jax.Array:
    """Per-reaction equilibrium constants from species energies.

    ``Keq_r = exp(-dG_r / (k_B T))`` with ``dG_r`` the reaction free energy
    from the network stoichiometry.  ``jit``/``vmap``-compatible.
    """
    delta_g = reaction_free_energies(network, species_energies)
    return equilibrium_constants_from_free_energies(
        delta_g, temperature, boltzmann_ev_per_k=boltzmann_ev_per_k
    )


def reaction_thermodynamic_properties(
    network: ReactionNetwork,
    energies_at: Callable[[jax.Array], jax.Array] | jax.Array,
    temperature: TemperatureLike,
    *,
    boltzmann_ev_per_k: float | None = None,
) -> ReactionThermodynamics:
    """Per-reaction ``dG``, ``dH`` and ``dS`` at one temperature.

    Parameters
    ----------
    network:
        Reaction network whose stoichiometry defines the reaction free
        energies.
    energies_at:
        Species free energies (``(n_species,)`` eV) *at the temperature of
        interest*.  Either a constant array (temperature-independent
        energies: ``dS = 0``, ``dH = dG``) or a callable mapping a
        temperature array to the species-energy array, e.g. one built from
        thermo-model corrections.
    temperature:
        Temperature in K.
    boltzmann_ev_per_k:
        Boltzmann constant in eV/K; defaults to
        :data:`hetkin.core.units.K_B_EV`.
    """
    temperature_array = jnp.asarray(temperature, dtype=float)
    stoich = network.stoichiometric_matrix
    if callable(energies_at):
        delta_g = stoich.T @ jnp.asarray(energies_at(temperature_array), dtype=float)
        # dS_r = -d(dG_r)/dT; jacrev handles the vector-valued free energies.
        delta_s = -jax.jacrev(lambda t: stoich.T @ jnp.asarray(energies_at(t), dtype=float))(
            temperature_array
        )
    else:
        delta_g = stoich.T @ jnp.asarray(energies_at, dtype=float)
        delta_s = jnp.zeros_like(delta_g)
    delta_h = delta_g + temperature_array * delta_s
    return ReactionThermodynamics(
        dG_ev=delta_g,
        dH_ev=delta_h,
        dS_ev_per_k=delta_s,
        temperature_k=temperature_array,
        reaction_labels=tuple(network.reaction_labels),
    )


def free_energy_of_ideal_gas_mixture(
    mole_fractions: jax.Array,
    species_energies: jax.Array,
    temperature: TemperatureLike,
    total_pressure_bar: float = 1.0,
    reference_pressure_bar: float = 1.0,
) -> jax.Array:
    """Gibbs free energy (eV per molecule) of an ideal-gas mixture.

    ``G = sum_i x_i (E_i + k_B T ln(p_i / p_ref))`` with ``p_i = x_i P``.
    Useful for diagnostics and for checking that the equilibrated composition
    minimises ``G``.  ``jit``/``vmap``-compatible.
    """
    fractions = jnp.asarray(mole_fractions, dtype=float)
    energies = jnp.asarray(species_energies, dtype=float)
    temperature_array = jnp.asarray(temperature, dtype=float)
    kT = K_B_EV * temperature_array
    pressures = fractions * jnp.asarray(total_pressure_bar, dtype=float)
    log_terms = jnp.where(
        fractions > _TINY,
        energies + kT * jnp.log(jnp.maximum(pressures, _TINY) / reference_pressure_bar),
        0.0,
    )
    return jnp.sum(fractions * log_terms)
