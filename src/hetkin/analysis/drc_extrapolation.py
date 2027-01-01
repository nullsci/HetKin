#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Integrated-rate-control (IRC) static DRC extrapolation over descriptor grids.

Campbell's integrated rate control relates the rate at a perturbed
thermodynamic state to the reference rate through the precomputed
thermodynamic DRC:

    ln(r / r_ref) = sum_i X_TDRC,i * (ln K_i - ln K_i,ref)

where ``X_TDRC,i`` comes from :func:`hetkin.analysis.thermodynamic_degree_rate_control`
(see :mod:`hetkin.analysis.drc`).  Under a descriptor grid that shifts the
standard free energy of species ``j`` by ``delta_j``, the equilibrium constant
of step ``i`` changes by

    ln K_i' - ln K_i,ref = -(1/kT) sum_j nu_ij delta_j

with ``nu_ij`` the stoichiometric coefficient (products minus reactants) of
species ``j`` in step ``i``, so

    r(grid) = r_ref * exp( - sum_i X_TDRC,i * (sum_j nu_ij delta_j) / kT )

Only reversible steps contribute (an irreversible step has no equilibrium
constant to perturb and is untouched).  The evaluation is a closed form over
the grid, vectorized with ``jax.vmap`` — no steady-state solves, so descriptor
sweeps of thousands of grid points are cheap once the DRC is known.

The reference re-solve that realizes the same thermodynamic perturbation is
the paired constant transformation of
:func:`equilibrium_perturbed_parameters` (the same pairing the TDRC integrates
over), so the first-order IRC extrapolation and the re-solved steady state
agree up to the nonlinear response of the mechanism.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters

from .drc import _apply_equilibrium_shift, thermodynamic_degree_rate_control
from .sensitivity import (
    _K_B_EV,
    _resolve_gas_pressures,
    _resolve_runtime_parameters,
    _resolve_temperature,
    _solve_steady_state_robust,
)

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel


def equilibrium_perturbed_parameters(
    model: MicrokineticModel,
    species_energy_shifts: jax.Array | Sequence[float],
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
) -> ThermoKineticParameters:
    """Realize a species-energy shift as the paired constant transformation.

    For every reversible step, the equilibrium constant is changed by
    ``exp(-d G_i / kT)`` with ``d G_i = sum_j nu_ij shift_j`` (stoichiometric
    coefficients of the species-energy shifts), applied as the same paired
    constant transformation the TDRC integrates over: the forward pre-factor
    scales by ``exp(d ln K_i / 2)`` and the reverse pre-factor by
    ``exp(-d ln K_i / 2)``.  This rate-level transformation also works when the
    reverse activation energy is the ``NaN`` detailed-balance sentinel.
    Irreversible steps (no equilibrium constant) are untouched, matching
    :func:`integrated_rate_control_extrapolation`.  Re-solving the model with
    the returned parameters reproduces the thermodynamic perturbation that the
    extrapolation predicts at first order.
    """

    temperature = _resolve_temperature(model, temperature)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    shifts = jnp.asarray(species_energy_shifts, dtype=float)
    if shifts.shape != (model.network.n_species,):
        raise ValueError(
            "species_energy_shifts must have shape (n_species,) = "
            f"{(model.network.n_species,)} for this model, got {shifts.shape}"
        )
    d_g = shifts @ model.network.stoichiometric_matrix  # (n_reactions,)
    kT = _K_B_EV * temperature
    d_ln_k = -d_g / kT
    reversible = jnp.asarray(model.network.reversible_mask, dtype=float)
    if bool(jnp.any(jnp.abs(d_ln_k * (1.0 - reversible)) > 1.0e-12)):
        raise ValueError("species energy shifts cannot target irreversible reaction equilibria")

    return _apply_equilibrium_shift(
        parameters,
        species_shift=shifts,
        desired_delta_ln_k=d_ln_k * reversible,
        kT=kT,
        network=model.network,
    )


def integrated_rate_control_extrapolation(
    model: MicrokineticModel,
    species_energy_shifts: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
    target_reaction: str | None = None,
    drc: Mapping[str, float] | None = None,
    reference_rate: float | None = None,
) -> jax.Array:
    """Cheap rate extrapolation over a descriptor grid via precomputed TDRC.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    species_energy_shifts:
        Array of shape ``(n_grid, n_species)`` with the standard free-energy
        shift (eV) of each species at every grid point.
    parameters:
        Optional runtime parameters; defaults to ``model.build_runtime_parameters``.
    temperature:
        Overrides the model temperature (K).
    gas_partial_pressures:
        Overrides the gas partial pressures (bar).
    initial_guess:
        Initial coverage guess for the steady-state solve.
    target_reaction:
        Reaction whose net rate is extrapolated; defaults to the first
        reaction in network order.
    drc:
        Precomputed thermodynamic DRC mapping (label -> X_TDRC).  When None
        it is computed from the model at the reference operating point.
    reference_rate:
        Reference net rate (s^-1); when None it is computed by a steady-state
        solve at the reference parameters.

    Returns
    -------
    jax.Array
        Extrapolated rates, shape ``(n_grid,)``.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    shifts = jnp.asarray(species_energy_shifts, dtype=float)
    if shifts.ndim != 2 or shifts.shape[1] != model.network.n_species:
        raise ValueError(
            "species_energy_shifts must have shape (n_grid, n_species) = "
            f"(*, {model.network.n_species}) for this model, got {shifts.shape}"
        )

    if reference_rate is None:
        labels = tuple(model.network.reaction_labels)
        target_idx = labels.index(target_reaction) if target_reaction else 0
        theta_ss = _solve_steady_state_robust(
            model,
            parameters=parameters,
            temperature=temperature,
            gas_pressures=gas_pressures,
            initial_guess=initial_guess,
        )
        rates = model.net_rates_array(
            theta_ss,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        reference_rate = float(rates[target_idx])

    if drc is None:
        drc = thermodynamic_degree_rate_control(
            model,
            parameters=parameters,
            target_reaction=target_reaction,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            initial_guess=initial_guess,
        )
    labels = tuple(model.network.reaction_labels)
    x_vector = jnp.asarray([float(drc[label]) for label in labels], dtype=float)
    reversible = jnp.asarray(model.network.reversible_mask, dtype=float)

    kT = _K_B_EV * temperature
    stoich = model.network.stoichiometric_matrix  # (n_species, n_reactions)
    d_g = shifts @ stoich  # (n_grid, n_reactions)
    d_ln_k = -d_g / kT
    d_ln_k = d_ln_k * reversible[None, :]  # irreversible steps: no K to perturb

    def extrapolate_point(d_ln_k_point: jax.Array) -> jax.Array:
        return reference_rate * jnp.exp(jnp.sum(d_ln_k_point * x_vector))

    return jax.vmap(extrapolate_point)(d_ln_k)
