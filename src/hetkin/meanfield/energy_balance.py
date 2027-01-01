#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Shared energy balance utilities for non-isothermal reactor models.

All functions are JAX-differentiable (jit/vmap compatible).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from hetkin.core.units import GAS_CONSTANT_J

if TYPE_CHECKING:
    import jax

    from hetkin.thermo.models import ThermoModel

# Stefan-Boltzmann constant [W m^-2 K^-4]
_STEFAN_BOLTZMANN: float = 5.670374419e-8


def gas_mixture_heat_capacity(
    thermo_models: dict[str, ThermoModel],
    mole_fractions: jax.Array,
    species_names: tuple[str, ...],
    temperature: jax.Array,
) -> jax.Array:
    """Mole-fraction-weighted Cp_mix in J/(mol*K).

    Parameters
    ----------
    thermo_models:
        Mapping from species name to a thermo model with ``cp_j_mol_k_jax``.
    mole_fractions:
        1-D array of gas mole fractions aligned with *species_names*.
    species_names:
        Ordered tuple of gas species names matching *mole_fractions*.
    temperature:
        Scalar temperature in K.

    Returns
    -------
    Scalar Cp_mix [J/(mol*K)].
    """
    cp_mix = jnp.zeros((), dtype=float)
    for idx, name in enumerate(species_names):
        model = thermo_models.get(name)
        if model is not None and hasattr(model, "cp_j_mol_k_jax"):
            cp_i = model.cp_j_mol_k_jax(temperature)
        else:
            # Fallback: ideal monoatomic gas 5/2 R
            cp_i = jnp.asarray(2.5 * GAS_CONSTANT_J, dtype=float)
        cp_mix = cp_mix + mole_fractions[idx] * cp_i
    return cp_mix


def heat_of_reaction(
    stoichiometric_matrix: jax.Array,
    thermo_models: dict[str, ThermoModel],
    species_names: tuple[str, ...],
    temperature: jax.Array,
) -> jax.Array:
    """Per-reaction enthalpy of reaction DeltaH_rxn(T) in J/mol.

    Parameters
    ----------
    stoichiometric_matrix:
        Shape ``(n_species, n_reactions)`` net stoichiometric matrix.
    thermo_models:
        Species thermo models with ``h_j_mol_jax`` method.
    species_names:
        Ordered species names matching rows of *stoichiometric_matrix*.
    temperature:
        Scalar temperature in K.

    Returns
    -------
    1-D array of shape ``(n_reactions,)`` with DeltaH [J/mol] per reaction.
    """
    h_species = jnp.zeros((len(species_names),), dtype=float)
    for idx, name in enumerate(species_names):
        model = thermo_models.get(name)
        if model is not None and hasattr(model, "h_j_mol_jax"):
            h_species = h_species.at[idx].set(model.h_j_mol_jax(temperature))
    # DeltaH_j = sum_i nu_ij * H_i(T)
    return stoichiometric_matrix.T @ h_species


def energy_source_term(
    net_rates: jax.Array,
    reaction_enthalpies: jax.Array,
    h_coeff: float | jax.Array,
    wall_temp: float | jax.Array,
    gas_temp: jax.Array,
    *,
    radiation_emissivity: float | None = None,
    radiation_view_factor: float | None = None,
) -> jax.Array:
    """Total volumetric heat source Q [W or W/m^3 depending on caller scaling].

    Q = -sum(r_j * DeltaH_j) + h * (T_wall - T_gas) + Q_rad

    Parameters
    ----------
    net_rates:
        Per-reaction net rates (1/s per site or mol/s).
    reaction_enthalpies:
        Per-reaction DeltaH in J/mol.
    h_coeff:
        Convective heat transfer coefficient times area/volume [W/K].
    wall_temp:
        Wall or ambient temperature [K].
    gas_temp:
        Current gas temperature [K].
    radiation_emissivity:
        Surface emissivity (0-1). ``None`` disables radiation.
    radiation_view_factor:
        Geometric view factor times area [m^2]. ``None`` disables radiation.

    Returns
    -------
    Scalar total heat source Q.
    """
    q_rxn = -jnp.sum(net_rates * reaction_enthalpies)
    q_conv = jnp.asarray(h_coeff, dtype=float) * (jnp.asarray(wall_temp, dtype=float) - gas_temp)
    q_total = q_rxn + q_conv

    if radiation_emissivity is not None and radiation_view_factor is not None:
        eps = jnp.asarray(radiation_emissivity, dtype=float)
        fA = jnp.asarray(radiation_view_factor, dtype=float)
        t_w = jnp.asarray(wall_temp, dtype=float)
        q_rad = eps * _STEFAN_BOLTZMANN * fA * (t_w**4 - gas_temp**4)
        q_total = q_total + q_rad

    return q_total
