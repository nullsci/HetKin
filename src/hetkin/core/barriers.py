#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Coverage-dependent activation barriers and rate constants.

This module hosts the "core rate families" that the unified rate-family
dispatch (:mod:`hetkin.core.rates`) assembles into compiled rate functions:

- :func:`coverage_shifted_activation_energy` and
  :func:`coverage_dependent_rate_constants`: the coverage-dependent
  Arrhenius family with per-species ``a/E/m`` terms,

    k = A * T^b * exp(-(Ea + sum_k E_k * theta_k) / RT)
        * prod_k 10^(a_k * theta_k) * theta_k^(m_k)

- :func:`blowers_masel_rate_constants`: the Blowers-Masel enthalpy-scaled
  barrier family (the barrier kernel :func:`blowers_masel_barrier` itself is
  re-exported from :mod:`hetkin.core.blowers_masel` to keep a single source).

All kernels are pure JAX: ``jit``- and ``vmap``-compatible and differentiable
with respect to every argument (sensitivity / jax.grad smoke tests live in
``tests/test_core/test_rate_families.py``).  No Python control flow is applied
to traced values.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.units import K_B_EV

from .blowers_masel import blowers_masel_barrier  # noqa: F401  (re-export)

__all__ = [
    "blowers_masel_barrier",
    "blowers_masel_rate_constants",
    "coverage_dependent_rate_constants",
    "coverage_shifted_activation_energy",
]

_LN10 = jnp.log(10.0)


def coverage_shifted_activation_energy(
    base_activation_ev: jax.Array,
    coverage_energy_ev: jax.Array,
    coverages: jax.Array,
) -> jax.Array:
    """Effective activation energy shifted by per-species coverage terms.

    .. math::

        E_\\mathrm{eff} = E_a + \\sum_k E_k \\, \\theta_k

    Parameters
    ----------
    base_activation_ev : jax.Array
        Intrinsic activation energy, shape ``(n_reactions,)``.
    coverage_energy_ev : jax.Array
        Per-(reaction, species) coverage-energy coefficients ``E_k``,
        shape ``(n_reactions, n_species)``.
    coverages : jax.Array
        Species coverages, shape ``(n_species,)``.

    Returns
    -------
    jax.Array
        Effective activation energy, shape ``(n_reactions,)``.
    """
    return base_activation_ev + coverage_energy_ev @ coverages


def coverage_dependent_rate_constants(
    prefactor: jax.Array,
    temperature_exponent: jax.Array,
    base_activation_ev: jax.Array,
    coverage_energy_ev: jax.Array,
    coverage_alpha: jax.Array,
    coverage_exponent: jax.Array,
    coverages: jax.Array,
    temperature: jax.Array,
    boltzmann_ev_per_k: float | jax.Array = K_B_EV,
) -> jax.Array:
    """Coverage-dependent rate constants (``a/E/m`` trinomial).

    .. math::

        k = A\\,T^b \\exp\\left(-\\frac{E_a + \\sum_k E_k \\theta_k}{R T}\\right)
            \\prod_k 10^{a_k \\theta_k}\\, \\theta_k^{m_k}

    The ``10^{a_k \\theta_k}`` factor is evaluated as
    ``exp(a_k * theta_k * ln(10))`` so the kernel stays fully differentiable.
    ``theta_k^m_k`` follows NumPy semantics: ``0.0 ** 0.0 == 1.0`` and
    ``0.0 ** m == 0.0`` for ``m > 0``, so zero coverage of a species with
    ``m_k = 0`` contributes a factor of one, while ``m_k > 0`` correctly
    shuts the rate off at zero coverage.

    Parameters
    ----------
    prefactor : jax.Array
        Arrhenius pre-exponential factors ``A``, shape ``(n_reactions,)``.
    temperature_exponent : jax.Array
        Temperature exponents ``b``, shape ``(n_reactions,)``.
    base_activation_ev : jax.Array
        Intrinsic activation energies ``Ea``, shape ``(n_reactions,)``.
    coverage_energy_ev : jax.Array
        Coverage-energy coefficients ``E_k``,
        shape ``(n_reactions, n_species)``.
    coverage_alpha : jax.Array
        Log-10 coverage coefficients ``a_k``,
        shape ``(n_reactions, n_species)``.
    coverage_exponent : jax.Array
        Coverage exponents ``m_k`` (must be >= 0),
        shape ``(n_reactions, n_species)``.
    coverages : jax.Array
        Species coverages, shape ``(n_species,)``.
    temperature : jax.Array
        Temperature in kelvin (scalar or broadcastable).
    boltzmann_ev_per_k : float | jax.Array
        Boltzmann constant in eV/K (default :data:`hetkin.core.units.K_B_EV`).

    Returns
    -------
    jax.Array
        Rate constants, shape ``(n_reactions,)``.
    """
    theta = coverages[None, :]
    effective_activation = coverage_shifted_activation_energy(
        base_activation_ev, coverage_energy_ev, coverages
    )
    safe_temperature = jnp.maximum(temperature, jnp.finfo(float).tiny)
    log10_factor = coverage_alpha * theta  # sum_k a_k * theta_k
    # ``theta^m`` evaluated as ``exp(m * ln(theta))`` with a floored argument:
    # this is exact for positive coverage, yields ``0^m -> 0`` for ``m > 0``
    # and ``0^0 = 1``, and - unlike ``jnp.power`` - keeps the gradient finite
    # at exactly zero coverage (``jnp.power(0, 0)`` backpropagates NaN).
    theta_power = jnp.exp(coverage_exponent * jnp.log(jnp.maximum(theta, jnp.finfo(float).tiny)))
    coverage_factor = jnp.prod(jnp.exp(_LN10 * log10_factor) * theta_power, axis=-1)
    arrhenius = (
        prefactor
        * jnp.power(safe_temperature, temperature_exponent)
        * jnp.exp(-effective_activation / (boltzmann_ev_per_k * safe_temperature))
    )
    return arrhenius * coverage_factor


def blowers_masel_rate_constants(
    prefactor: jax.Array,
    temperature_exponent: jax.Array,
    intrinsic_barrier: jax.Array,
    bond_energy: jax.Array | None,
    delta_h: jax.Array,
    temperature: jax.Array,
    boltzmann_ev_per_k: float | jax.Array = K_B_EV,
) -> jax.Array:
    """Blowers-Masel enthalpy-scaled rate constants.

    .. math::

        k = A\\,T^b \\exp\\left(-\\frac{E_a^{BM}(\\Delta H)}{R T}\\right)

    with the Blowers-Masel barrier from
    :func:`blowers_masel_barrier` (correct extremes: ``E_a = 0`` for very
    exothermic steps, ``E_a = \\Delta H`` for very endothermic steps).

    Parameters
    ----------
    prefactor : jax.Array
        Pre-exponential factors ``A``, shape ``(n_reactions,)``.
    temperature_exponent : jax.Array
        Temperature exponents ``b``, shape ``(n_reactions,)``.
    intrinsic_barrier : jax.Array
        Intrinsic (``dH = 0``) barriers ``E0``, shape ``(n_reactions,)``.
    bond_energy : jax.Array | None
        Bond dissociation energies ``w``, shape ``(n_reactions,)``; defaults
        to ``2 * E0`` per reaction when ``None``.
    delta_h : jax.Array
        Reaction enthalpy (free-energy proxy) ``dH``,
        shape ``(n_reactions,)``.
    temperature : jax.Array
        Temperature in kelvin (scalar or broadcastable).
    boltzmann_ev_per_k : float | jax.Array
        Boltzmann constant in eV/K.

    Returns
    -------
    jax.Array
        Rate constants, shape ``(n_reactions,)``.
    """
    barriers = blowers_masel_barrier(intrinsic_barrier, delta_h, bond_energy)
    safe_temperature = jnp.maximum(temperature, jnp.finfo(float).tiny)
    return (
        prefactor
        * jnp.power(safe_temperature, temperature_exponent)
        * jnp.exp(-barriers / (boltzmann_ev_per_k * safe_temperature))
    )
