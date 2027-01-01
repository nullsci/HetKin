#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Sticking coefficient to rate constant conversion and Motz-Wise correction.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.units import (
    ATOMIC_MASS_UNIT_KG as _AMU_KG,
    AVOGADRO_PER_MOL as _N_AV,
    K_B_EV,
    K_B_J as _K_B_J,
    PLANCK_J_S as _PLANCK_J_S,
)

# Physical constants
_BAR_TO_PA = 1.0e5  # Pa/bar  (1 bar in pascals)
_K_B_EV_PER_K = K_B_EV  # eV/K  (Boltzmann constant)


def _validate_sticking_inputs(*, mass_amu: float, site_density_mol_m2: float) -> None:
    """Validate the scalar inputs shared by the sticking conversion helpers."""
    if not isinstance(mass_amu, (int, float)) or mass_amu <= 0.0:
        raise ValueError(f"mass_amu must be a positive number, got {mass_amu!r}")
    if not isinstance(site_density_mol_m2, (int, float)) or site_density_mol_m2 <= 0.0:
        raise ValueError(
            f"site_density_mol_m2 must be a positive number, got {site_density_mol_m2!r}"
        )


def sticking_to_rate_constant(
    sticking_coefficient: float | jax.Array,
    *,
    temperature: float | jax.Array,
    mass_amu: float,
    site_density_mol_m2: float = 2.49e-5,
    motz_wise: bool = False,
) -> jax.Array:
    """Convert a sticking coefficient to an Arrhenius-equivalent rate constant.

    The Hertz-Knudsen relation gives the impingement flux per unit area as
    ``Z = P / sqrt(2 pi m k_B T)`` with the gas pressure in Pa.  Dividing by
    the surface site density, multiplying by the sticking probability, and
    expressing the pressure in bar yields a per-site rate constant:

        k = S0 * bar_to_pa / (Gamma * N_Av * sqrt(2 pi m k_B T))

    with ``bar_to_pa = 1e5``.  The gas pressure is therefore taken in **bar**
    and the returned rate constant is in **s^-1 bar^-1**: the adsorption rate
    is ``r = k * P_gas`` with ``P_gas`` in bar.  This matches the convention
    of :func:`hetkin.thermo.kinetics.sticking_prefactor`.

    When *motz_wise* is ``True`` the Motz-Wise correction is applied::

        k_MW = k / (1 - S0 / 2)

    Parameters
    ----------
    sticking_coefficient:
        Dimensionless sticking probability (0 to 1).
    temperature:
        Temperature in kelvin.
    mass_amu:
        Molecular mass of the adsorbing gas species in atomic mass units.
    site_density_mol_m2:
        Total surface site density in mol/m^2.  Default 2.49e-5 (typical Pt(111)).
    motz_wise:
        If ``True``, apply the Motz-Wise high-coverage correction.

    Returns
    -------
    jax.Array
        Rate constant per unit gas pressure in ``s^-1 bar^-1``.
    """
    _validate_sticking_inputs(mass_amu=mass_amu, site_density_mol_m2=site_density_mol_m2)
    mass_kg = mass_amu * _AMU_KG
    gamma_sites_m2 = site_density_mol_m2 * _N_AV

    s0 = jnp.asarray(sticking_coefficient, dtype=float)
    t = jnp.asarray(temperature, dtype=float)

    # Z / P = 1 / sqrt(2 pi m k_B T) per pascal; multiply by bar_to_pa for bar.
    denominator = jnp.sqrt(2.0 * jnp.pi * mass_kg * _K_B_J * t)
    k = s0 * _BAR_TO_PA / (gamma_sites_m2 * denominator)

    if motz_wise:
        k = k / (1.0 - s0 / 2.0)

    return k


def sticking_prefactor_and_exponent(
    sticking_coefficient: float,
    *,
    mass_amu: float,
    site_density_mol_m2: float = 2.49e-5,
    motz_wise: bool = False,
) -> tuple[float, float]:
    """Return ``(ln_prefactor, temperature_exponent)`` for an Arrhenius-form rate constant.

    The sticking rate constant (per unit gas pressure in bar, see
    :func:`sticking_to_rate_constant`) has the functional form::

        k(T) = exp(ln_prefactor) * T^-0.5

    because the Hertz-Knudsen flux at fixed pressure scales as ``P / sqrt(T)``.
    The returned temperature exponent is therefore always ``-0.5``.

    Parameters
    ----------
    sticking_coefficient:
        Dimensionless sticking probability (0 to 1).
    mass_amu:
        Molecular mass of the adsorbing gas species in atomic mass units.
    site_density_mol_m2:
        Total surface site density in mol/m^2.
    motz_wise:
        If ``True``, apply the Motz-Wise correction to the prefactor.

    Returns
    -------
    tuple[float, float]
        ``(ln_prefactor, -0.5)`` where ``exp(ln_prefactor) * T^-0.5`` reproduces
        the sticking rate constant (in ``s^-1 bar^-1``) at any temperature.
    """
    _validate_sticking_inputs(mass_amu=mass_amu, site_density_mol_m2=site_density_mol_m2)
    mass_kg = mass_amu * _AMU_KG
    gamma_sites_m2 = site_density_mol_m2 * _N_AV

    # k(T) = S0 * bar_to_pa / (gamma * sqrt(2 pi m k_B T)) = A * T^-0.5
    base = (
        sticking_coefficient
        * _BAR_TO_PA
        / (gamma_sites_m2 * math.sqrt(2.0 * math.pi * mass_kg * _K_B_J))
    )

    if motz_wise:
        base = base / (1.0 - sticking_coefficient / 2.0)

    return math.log(base), -0.5


# ---------------------------------------------------------------------------
# Motz-Wise coverage correction and Hertz-Knudsen desorption rate constants
# ---------------------------------------------------------------------------


def motz_wise_correction(
    rate_constant: float | jax.Array,
    theta: float | jax.Array,
) -> jax.Array:
    """Apply the Motz-Wise coverage correction ``k = k0 / (1 - 0.5 * theta)``.

    The Motz-Wise correction compensates the rate constant of a sticking step
    at finite adsorbate coverage ``theta`` (Cantera ``MotzWise`` coverage
    dependence): the denominator ``1 - theta / 2`` is the surface-area
    fraction still available for adsorption under the "adsorbate leaves half
    the impinging area blocked" picture.  At ``theta -> 2`` the correction
    diverges; the denominator is floored at ``1e-300`` so the kernel stays
    finite under differentiation.

    Parameters
    ----------
    rate_constant : float | jax.Array
        Uncorrected rate constant ``k0`` (scalar or array).
    theta : float | jax.Array
        Adsorbate coverage of the species being adsorbed (dimensionless,
        conventionally in ``[0, 1]``).

    Returns
    -------
    jax.Array
        Corrected rate constant ``k0 / (1 - 0.5 * theta)``.
    """
    safe_denominator = jnp.maximum(
        1.0 - 0.5 * jnp.asarray(theta, dtype=float),
        jnp.finfo(float).tiny,
    )
    return jnp.asarray(rate_constant, dtype=float) / safe_denominator


def _validate_desorption_inputs(
    *,
    mass_amu: float,
    theta_rot_k: float,
    symmetry_number: float,
) -> None:
    """Validate the scalar inputs shared by the desorption helpers."""
    if not isinstance(mass_amu, (int, float)) or mass_amu <= 0.0:
        raise ValueError(f"mass_amu must be a positive number, got {mass_amu!r}")
    if not isinstance(theta_rot_k, (int, float)) or theta_rot_k <= 0.0:
        raise ValueError(f"theta_rot_k must be a positive number, got {theta_rot_k!r}")
    if not isinstance(symmetry_number, (int, float)) or symmetry_number <= 0.0:
        raise ValueError(f"symmetry_number must be a positive number, got {symmetry_number!r}")


def _site_area_m2(site_density_mol_m2: float) -> float:
    """Per-site area in m^2 for a site density in mol/m^2."""
    return 1.0 / (site_density_mol_m2 * _N_AV)


def hertz_knudsen_desorption_prefactor(
    *,
    temperature: float | jax.Array,
    mass_amu: float,
    theta_rot_k: float,
    symmetry_number: float = 1.0,
    site_density_mol_m2: float = 2.49e-5,
) -> jax.Array:
    """Hertz-Knudsen desorption pre-factor from transition-state theory.

    The desorption rate constant is written ``k_des = A_des(T) * exp(-E_des/RT)``
    with a mobile (2D ideal-gas) freely rotating transition state over a
    localized, harmonically bound adsorbate::

        A_des(T) = (k_B T / h) * A_site * (2 pi m k_B T / h^2) * (T / (sigma * Theta_rot))

    where ``A_site = 1 / (Gamma * N_Av)`` is the per-site area,
    ``Theta_rot`` is the rotational temperature and ``sigma`` the rotational
    symmetry number.  The formula is statistically consistent with the
    Hertz-Knudsen adsorption flux: with ``S0 = 1`` the ratio
    ``k_ads / k_des`` equals the statistical-mechanical equilibrium constant
    ``theta_A / (P * theta_*)`` (verified in
    ``tests/test_core/test_rate_families.py``).

    The pre-factor scales as ``A_des ~ T^3``, so
    :func:`hertz_knudsen_desorption_prefactor_decomposition` returns the
    temperature-independent amplitude and exponent ``3`` for packing into
    Arrhenius-style parameter arrays.

    Parameters
    ----------
    temperature : float | jax.Array
        Temperature in kelvin.
    mass_amu : float
        Molecular mass of the desorbing gas species in atomic mass units.
    theta_rot_k : float
        Rotational temperature ``Theta_rot`` in kelvin (linear-rotor
        convention: ``Theta_rot = h^2 / (2 I k_B)``).
    symmetry_number : float
        Rotational symmetry number ``sigma`` (2 for homonuclear diatomics).
    site_density_mol_m2 : float
        Total surface site density in mol/m^2.  Default 2.49e-5 (Pt(111)).

    Returns
    -------
    jax.Array
        Desorption pre-factor ``A_des`` in ``s^-1``.
    """
    _validate_desorption_inputs(
        mass_amu=mass_amu,
        theta_rot_k=theta_rot_k,
        symmetry_number=symmetry_number,
    )
    _validate_sticking_inputs(mass_amu=mass_amu, site_density_mol_m2=site_density_mol_m2)
    mass_kg = mass_amu * _AMU_KG
    site_area = _site_area_m2(site_density_mol_m2)
    t = jnp.asarray(temperature, dtype=float)
    kt_h = _K_B_J * t / _PLANCK_J_S  # k_B T / h
    two_pi_mkt_h2 = 2.0 * jnp.pi * mass_kg * _K_B_J * t / _PLANCK_J_S**2
    rotational = t / (symmetry_number * theta_rot_k)
    return kt_h * site_area * two_pi_mkt_h2 * rotational


def hertz_knudsen_desorption_rate_constant(
    *,
    temperature: float | jax.Array,
    desorption_energy_ev: float | jax.Array,
    mass_amu: float,
    theta_rot_k: float,
    symmetry_number: float = 1.0,
    site_density_mol_m2: float = 2.49e-5,
    boltzmann_ev_per_k: float = _K_B_EV_PER_K,
) -> jax.Array:
    """Hertz-Knudsen desorption rate constant ``k_des = A_des * exp(-E_des/RT)``.

    Combines :func:`hertz_knudsen_desorption_prefactor` with an Arrhenius
    barrier term.  All arguments are JAX-differentiable.

    Parameters
    ----------
    temperature : float | jax.Array
        Temperature in kelvin.
    desorption_energy_ev : float | jax.Array
        Desorption barrier ``E_des`` in eV (binding energy counted positive).
    mass_amu : float
        Molecular mass of the desorbing gas species in atomic mass units.
    theta_rot_k : float
        Rotational temperature in kelvin.
    symmetry_number : float
        Rotational symmetry number.
    site_density_mol_m2 : float
        Total surface site density in mol/m^2.  Default 2.49e-5 (Pt(111)).
    boltzmann_ev_per_k : float
        Boltzmann constant in eV/K.

    Returns
    -------
    jax.Array
        Desorption rate constant in ``s^-1``.
    """
    prefactor = hertz_knudsen_desorption_prefactor(
        temperature=temperature,
        mass_amu=mass_amu,
        theta_rot_k=theta_rot_k,
        symmetry_number=symmetry_number,
        site_density_mol_m2=site_density_mol_m2,
    )
    t = jnp.asarray(temperature, dtype=float)
    safe_t = jnp.maximum(t, jnp.finfo(float).tiny)
    return prefactor * jnp.exp(
        -jnp.asarray(desorption_energy_ev, dtype=float) / (boltzmann_ev_per_k * safe_t)
    )


def hertz_knudsen_desorption_prefactor_decomposition(
    *,
    mass_amu: float,
    theta_rot_k: float,
    symmetry_number: float = 1.0,
    site_density_mol_m2: float = 2.49e-5,
) -> tuple[float, float]:
    """Return ``(prefactor, temperature_exponent)`` for Arrhenius-form packing.

    Since ``A_des(T) = C * T^3`` (see :func:`hertz_knudsen_desorption_prefactor`),
    this returns the temperature-independent amplitude ``C`` (in ``s^-1``,
    matching the convention that ``k = C * T^3 * exp(-E_des/RT)``) and the
    exponent ``3.0``.  Compile-time callers pack these directly into the
    prefactor / temperature-exponent parameter arrays.

    Parameters
    ----------
    mass_amu : float
        Molecular mass of the desorbing gas species in atomic mass units.
    theta_rot_k : float
        Rotational temperature in kelvin.
    symmetry_number : float
        Rotational symmetry number.
    site_density_mol_m2 : float
        Total surface site density in mol/m^2.  Default 2.49e-5 (Pt(111)).

    Returns
    -------
    tuple[float, float]
        ``(prefactor, 3.0)``.
    """
    _validate_desorption_inputs(
        mass_amu=mass_amu,
        theta_rot_k=theta_rot_k,
        symmetry_number=symmetry_number,
    )
    _validate_sticking_inputs(mass_amu=mass_amu, site_density_mol_m2=site_density_mol_m2)
    mass_kg = mass_amu * _AMU_KG
    site_area = _site_area_m2(site_density_mol_m2)
    prefactor = (
        (_K_B_J / _PLANCK_J_S)
        * site_area
        * (2.0 * jnp.pi * mass_kg * _K_B_J / _PLANCK_J_S**2)
        * (1.0 / (symmetry_number * theta_rot_k))
    )
    return float(prefactor), 3.0
