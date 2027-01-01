#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Kinetic theory prefactor helpers for surface reactions.

These are used to set physically motivated pre-exponential factors
without requiring users to manually compute them.
"""

from __future__ import annotations

import math

from hetkin.core.units import (
    ATOMIC_MASS_UNIT_KG as _AMU_KG,
    K_B_J as _K_B_J,
    PLANCK_J_S as _H_J,
)

_ANG_M: float = 1.0e-10  # Å → m


def sticking_prefactor(
    mass_amu: float,
    temperature: float,
    site_area_ang2: float,
    sticking_coefficient: float = 1.0,
) -> float:
    r"""Collision-theory (Hertz-Knudsen) pre-exponential for adsorption.

    Returns A [s⁻¹ bar⁻¹] such that:

    .. math::

        r_{ads} = A \cdot P_{gas} \cdot \exp(-E_a / k_B T)

    with P_gas in bar.

    Parameters
    ----------
    mass_amu:
        Molecular mass of the adsorbing species (amu).
    temperature:
        Surface temperature (K).
    site_area_ang2:
        Area of one adsorption site (Å²).
    sticking_coefficient:
        Initial sticking coefficient S₀ (0–1, default 1).
    """
    mass_kg = mass_amu * _AMU_KG
    site_area_m2 = site_area_ang2 * _ANG_M**2
    bar_to_pa = 1.0e5
    # Flux per unit pressure: Z_w / P = site_area / sqrt(2π m k_B T)
    # A = S₀ * site_area / sqrt(2π m k_B T) * N_A / (N_A * k_B * T) ...
    # Simpler: A [s⁻¹ bar⁻¹] = S₀ * A_site[m²] / sqrt(2π m k_B T) * (1 bar in Pa)
    #         = S₀ * A_site / sqrt(2π m k_B T) * bar_to_pa
    denominator = math.sqrt(2.0 * math.pi * mass_kg * _K_B_J * temperature)
    return sticking_coefficient * site_area_m2 / denominator * bar_to_pa


def tst_prefactor(temperature: float) -> float:
    r"""Transition-state-theory pre-exponential: k_B T / h.

    Returns A [s⁻¹] for surface reactions following simple TST:

    .. math::

        k = \frac{k_B T}{h} \cdot \exp(-E_a / k_B T)

    Parameters
    ----------
    temperature:
        Temperature in K.
    """
    return _K_B_J * temperature / _H_J


def tst_prefactor_ev(temperature: float) -> float:
    """TST pre-exponential from k_B*T/h in s^-1 (same as :func:`tst_prefactor`)."""
    return tst_prefactor(temperature)


def desorption_prefactor(
    mass_amu: float,
    temperature: float,
    site_area_ang2: float,
) -> float:
    r"""Pre-exponential for desorption from detailed balance with sticking prefactor.

    Uses microscopic reversibility: A_des = A_ads * (k_B T / h²) / (partition functions).

    For simple systems a common approximation is:

    .. math::

        A_{des} = \frac{k_B T}{h}

    which corresponds to ``tst_prefactor(temperature)``.  This function returns
    the more rigorous collision-theory-derived value:

    .. math::

        A_{des} = \frac{A_{site} \cdot (k_B T)^{5/2}}{\sqrt{2\pi m} \cdot h^3}

    in units of s⁻¹.
    """
    mass_kg = mass_amu * _AMU_KG
    site_area_m2 = site_area_ang2 * _ANG_M**2
    kT = _K_B_J * temperature
    return float(site_area_m2 * kT**2.5 / (math.sqrt(2.0 * math.pi * mass_kg) * _H_J**3))
