#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Temperature-dependent thermodynamic models for surface and gas-phase species.

Each model exposes two interfaces with identical semantics:
  g_correction_ev(T: float) -> float          — eager Python float, for testing/init
  g_correction_jax(T: jax.Array) -> jax.Array — JAX-traced, autodiff-through-T capable
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, ClassVar, Union
import warnings

import jax
import jax.numpy as jnp

from hetkin.core.thermo import _safe_debug_callback
from hetkin.core.units import (
    ATOMIC_MASS_UNIT_KG as _AMU_KG,
    FARADAY,
    GAS_CONSTANT_J,
    K_B_EV,
    K_B_J as _K_B_J,
    PLANCK_EV_S,
    PLANCK_J_S as _H_J,
    SPEED_OF_LIGHT_CM_S as _C_CM,
)

_ANG_M: float = 1.0e-10  # Å → m
_P_REF_PA: float = 1.0e5  # 1 bar

# Frequency-to-energy conversion: h*nu where nu is in cm^-1
_CM1_TO_EV: float = PLANCK_EV_S * _C_CM  # eV*cm; multiply by nu[cm^-1] to get eV

# Sackur-Tetrode prefactor: ln((2π m_e k_B / h²)^(3/2)) for m = 1 amu, T = 1 K, P = P_ref
# We'll compute it inline to remain clear about units.


def _validated_positive_frequencies(
    frequencies: Sequence[float],
    *,
    field_name: str,
) -> tuple[float, ...]:
    validated: list[float] = []
    for index, raw_frequency in enumerate(frequencies):
        try:
            frequency = float(raw_frequency)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{field_name}[{index}] must be a finite positive frequency") from exc
        if not math.isfinite(frequency) or frequency <= 0.0:
            raise ValueError(f"{field_name}[{index}] must be finite and > 0; got {raw_frequency!r}")
        validated.append(frequency)
    return tuple(validated)


# ---------------------------------------------------------------------------
# Protocol / type alias
# ---------------------------------------------------------------------------

ThermoModel = Union[
    "FrozenThermo",
    "ZeroPointThermo",
    "FixedEntropyGasThermo",
    "FixedEntropyAdsorbateThermo",
    "HarmonicAdsorbateThermo",
    "IdealGasThermo",
    "NasaGasThermo",
    "Nasa9GasThermo",
    "JanafGasThermo",
    "ShomateGasThermo",
    "HinderedAdsorbateThermo",
]


# ---------------------------------------------------------------------------
# Frozen (no temperature dependence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrozenThermo:
    """Zero temperature correction (static DFT energy only)."""

    # Enthalpy datum shared with the other partition-function models (see
    # JanafGasThermo.enthalpy_reference_k for the convention).
    enthalpy_reference_k: ClassVar[float | None] = 0.0

    def g_correction_ev(self, temperature: float) -> float:
        return 0.0

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        return jnp.zeros((), dtype=float)


# ---------------------------------------------------------------------------
# Zero-point energy only
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ZeroPointThermo:
    """ZPE-only correction: G = 0.5 * sum_i(h * nu_i)."""

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    frequencies_cm1: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frequencies_cm1",
            _validated_positive_frequencies(
                self.frequencies_cm1, field_name="ZeroPointThermo.frequencies_cm1"
            ),
        )

    def _zpe_ev(self) -> float:
        return 0.5 * sum(_CM1_TO_EV * nu for nu in self.frequencies_cm1)

    def g_correction_ev(self, temperature: float) -> float:
        return self._zpe_ev()

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        return jnp.asarray(self._zpe_ev(), dtype=float)


# ---------------------------------------------------------------------------
# Fixed entropy (CatMAP fixed_entropy mode: G(T) = ZPE - S*T)
# ---------------------------------------------------------------------------


def _fixed_entropy_correction(
    zero_point_energy_ev: float,
    entropy_ev_per_k: float,
    temperature: float | jax.Array,
) -> float | jax.Array:
    """Shared linear free-energy correction: G_corr(T) = ZPE - S*T."""
    return zero_point_energy_ev - entropy_ev_per_k * temperature


@dataclass(frozen=True, slots=True)
class FixedEntropyGasThermo:
    """CatMAP ``fixed_entropy_gas``: fixed-entropy linear gas correction.

    The free energy correction is linear in temperature,

        G(T) = E_ref + ZPE - S*T,

    matching CatMAP's ``fixed_entropy_gas`` mode, where the entropy
    contribution to the free energy is assumed linear in temperature
    (``free_energy = ZPE - temperature*S`` in
    ``catmap/thermodynamics/enthalpy_entropy.py``).

    ``entropy_ev_per_k`` defaults to 0.002 eV/K (CatMAP ``fixed_entropy_dict``
    ``'other'`` entry).  CatMAP additionally special-cases H2_g at
    0.00135 eV/K; the model parameters carry no species name, so pass
    ``entropy_ev_per_k=0.00135`` explicitly for H2 to reproduce CatMAP.

    The zero-point energy is read from ``zero_point_energy_ev`` when given;
    otherwise it is computed from ``frequencies_cm1`` as 0.5 * sum(h*nu)
    (the CatMAP convention of reading ZPE from the frequency dictionary).
    """

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    entropy_ev_per_k: float = 0.002
    zero_point_energy_ev: float | None = None
    frequencies_cm1: tuple[float, ...] = ()

    def _zpe_ev(self) -> float:
        if self.zero_point_energy_ev is not None:
            return float(self.zero_point_energy_ev)
        return 0.5 * sum(_CM1_TO_EV * nu for nu in self.frequencies_cm1)

    def g_correction_ev(self, temperature: float) -> float:
        return float(_fixed_entropy_correction(self._zpe_ev(), self.entropy_ev_per_k, temperature))

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        zpe = jnp.asarray(self._zpe_ev(), dtype=float)
        return zpe - self.entropy_ev_per_k * jnp.asarray(temperature, dtype=float)


@dataclass(frozen=True, slots=True)
class FixedEntropyAdsorbateThermo:
    """CatMAP fixed-entropy correction for adsorbed species.

    Identical functional form to :class:`FixedEntropyGasThermo`:

        G(T) = E_ref + ZPE - S*T

    CatMAP itself exposes only ``fixed_entropy_gas`` and applies the same
    linear entropy correction to adsorbates via
    ``fixed_enthalpy_entropy_adsorbate``; HetKin exposes a dedicated
    ``fixed_entropy_adsorbate`` model key so gases and adsorbates can carry
    independent fixed-entropy parameters.

    ``entropy_ev_per_k`` defaults to 0.002 eV/K; pass a smaller value for
    rigidly bound adsorbates whose entropy loss on the surface is negligible.
    ``zero_point_energy_ev`` defaults to 0.0 for adsorbates (ZPE is typically
    folded into the DFT adsorption energy or supplied explicitly).
    """

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    entropy_ev_per_k: float = 0.002
    zero_point_energy_ev: float | None = None
    frequencies_cm1: tuple[float, ...] = ()

    def _zpe_ev(self) -> float:
        if self.zero_point_energy_ev is not None:
            return float(self.zero_point_energy_ev)
        return 0.5 * sum(_CM1_TO_EV * nu for nu in self.frequencies_cm1)

    def g_correction_ev(self, temperature: float) -> float:
        return float(_fixed_entropy_correction(self._zpe_ev(), self.entropy_ev_per_k, temperature))

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        zpe = jnp.asarray(self._zpe_ev(), dtype=float)
        return zpe - self.entropy_ev_per_k * jnp.asarray(temperature, dtype=float)


# ---------------------------------------------------------------------------
# Harmonic adsorbate (surface-bound species: vibrations only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HarmonicAdsorbateThermo:
    """Harmonic oscillator model for adsorbed species.

    Includes ZPE and finite-T vibrational contributions; no translational
    or rotational degrees of freedom (surface-fixed approximation).
    """

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    frequencies_cm1: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frequencies_cm1",
            _validated_positive_frequencies(
                self.frequencies_cm1,
                field_name="HarmonicAdsorbateThermo.frequencies_cm1",
            ),
        )

    def g_correction_ev(self, temperature: float) -> float:
        kT = K_B_EV * temperature
        zpe = 0.0
        h_thermal = 0.0
        ts_vib = 0.0
        for nu in self.frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            zpe += 0.5 * h_nu
            if kT < 1.0e-12:
                continue
            u = h_nu / kT
            u_safe = min(u, 700.0)
            exp_u = math.exp(u_safe)
            h_thermal += h_nu / (exp_u - 1.0)
            ts_vib += kT * (u_safe / (exp_u - 1.0) - math.log(1.0 - math.exp(-u_safe)))
        return zpe + h_thermal - ts_vib

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        kT = K_B_EV * temperature
        kT_safe = jnp.maximum(kT, 1.0e-12)
        zpe_scalar = 0.5 * sum(_CM1_TO_EV * nu for nu in self.frequencies_cm1)
        h_thermal = jnp.zeros((), dtype=float)
        ts_vib = jnp.zeros((), dtype=float)
        for nu in self.frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            u = h_nu / kT_safe
            u_clamped = jnp.minimum(u, 700.0)
            exp_u = jnp.exp(u_clamped)
            h_thermal = h_thermal + h_nu / (exp_u - 1.0)
            ts_vib = ts_vib + kT * (u_clamped / (exp_u - 1.0) - jnp.log(1.0 - jnp.exp(-u_clamped)))
        return jnp.asarray(zpe_scalar, dtype=float) + h_thermal - ts_vib


# ---------------------------------------------------------------------------
# Ideal gas (translational + rotational + vibrational)
# ---------------------------------------------------------------------------


def _sackur_tetrode_entropy_ev_k(mass_amu: float, temperature: float) -> float:
    """Translational entropy per molecule in eV/K via Sackur-Tetrode at P = 1 bar."""
    mass_kg = mass_amu * _AMU_KG
    # ln(q_trans/N * e^(5/2)) — high-T limit
    # S_trans = k_B * [ln((2π m k_B T / h²)^(3/2) * k_B T / P₀) + 5/2]
    q_trans = ((2.0 * math.pi * mass_kg * _K_B_J * temperature) / (_H_J**2)) ** 1.5 * (
        _K_B_J * temperature / _P_REF_PA
    )
    return K_B_EV * (math.log(q_trans) + 2.5)  # eV/K


def _sackur_tetrode_entropy_jax(mass_amu: float, temperature: jax.Array) -> jax.Array:
    mass_kg = mass_amu * _AMU_KG
    # Same as above but JAX-traced
    t_safe = jnp.maximum(temperature, 1.0e-4)
    log_q = 1.5 * jnp.log(2.0 * math.pi * mass_kg * _K_B_J * t_safe / (_H_J**2)) + jnp.log(
        _K_B_J * t_safe / _P_REF_PA
    )
    return K_B_EV * (log_q + 2.5)


def _rot_entropy_linear_ev_k(
    inertia_amu_ang2: float, symmetry_number: int, temperature: float
) -> float:
    """Rotational entropy for a linear molecule in eV/K."""
    inertia_kg_m2 = inertia_amu_ang2 * _AMU_KG * _ANG_M**2
    theta_rot = _H_J**2 / (8.0 * math.pi**2 * inertia_kg_m2 * _K_B_J)
    if temperature < 1.0e-10:
        return 0.0
    log_q_rot = math.log(temperature / (symmetry_number * theta_rot))
    return K_B_EV * (log_q_rot + 1.0)


def _rot_entropy_linear_jax(
    inertia_amu_ang2: float, symmetry_number: int, temperature: jax.Array
) -> jax.Array:
    inertia_kg_m2 = inertia_amu_ang2 * _AMU_KG * _ANG_M**2
    theta_rot = _H_J**2 / (8.0 * math.pi**2 * inertia_kg_m2 * _K_B_J)
    t_safe = jnp.maximum(temperature, 1.0e-4)
    log_q_rot = jnp.log(t_safe / (symmetry_number * theta_rot))
    return K_B_EV * (log_q_rot + 1.0)


def _rot_entropy_nonlinear_ev_k(
    inertia_abc_amu_ang2: tuple[float, float, float], symmetry_number: int, temperature: float
) -> float:
    """Rotational entropy for a nonlinear molecule in eV/K."""
    ia, ib, ic = (i * _AMU_KG * _ANG_M**2 for i in inertia_abc_amu_ang2)
    if temperature < 1.0e-10:
        return 0.0
    factor = (8.0 * math.pi**2 * _K_B_J / _H_J**2) ** 1.5
    q_rot = (math.pi**0.5 / symmetry_number) * factor * (temperature**1.5) * (ia * ib * ic) ** 0.5
    return K_B_EV * (math.log(q_rot) + 1.5)


def _rot_entropy_nonlinear_jax(
    inertia_abc_amu_ang2: tuple[float, float, float], symmetry_number: int, temperature: jax.Array
) -> jax.Array:
    ia, ib, ic = (i * _AMU_KG * _ANG_M**2 for i in inertia_abc_amu_ang2)
    factor = (8.0 * math.pi**2 * _K_B_J / _H_J**2) ** 1.5
    t_safe = jnp.maximum(temperature, 1.0e-4)
    log_q_rot = (
        math.log(math.pi**0.5 / symmetry_number)
        + math.log(factor)
        + 1.5 * jnp.log(t_safe)
        + 0.5 * math.log(ia * ib * ic)
    )
    return K_B_EV * (log_q_rot + 1.5)


@dataclass(frozen=True, slots=True)
class IdealGasThermo:
    """Full ideal gas partition function: translation + rotation + vibration.

    Computes the free energy correction relative to the bare 0 K electronic
    energy (which is stored in ``ThermoKineticParameters.species_energies``).

    Parameters
    ----------
    frequencies_cm1:
        Vibrational frequencies in cm⁻¹ (3N-5 for linear, 3N-6 for nonlinear).
    mass_amu:
        Molecular mass in atomic mass units.
    geometry:
        ``"monatomic"``, ``"linear"``, or ``"nonlinear"``.
    symmetry_number:
        Rotational symmetry number σ (default 1).
    spin:
        Electron spin quantum number s; electronic degeneracy = 2s+1 (default 0 → singlet).
    inertia_amu_ang2:
        Moment(s) of inertia in amu*A^2. Single float for linear molecules;
        tuple of three for nonlinear (A, B, C principal moments).
        Required for geometry != "monatomic"; set to ``None`` to skip the
        rotational contribution (useful when Shomate data are preferred for G).
    """

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    frequencies_cm1: tuple[float, ...]
    mass_amu: float
    geometry: str = "nonlinear"
    symmetry_number: int = 1
    spin: float = 0.0
    inertia_amu_ang2: float | tuple[float, float, float] | None = None

    @staticmethod
    def _coerce_linear_inertia(value: object) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return float(value[0])
        raise TypeError(f"linear inertia_amu_ang2 must be numeric, got {value!r}")

    @staticmethod
    def _coerce_nonlinear_inertia(value: object) -> tuple[float, float, float]:
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
        raise TypeError(f"nonlinear inertia_amu_ang2 must have 3 components, got {value!r}")

    # ------------------------------------------------------------------
    # Eager implementation
    # ------------------------------------------------------------------

    def g_correction_ev(self, temperature: float) -> float:
        kT = K_B_EV * temperature

        # ZPE + vibrational thermal
        zpe = 0.0
        h_vib = 0.0
        ts_vib = 0.0
        for nu in self.frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            zpe += 0.5 * h_nu
            if kT < 1.0e-12:
                continue
            u = h_nu / kT
            u_safe = min(u, 700.0)
            exp_u = math.exp(u_safe)
            h_vib += h_nu / (exp_u - 1.0)
            ts_vib += kT * (u_safe / (exp_u - 1.0) - math.log(1.0 - math.exp(-u_safe)))

        if temperature < 1.0e-10:
            return zpe

        # Translation: H_trans = 5/2 kT (includes PV = kT for ideal gas)
        h_trans = 2.5 * kT
        s_trans = _sackur_tetrode_entropy_ev_k(self.mass_amu, temperature)
        ts_trans = kT * s_trans / K_B_EV

        # Rotation
        h_rot = 0.0
        ts_rot = 0.0
        geom = self.geometry.lower()
        if geom == "linear" and self.inertia_amu_ang2 is not None:
            inertia_linear = self._coerce_linear_inertia(self.inertia_amu_ang2)
            h_rot = kT
            s_rot = _rot_entropy_linear_ev_k(inertia_linear, self.symmetry_number, temperature)
            ts_rot = kT * s_rot / K_B_EV
        elif geom == "nonlinear" and self.inertia_amu_ang2 is not None:
            inertia_nonlinear = self._coerce_nonlinear_inertia(self.inertia_amu_ang2)
            h_rot = 1.5 * kT
            s_rot = _rot_entropy_nonlinear_ev_k(
                inertia_nonlinear, self.symmetry_number, temperature
            )
            ts_rot = kT * s_rot / K_B_EV

        # Electronic spin degeneracy: S_elec = k_B*ln(2s+1) > 0, so the free
        # energy gains the negative entropic term -T*S_elec = -kT*ln(2s+1).
        ts_elec = kT * math.log(2.0 * self.spin + 1.0) if self.spin > 0 else 0.0

        h_total = zpe + h_vib + h_trans + h_rot
        ts_total = ts_vib + ts_trans + ts_rot + ts_elec
        return h_total - ts_total

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-traced variant of :meth:`g_correction_ev`.

        Vibration frequencies form a fixed tuple, so the per-mode loop
        unrolls at trace time; all other contributions are closed-form
        expressions in ``jnp``.  The zero-temperature early return of the
        eager variant is preserved with ``jnp.where`` so the traced result
        matches it exactly.
        """
        t_arr = jnp.asarray(temperature, dtype=float)
        t_safe = jnp.maximum(t_arr, 1.0e-4)
        kT = K_B_EV * t_arr
        kT_safe = jnp.maximum(kT, 1.0e-12)
        above_floor = kT >= 1.0e-12

        # ZPE + vibrational thermal; per-mode terms unroll at trace time
        zpe = 0.0
        h_vib = jnp.zeros((), dtype=float)
        ts_vib = jnp.zeros((), dtype=float)
        for nu in self.frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            zpe += 0.5 * h_nu
            u = h_nu / kT_safe
            u_safe = jnp.minimum(u, 700.0)
            exp_u = jnp.exp(u_safe)
            h_vib = h_vib + jnp.where(above_floor, h_nu / (exp_u - 1.0), 0.0)
            ts_vib = ts_vib + jnp.where(
                above_floor,
                kT * (u_safe / (exp_u - 1.0) - jnp.log(1.0 - jnp.exp(-u_safe))),
                0.0,
            )

        zpe_arr = jnp.asarray(zpe, dtype=float)

        # Translation: H_trans = 5/2 kT (includes PV = kT for ideal gas)
        h_trans = 2.5 * kT
        ts_trans = kT * _sackur_tetrode_entropy_jax(self.mass_amu, t_safe) / K_B_EV

        # Rotation
        h_rot = jnp.zeros((), dtype=float)
        ts_rot = jnp.zeros((), dtype=float)
        geom = self.geometry.lower()
        if geom == "linear" and self.inertia_amu_ang2 is not None:
            inertia_linear = self._coerce_linear_inertia(self.inertia_amu_ang2)
            h_rot = kT
            ts_rot = (
                kT * _rot_entropy_linear_jax(inertia_linear, self.symmetry_number, t_safe) / K_B_EV
            )
        elif geom == "nonlinear" and self.inertia_amu_ang2 is not None:
            inertia_nonlinear = self._coerce_nonlinear_inertia(self.inertia_amu_ang2)
            h_rot = 1.5 * kT
            ts_rot = (
                kT
                * _rot_entropy_nonlinear_jax(inertia_nonlinear, self.symmetry_number, t_safe)
                / K_B_EV
            )

        # Electronic spin degeneracy: S_elec = k_B*ln(2s+1) > 0, so the free
        # energy gains the negative entropic term -T*S_elec = -kT*ln(2s+1).
        ts_elec = jnp.where(
            jnp.asarray(self.spin) > 0.0,
            kT * jnp.log(2.0 * self.spin + 1.0),
            jnp.zeros((), dtype=float),
        )

        h_total = zpe_arr + h_vib + h_trans + h_rot
        ts_total = ts_vib + ts_trans + ts_rot + ts_elec
        return jnp.where(above_floor, h_total - ts_total, zpe_arr)


def _warn_if_out_of_range(value: Any, t_min: float, t_max: float, model_name: str) -> None:
    """jax.debug.callback host function warning about out-of-range temperatures.

    Emits a ``UserWarning`` when *value* (a scalar temperature in K) falls
    outside ``[t_min, t_max]``.  Used by the JAX variants of the piecewise
    polynomial models, where the value is clamped to the nearest segment
    endpoint instead of raising.
    """
    temperature_value = float(value)
    if not (t_min <= temperature_value <= t_max):
        warnings.warn(
            f"temperature {temperature_value} K outside {model_name} range "
            f"[{t_min}, {t_max}] K; clamping to nearest segment endpoint",
            stacklevel=2,
        )


@dataclass(frozen=True, slots=True)
class NasaGasThermo:
    """NASA-7 piecewise polynomial gas-phase free-energy correction.

    The returned value is ``G(T) = dH_f(T) - T*S(T)`` in eV, where
    ``dH_f(T)`` is the *formation*-referenced enthalpy encoded by the
    NASA-7 ``a6/T`` term: ``H(T)`` tends to ``dH_f(0 K)`` (not 0) as
    ``T -> 0``.  This differs from the 0 K enthalpy datum of
    :class:`JanafGasThermo` and the partition-function models; mixing the two
    in one bundle shifts reaction free energies by per-species constants of
    order ``dH_f(0 K)`` (see :class:`ShomateGasThermo` for the datum
    convention and :func:`hetkin.thermo.access.compile_thermo_bundle` for the
    mixed-datum warning).

    The eager variants raise ``ValueError`` for temperatures outside the full
    segment range; the JAX variants clamp to the nearest segment endpoint
    (matching JANAF's ``jnp.interp`` behaviour) and warn via
    ``jax.debug.callback``.
    """

    enthalpy_reference_k: ClassVar[float | None] = None

    segments: tuple[tuple[float, float, tuple[float, ...]], ...]

    def _segment_for_temperature(self, temperature: float) -> tuple[float, ...]:
        for t_min, t_max, coeffs in self.segments:
            if t_min <= temperature <= t_max:
                return coeffs
        if not self.segments:
            raise ValueError("NASA thermo requires at least one segment")
        raise ValueError(
            f"temperature {temperature} K outside NASA range [{self.segments[0][0]}, {self.segments[-1][1]}] K"
        )

    @staticmethod
    def _nasa_h_rt(coeffs: tuple[float, ...], temperature: float) -> float:
        a1, a2, a3, a4, a5, a6, _a7 = coeffs
        t = temperature
        return a1 + a2 * t / 2.0 + a3 * t**2 / 3.0 + a4 * t**3 / 4.0 + a5 * t**4 / 5.0 + a6 / t

    @staticmethod
    def _nasa_s_r(coeffs: tuple[float, ...], temperature: float) -> float:
        a1, a2, a3, a4, a5, _a6, a7 = coeffs
        t = temperature
        return a1 * math.log(t) + a2 * t + a3 * t**2 / 2.0 + a4 * t**3 / 3.0 + a5 * t**4 / 4.0 + a7

    def g_correction_ev(self, temperature: float) -> float:
        coeffs = self._segment_for_temperature(float(temperature))
        h_rt = self._nasa_h_rt(coeffs, float(temperature))
        s_r = self._nasa_s_r(coeffs, float(temperature))
        return K_B_EV * float(temperature) * (h_rt - s_r)

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA"
        )

        # Clamp to the full segment range so out-of-range temperatures evaluate
        # at the nearest segment endpoint instead of silently returning 0.0
        # (consistent with the JANAF jnp.interp behaviour).
        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            coeffs = jnp.asarray(coeffs_tuple, dtype=float)
            h_rt = (
                coeffs[0]
                + coeffs[1] * t_safe / 2.0
                + coeffs[2] * t_safe**2 / 3.0
                + coeffs[3] * t_safe**3 / 4.0
                + coeffs[4] * t_safe**4 / 5.0
                + coeffs[5] / t_safe
            )
            s_r = (
                coeffs[0] * jnp.log(t_safe)
                + coeffs[1] * t_safe
                + coeffs[2] * t_safe**2 / 2.0
                + coeffs[3] * t_safe**3 / 3.0
                + coeffs[4] * t_safe**4 / 4.0
                + coeffs[6]
            )
            if index == len(segments) - 1:
                in_segment = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_segment = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_segment, K_B_EV * t_clamped * (h_rt - s_r), result)
        return result

    def cp_j_mol_k(self, temperature: float | jax.Array) -> float | jax.Array:
        """Heat capacity Cp in J/(mol*K) at *temperature* (K)."""
        t = float(temperature)
        coeffs = self._segment_for_temperature(t)
        a1, a2, a3, a4, a5, _a6, _a7 = coeffs
        cp_over_r = a1 + a2 * t + a3 * t**2 + a4 * t**3 + a5 * t**4
        return cp_over_r * GAS_CONSTANT_J

    def cp_j_mol_k_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable Cp in J/(mol*K).

        Out-of-range temperatures are clamped to the nearest segment endpoint
        (with a warning) instead of silently returning 0.0.
        """
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA"
        )

        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            c = jnp.asarray(coeffs_tuple, dtype=float)
            cp_over_r = (
                c[0] + c[1] * t_safe + c[2] * t_safe**2 + c[3] * t_safe**3 + c[4] * t_safe**4
            )
            if index == len(segments) - 1:
                in_seg = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_seg = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_seg, cp_over_r * GAS_CONSTANT_J, result)
        return result

    def h_j_mol(self, temperature: float | jax.Array) -> float | jax.Array:
        """Formation-referenced enthalpy ``dH_f(T)`` in J/mol at *temperature* (K).

        The NASA-7 ``a6/T`` term carries the formation-enthalpy offset, so
        ``H(T)`` tends to ``dH_f(0 K)`` (not 0) as ``T -> 0``.
        """
        t = float(temperature)
        coeffs = self._segment_for_temperature(t)
        h_rt = self._nasa_h_rt(coeffs, t)
        return h_rt * GAS_CONSTANT_J * t

    def h_j_mol_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable formation-referenced enthalpy ``dH_f(T)`` in J/mol.

        Out-of-range temperatures are clamped to the nearest segment endpoint
        (with a warning) instead of silently returning 0.0.
        """
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA"
        )

        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            c = jnp.asarray(coeffs_tuple, dtype=float)
            h_rt = (
                c[0]
                + c[1] * t_safe / 2.0
                + c[2] * t_safe**2 / 3.0
                + c[3] * t_safe**3 / 4.0
                + c[4] * t_safe**4 / 5.0
                + c[5] / t_safe
            )
            if index == len(segments) - 1:
                in_seg = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_seg = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_seg, h_rt * GAS_CONSTANT_J * t_clamped, result)
        return result


# ---------------------------------------------------------------------------
# NASA-9 piecewise polynomial
# ---------------------------------------------------------------------------

# Conversion factor: 1 eV = FARADAY J/mol (Faraday constant)
_EV_PER_J_MOL: float = FARADAY


@dataclass(frozen=True, slots=True)
class Nasa9GasThermo:
    """NASA-9 piecewise polynomial gas-phase free-energy correction.

    Each segment contains 9 coefficients (a1..a9) valid over a temperature
    sub-range.  The thermodynamic functions are::

        Cp/R  = a1/T**2 + a2/T + a3 + a4*T + a5*T**2 + a6*T**3 + a7*T**4
        H/RT  = -a1/T**2 + a2*ln(T)/T + a3 + a4*T/2 + a5*T**2/3
                + a6*T**3/4 + a7*T**4/5 + a8/T
        S/R   = -a1/(2*T**2) - a2/T + a3*ln(T) + a4*T + a5*T**2/2
                + a6*T**3/3 + a7*T**4/4 + a9

    The returned value is ``G(T) = dH_f(T) - T*S(T)`` in eV, where
    ``dH_f(T)`` is the *formation*-referenced enthalpy carried by the
    NASA-9 ``a8/T`` term: ``H(T)`` tends to ``dH_f(0 K)`` (not 0) as
    ``T -> 0``.  Internally G = H - T*S is computed in dimensionless form
    (H/RT - S/R) and then converted via R*T / eV_per_J_mol.  This datum
    differs from the 0 K reference of :class:`JanafGasThermo` and the
    partition-function models (see :class:`NasaGasThermo` for the mixing
    caveat).

    The eager variants raise ``ValueError`` for temperatures outside the full
    segment range; the JAX variants clamp to the nearest segment endpoint
    (matching JANAF's ``jnp.interp`` behaviour) and warn via
    ``jax.debug.callback``.
    """

    enthalpy_reference_k: ClassVar[float | None] = None

    segments: tuple[tuple[float, float, tuple[float, ...]], ...]
    # Each element: (T_low, T_high, (a1, a2, a3, a4, a5, a6, a7, a8, a9))

    def _segment_for_temperature(self, temperature: float) -> tuple[float, ...]:
        for t_min, t_max, coeffs in self.segments:
            if t_min <= temperature <= t_max:
                return coeffs
        if not self.segments:
            raise ValueError("NASA-9 thermo requires at least one segment")
        raise ValueError(
            f"temperature {temperature} K outside NASA-9 range "
            f"[{self.segments[0][0]}, {self.segments[-1][1]}] K"
        )

    @staticmethod
    def _nasa9_h_rt(coeffs: tuple[float, ...], t: float) -> float:
        a1, a2, a3, a4, a5, a6, a7, a8, _a9 = coeffs
        return (
            -a1 / (t * t)
            + a2 * math.log(t) / t
            + a3
            + a4 * t / 2.0
            + a5 * t**2 / 3.0
            + a6 * t**3 / 4.0
            + a7 * t**4 / 5.0
            + a8 / t
        )

    @staticmethod
    def _nasa9_s_r(coeffs: tuple[float, ...], t: float) -> float:
        a1, a2, a3, a4, a5, a6, a7, _a8, a9 = coeffs
        return (
            -a1 / (2.0 * t * t)
            - a2 / t
            + a3 * math.log(t)
            + a4 * t
            + a5 * t**2 / 2.0
            + a6 * t**3 / 3.0
            + a7 * t**4 / 4.0
            + a9
        )

    def cp_over_r(self, temperature: float) -> float:
        """Cp/R at *temperature* (K)."""
        coeffs = self._segment_for_temperature(float(temperature))
        a1, a2, a3, a4, a5, a6, a7, _a8, _a9 = coeffs
        t = float(temperature)
        return a1 / (t * t) + a2 / t + a3 + a4 * t + a5 * t**2 + a6 * t**3 + a7 * t**4

    def h_over_rt(self, temperature: float) -> float:
        """H/RT at *temperature* (K)."""
        coeffs = self._segment_for_temperature(float(temperature))
        return self._nasa9_h_rt(coeffs, float(temperature))

    def s_over_r(self, temperature: float) -> float:
        """S/R at *temperature* (K)."""
        coeffs = self._segment_for_temperature(float(temperature))
        return self._nasa9_s_r(coeffs, float(temperature))

    def cp_j_mol_k(self, temperature: float | jax.Array) -> float | jax.Array:
        """Heat capacity Cp in J/(mol*K) at *temperature* (K)."""
        t = float(temperature)
        return self.cp_over_r(t) * GAS_CONSTANT_J

    def cp_j_mol_k_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable Cp in J/(mol*K).

        Out-of-range temperatures are clamped to the nearest segment endpoint
        (with a warning) instead of silently returning 0.0.
        """
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA-9 thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA-9"
        )

        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            c = jnp.asarray(coeffs_tuple, dtype=float)
            cp_r = (
                c[0] / (t_safe * t_safe)
                + c[1] / t_safe
                + c[2]
                + c[3] * t_safe
                + c[4] * t_safe**2
                + c[5] * t_safe**3
                + c[6] * t_safe**4
            )
            if index == len(segments) - 1:
                in_seg = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_seg = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_seg, cp_r * GAS_CONSTANT_J, result)
        return result

    def h_j_mol(self, temperature: float | jax.Array) -> float | jax.Array:
        """Enthalpy H in J/mol at *temperature* (K)."""
        t = float(temperature)
        coeffs = self._segment_for_temperature(t)
        h_rt = self._nasa9_h_rt(coeffs, t)
        return h_rt * GAS_CONSTANT_J * t

    def h_j_mol_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable enthalpy H in J/mol.

        Out-of-range temperatures are clamped to the nearest segment endpoint
        (with a warning) instead of silently returning 0.0.
        """
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA-9 thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA-9"
        )

        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            c = jnp.asarray(coeffs_tuple, dtype=float)
            h_rt = (
                -c[0] / (t_safe * t_safe)
                + c[1] * jnp.log(t_safe) / t_safe
                + c[2]
                + c[3] * t_safe / 2.0
                + c[4] * t_safe**2 / 3.0
                + c[5] * t_safe**3 / 4.0
                + c[6] * t_safe**4 / 5.0
                + c[7] / t_safe
            )
            if index == len(segments) - 1:
                in_seg = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_seg = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_seg, h_rt * GAS_CONSTANT_J * t_clamped, result)
        return result

    def g_correction_ev(self, temperature: float) -> float:
        t = float(temperature)
        coeffs = self._segment_for_temperature(t)
        h_rt = self._nasa9_h_rt(coeffs, t)
        s_r = self._nasa9_s_r(coeffs, t)
        # G/R = T*(H/RT - S/R) => G [J/mol] = R*T*(H/RT - S/R)
        g_j_mol = GAS_CONSTANT_J * t * (h_rt - s_r)
        return g_j_mol / _EV_PER_J_MOL

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        temperature_array = jnp.asarray(temperature, dtype=float)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("NASA-9 thermo requires at least one segment")
        t_min_global = float(segments[0][0])
        t_max_global = float(segments[-1][1])

        _safe_debug_callback(
            _warn_if_out_of_range, temperature_array, t_min_global, t_max_global, "NASA-9"
        )

        # Clamp to the full segment range so out-of-range temperatures evaluate
        # at the nearest segment endpoint instead of silently returning 0.0
        # (consistent with the JANAF jnp.interp behaviour).
        t_clamped = jnp.clip(temperature_array, t_min_global, t_max_global)
        t_safe = jnp.maximum(t_clamped, 1.0e-12)
        result = jnp.zeros((), dtype=float)
        for index, (t_min, t_max, coeffs_tuple) in enumerate(segments):
            c = jnp.asarray(coeffs_tuple, dtype=float)
            h_rt = (
                -c[0] / (t_safe * t_safe)
                + c[1] * jnp.log(t_safe) / t_safe
                + c[2]
                + c[3] * t_safe / 2.0
                + c[4] * t_safe**2 / 3.0
                + c[5] * t_safe**3 / 4.0
                + c[6] * t_safe**4 / 5.0
                + c[7] / t_safe
            )
            s_r = (
                -c[0] / (2.0 * t_safe * t_safe)
                - c[1] / t_safe
                + c[2] * jnp.log(t_safe)
                + c[3] * t_safe
                + c[4] * t_safe**2 / 2.0
                + c[5] * t_safe**3 / 3.0
                + c[6] * t_safe**4 / 4.0
                + c[8]
            )
            g_j_mol = GAS_CONSTANT_J * t_clamped * (h_rt - s_r)
            g_ev = g_j_mol / _EV_PER_J_MOL
            if index == len(segments) - 1:
                in_segment = (t_clamped >= t_min) & (t_clamped <= t_max)
            else:
                in_segment = (t_clamped >= t_min) & (t_clamped < t_max)
            result = jnp.where(in_segment, g_ev, result)
        return result


# ---------------------------------------------------------------------------
# JANAF gas (tabulated NIST JANAF data)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JanafGasThermo:
    """Tabulated JANAF gas-phase free energy correction with strict range checks.

    The correction is ``[H(T) - H(0 K)] - T*S(T)`` in eV: the tabulated
    ``H - H(Tr)`` column is shifted by ``H(Tr) - H(0 K)`` (the 0 K row) so
    the enthalpy term is referenced to the species' own 0 K enthalpy, the
    same datum as :class:`IdealGasThermo` and :class:`HarmonicAdsorbateThermo`.
    NIST Shomate coefficients cannot express this datum (see
    :class:`ShomateGasThermo`).
    """

    enthalpy_reference_k: ClassVar[float | None] = 0.0

    temperatures_k: tuple[float, ...]
    h_minus_h_tr_kj_mol: tuple[float, ...]
    s_j_mol_k: tuple[float, ...]
    h_tr_minus_h0_kj_mol: float
    T_min: float
    T_max: float

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping[str, Any]]) -> JanafGasThermo:
        if not rows:
            raise ValueError("JANAF thermo requires at least one tabulated row")
        normalized = sorted(
            (
                float(row["temperature_k"]),
                float(row["Hminus_H_Tr"]),
                float(row["S"]),
            )
            for row in rows
        )
        temperatures_k = tuple(item[0] for item in normalized)
        h_minus_h_tr_kj_mol = tuple(item[1] for item in normalized)
        s_j_mol_k = tuple(item[2] for item in normalized)
        if len(temperatures_k) != len(set(temperatures_k)):
            raise ValueError("JANAF thermo temperatures must be unique")
        if any(
            right <= left for left, right in zip(temperatures_k, temperatures_k[1:], strict=False)
        ):
            raise ValueError("JANAF thermo temperatures must be strictly increasing")
        zero_index = next(
            (index for index, value in enumerate(temperatures_k) if abs(value) <= 1.0e-12),
            None,
        )
        if zero_index is None:
            raise ValueError("JANAF thermo requires a 0 K reference row")
        return cls(
            temperatures_k=temperatures_k,
            h_minus_h_tr_kj_mol=h_minus_h_tr_kj_mol,
            s_j_mol_k=s_j_mol_k,
            h_tr_minus_h0_kj_mol=-h_minus_h_tr_kj_mol[zero_index],
            T_min=temperatures_k[0],
            T_max=temperatures_k[-1],
        )

    def _check_temperature(self, temperature: float) -> float:
        evaluated_temperature = float(temperature)
        if evaluated_temperature < self.T_min or evaluated_temperature > self.T_max:
            raise ValueError(
                f"temperature {evaluated_temperature} K outside JANAF tabulated range "
                f"[{self.T_min}, {self.T_max}] K"
            )
        return evaluated_temperature

    def _check_temperature_jax(self, temperature: jax.Array) -> None:
        if not isinstance(temperature, jax.core.Tracer):
            self._check_temperature(float(temperature))
            return

        def _callback(value: Any) -> None:
            self._check_temperature(float(value))

        _safe_debug_callback(_callback, temperature)

    def _interp_scalar(self, temperature: float, values: tuple[float, ...]) -> float:
        return float(
            jnp.interp(
                jnp.asarray(temperature, dtype=float),
                jnp.asarray(self.temperatures_k, dtype=float),
                jnp.asarray(values, dtype=float),
            )
        )

    def cp_j_mol_k(self, temperature: float | jax.Array) -> float | jax.Array:
        """Heat capacity Cp in J/(mol*K) at *temperature* (K) via finite difference on H."""
        evaluated_temperature = self._check_temperature(float(temperature))
        # JANAF tables store S in J/(mol*K) -- numerically differentiate H for Cp
        # Cp = dH/dT; approximate with central difference on tabulated data
        dt = 0.5  # K
        t_lo = max(evaluated_temperature - dt, self.T_min)
        t_hi = min(evaluated_temperature + dt, self.T_max)
        h_lo = (
            self._interp_scalar(t_lo, self.h_minus_h_tr_kj_mol) + self.h_tr_minus_h0_kj_mol
        ) * 1000.0  # J/mol
        h_hi = (
            self._interp_scalar(t_hi, self.h_minus_h_tr_kj_mol) + self.h_tr_minus_h0_kj_mol
        ) * 1000.0  # J/mol
        return (h_hi - h_lo) / max(t_hi - t_lo, 1.0e-12)

    def cp_j_mol_k_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable Cp in J/(mol*K) via finite difference on interpolated H."""
        temperature_array = jnp.asarray(temperature, dtype=float)
        dt = 0.5
        t_lo = jnp.maximum(temperature_array - dt, self.T_min)
        t_hi = jnp.minimum(temperature_array + dt, self.T_max)
        h_lo = (
            jnp.interp(
                t_lo,
                jnp.asarray(self.temperatures_k, dtype=float),
                jnp.asarray(self.h_minus_h_tr_kj_mol, dtype=float),
            )
            + self.h_tr_minus_h0_kj_mol
        ) * 1000.0
        h_hi = (
            jnp.interp(
                t_hi,
                jnp.asarray(self.temperatures_k, dtype=float),
                jnp.asarray(self.h_minus_h_tr_kj_mol, dtype=float),
            )
            + self.h_tr_minus_h0_kj_mol
        ) * 1000.0
        return (h_hi - h_lo) / jnp.maximum(t_hi - t_lo, 1.0e-12)

    def h_j_mol(self, temperature: float | jax.Array) -> float | jax.Array:
        """Enthalpy H in J/mol at *temperature* (K), relative to 0 K."""
        evaluated_temperature = self._check_temperature(float(temperature))
        h_kj = (
            self._interp_scalar(evaluated_temperature, self.h_minus_h_tr_kj_mol)
            + self.h_tr_minus_h0_kj_mol
        )
        return h_kj * 1000.0

    def h_j_mol_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable enthalpy H in J/mol."""
        temperature_array = jnp.asarray(temperature, dtype=float)
        h_kj = (
            jnp.interp(
                temperature_array,
                jnp.asarray(self.temperatures_k, dtype=float),
                jnp.asarray(self.h_minus_h_tr_kj_mol, dtype=float),
            )
            + self.h_tr_minus_h0_kj_mol
        )
        return h_kj * 1000.0

    def g_correction_ev(self, temperature: float) -> float:
        evaluated_temperature = self._check_temperature(temperature)
        h_minus_h_tr_kj_mol = self._interp_scalar(evaluated_temperature, self.h_minus_h_tr_kj_mol)
        s_ev_per_k = self._interp_scalar(evaluated_temperature, self.s_j_mol_k) / FARADAY
        h_ev = (h_minus_h_tr_kj_mol + self.h_tr_minus_h0_kj_mol) * (1000.0 / FARADAY)
        return h_ev - evaluated_temperature * s_ev_per_k

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        temperature_array = jnp.asarray(temperature, dtype=float)
        self._check_temperature_jax(temperature_array)
        h_minus_h_tr_kj_mol = jnp.interp(
            temperature_array,
            jnp.asarray(self.temperatures_k, dtype=float),
            jnp.asarray(self.h_minus_h_tr_kj_mol, dtype=float),
        )
        s_ev_per_k = (
            jnp.interp(
                temperature_array,
                jnp.asarray(self.temperatures_k, dtype=float),
                jnp.asarray(self.s_j_mol_k, dtype=float),
            )
            / FARADAY
        )
        h_ev = (h_minus_h_tr_kj_mol + self.h_tr_minus_h0_kj_mol) * (1000.0 / FARADAY)
        return h_ev - temperature_array * s_ev_per_k


# ---------------------------------------------------------------------------
# Shomate gas (NIST polynomial)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShomateGasThermo:
    """NIST Shomate polynomial for gas-phase free energy corrections.

    NIST reference: ``https://webbook.nist.gov/chemistry/``

    T_reduced = T[K] / 1000

    H(T) - H_deg(298.15K) = A*t + B*t^2/2 + C*t^3/3 + D*t^4/4 - E/t + F - H  [kJ/mol]
    S_deg(T)              = A*ln(t) + B*t + C*t^2/2 + D*t^3/3 - E/(2*t^2) + G [J/mol/K]

    The correction returned is::

        g_correction = [dH_f(T) - dH_f(298.15 K)] - T*S(T)   (all in eV)

    i.e. the sensible *formation* enthalpy referenced to 298.15 K minus the
    absolute entropy term.  NIST Shomate coefficients reference enthalpies
    to the 298.15 K formation enthalpy (coefficient ``H``), and
    ``H(T) - H(0 K)`` is not expressible from these coefficients alone, so
    this model cannot be converted to the 0 K enthalpy datum used by
    :class:`JanafGasThermo` and the partition-function models.  Mixing
    Shomate-corrected gas species with JANAF-corrected (0 K reference)
    species in one reaction therefore shifts the reaction free energy by the
    constant ``+-[H(298.15 K) - H(0 K)]`` per gas molecule (typically
    0.05-0.15 eV); :func:`hetkin.thermo.access.compile_thermo_bundle` warns
    when such bundles are compiled.  Users must absorb the datum difference
    into ``formation_energy_ev``.
    """

    enthalpy_reference_k: ClassVar[float | None] = 298.15

    A: float
    B: float
    C: float
    D: float
    E: float
    F: float
    G: float
    H: float
    T_min: float = 298.0
    T_max: float = 6000.0

    # Conversion from J/mol to eV: 1 eV = FARADAY J/mol, so 1 kJ/mol = 1000/FARADAY eV.
    _KJ_MOL_TO_EV: float = field(default=1000.0 / FARADAY, init=False, repr=False)
    _J_MOL_K_TO_EV_K: float = field(default=1.0 / FARADAY, init=False, repr=False)

    def _h_minus_h298_kj_mol(self, T: float) -> float:
        t = T / 1000.0
        return (
            self.A * t
            + self.B * t**2 / 2.0
            + self.C * t**3 / 3.0
            + self.D * t**4 / 4.0
            - self.E / t
            + self.F
            - self.H
        )

    def _s_j_mol_k(self, T: float) -> float:
        t = T / 1000.0
        if t <= 0:
            return 0.0
        return (
            self.A * math.log(t)
            + self.B * t
            + self.C * t**2 / 2.0
            + self.D * t**3 / 3.0
            - self.E / (2.0 * t**2)
            + self.G
        )

    def cp_j_mol_k(self, temperature: float | jax.Array) -> float | jax.Array:
        """Heat capacity Cp in J/(mol*K) at *temperature* (K).

        Shomate: Cp = A + B*t + C*t^2 + D*t^3 + E/t^2   with t = T/1000.
        """
        t = float(temperature) / 1000.0
        return self.A + self.B * t + self.C * t**2 + self.D * t**3 + self.E / (t**2)

    def cp_j_mol_k_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable Cp in J/(mol*K)."""
        t = jnp.maximum(temperature / 1000.0, 1.0e-6)
        return self.A + self.B * t + self.C * t**2 + self.D * t**3 + self.E / (t**2)

    def h_j_mol(self, temperature: float | jax.Array) -> float | jax.Array:
        """Sensible enthalpy H(T) - H(298.15 K) in J/mol.

        NIST WebBook Shomate ``H`` stores standard enthalpy of formation
        Delta_f H^o(298.15 K); ``F - H`` already subtracts that reference
        offset so the polynomial evaluates purely thermal enthalpy.
        """
        return self._h_minus_h298_kj_mol(float(temperature)) * 1000.0

    def h_j_mol_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-differentiable sensible enthalpy H(T) - H(298.15 K) in J/mol."""
        t = jnp.maximum(temperature / 1000.0, 1.0e-6)
        dh_kj = (
            self.A * t
            + self.B * t**2 / 2.0
            + self.C * t**3 / 3.0
            + self.D * t**4 / 4.0
            - self.E / t
            + self.F
            - self.H
        )
        return dh_kj * 1000.0

    def g_correction_ev(self, temperature: float) -> float:
        # Sensible formation enthalpy [dH_f(T) - dH_f(298.15 K)] in kJ/mol -> eV
        # (the NIST Shomate ``H`` coefficient is deliberately NOT added: the
        # enthalpy reference stays at 298.15 K, see ``enthalpy_reference_k``).
        h_ev = self._h_minus_h298_kj_mol(temperature) * (1000.0 / FARADAY)
        s_ev_k = self._s_j_mol_k(temperature) / FARADAY
        return h_ev - temperature * s_ev_k

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        t = temperature / 1000.0
        t_safe = jnp.maximum(t, 1.0e-6)
        dH_kj = (
            self.A * t_safe
            + self.B * t_safe**2 / 2.0
            + self.C * t_safe**3 / 3.0
            + self.D * t_safe**4 / 4.0
            - self.E / t_safe
            + self.F
            - self.H
        )
        h_ev = dH_kj * (1000.0 / FARADAY)

        S_j_mol_k = (
            self.A * jnp.log(t_safe)
            + self.B * t_safe
            + self.C * t_safe**2 / 2.0
            + self.D * t_safe**3 / 3.0
            - self.E / (2.0 * t_safe**2)
            + self.G
        )
        s_ev_k = S_j_mol_k / FARADAY
        return h_ev - temperature * s_ev_k


# ---------------------------------------------------------------------------
# Hindered adsorbate (hindered translator + hindered rotor + harmonic vib)
# ---------------------------------------------------------------------------

# eV -> joule: exact SI ratio h[J*s] / h[eV*s]
_EV_TO_J: float = _H_J / PLANCK_EV_S


def _hindered_1d_log_partition(
    barrier_ev: float, frequency_hz: float, k_t_ev: float, log_sigma: float
) -> float:
    """Eager ``ln(q_1d)`` of one hindered translator/rotor mode.

    Implements the Sprowl-Campbell-Arnadottir partition function (J. Phys.
    Chem. C 2016, 120, 9719-9727, eqs 3-13 for the translator and eqs 14-20
    for the rotor; reproduced as eqs 2.4.8-2.4.9 of B. Thornbury's Oregon
    State University dissertation, 2022) in the numerically stable form

        ln(q_1d) = 0.5*ln(pi) + 0.5*ln(r/T*) - 1/(2*T*) - ln(1 - exp(-1/T*))
                   + 1/(2*(1 + 8*r)*T*) + ln(i0e(r/(2*T*))) + log_sigma

    with the dimensionless barrier ``r = barrier/(h*nu)``, dimensionless
    temperature ``T* = kT/(h*nu)`` and ``i0e`` the exponentially scaled
    modified Bessel function of the first kind (``ln I0(x) = ln(i0e(x)) +
    x`` cancels the ``-r/(2*T*)`` Boltzmann factor exactly, keeping deep
    barriers finite).  ``log_sigma`` carries the degeneracy/symmetry
    bookkeeping (``ln(rot_periodicity / rot_symmetry_number)`` for the rotor,
    0 for the translator).
    """
    from scipy.special import i0e  # type: ignore[import-untyped]

    hnu_ev = PLANCK_EV_S * frequency_hz
    t_star = k_t_ev / hnu_ev
    if t_star <= 0.0:
        # kT underflow: exact T -> 0 limit, F = (h*nu/2) * (1 - 1/(1 + 8*r)).
        return (-0.5 * hnu_ev * (1.0 - 1.0 / (1.0 + 8.0 * barrier_ev / hnu_ev))) / max(
            k_t_ev, 1.0e-300
        )
    r = barrier_ev / hnu_ev
    u = 1.0 / t_star
    x = r / (2.0 * t_star)
    return (
        0.5 * math.log(math.pi)
        + 0.5 * math.log(r / t_star)
        - 0.5 * u
        - math.log(-math.expm1(-u))
        + 1.0 / (2.0 * (1.0 + 8.0 * r) * t_star)
        + math.log(i0e(x))
        + log_sigma
    )


def _hindered_1d_log_partition_jax(
    barrier_ev: float, frequency_hz: float, k_t_ev: jax.Array, log_sigma: float
) -> jax.Array:
    """JAX-traced twin of :func:`_hindered_1d_log_partition` (same derivation).

    Only ``k_t_ev`` is traced; ``barrier_ev`` and ``frequency_hz`` are static
    dataclass parameters reduced to Python floats at trace time.  The
    dimensionless temperature is floored so the expression stays finite for
    ``T <= 0`` lanes; callers select the analytic ``T -> 0`` limit with
    ``jnp.where``.
    """
    hnu_ev = PLANCK_EV_S * frequency_hz
    t_star = jnp.maximum(jnp.asarray(k_t_ev, dtype=float) / hnu_ev, 1.0e-12)
    r = barrier_ev / hnu_ev
    u = 1.0 / t_star
    x = r / (2.0 * t_star)
    return (
        0.5 * math.log(math.pi)
        + 0.5 * (math.log(r) - jnp.log(t_star))
        - 0.5 * u
        - jnp.log(-jnp.expm1(-u))
        + 1.0 / (2.0 * (1.0 + 8.0 * r) * t_star)
        + jnp.log(jax.scipy.special.i0e(x))
        + log_sigma
    )


@dataclass(frozen=True, slots=True)
class HinderedAdsorbateThermo:
    """Hindered translator / hindered rotor model for weakly bound adsorbates.

    Two surface-parallel translational modes are treated as a 2D hindered
    translator over a sinusoidal site potential and one mode as a 1D hindered
    rotor; the remaining ``vib_frequencies_cm1`` modes stay harmonic.  The
    partition functions follow Sprowl, Campbell & Arnadottir, J. Phys. Chem.
    C 2016, 120, 9719-9727 ("Hindered Translator and Hindered Rotor Models
    for Adsorbates: Partition Functions and Entropies"), eqs 3-13
    (translator) and eqs 14-20 (rotor); see :func:`_hindered_1d_log_partition`
    for the closed form.  Each 1D factor contributes ``F = -kB*T*ln(q_1d)``;
    the 2D translator is the square of the per-dimension factor over one
    adsorption site (``M = 1``), and the rotor is normalised by the
    degeneracy ``rot_periodicity`` (equivalent minima per full rotation) and
    the symmetry number ``rot_symmetry_number`` so that its two limits are
    the canonical textbook functions::

        barrier -> 0:   q = sqrt(8 pi^3 I kT / h^2) / sigma   (free rotor)
        barrier -> inf: q = n * q_HO(nu_r) / sigma            (n-fold librations)

    Characteristic frequencies from the barrier curvatures (reference eqs
    2 and 15):

        nu_t = sqrt(W_t / (2 m b^2))          with b = sqrt(site_area_ang2)
        nu_r = (1 / 2pi) * sqrt(n^2 W_r / (2 I_r))

    ``I_r`` is ``rot_moment_of_inertia_amu_ang2``.  The
    ``exp(1/(2 (1+8r) T*))`` factor is the reference's zero-point-energy
    correction: in the free limit (barrier -> 0) it removes the harmonic
    zero-point suppression, and for barrier -> inf the model reduces to
    quantum harmonic oscillators at ``nu_t`` / ``nu_r`` with ground-state
    energy ``(h*nu/2) * (1 - 1/(1 + 8*r))``.  Both limits are asserted
    numerically in ``tests/unit/test_thermo_regressions.py``.

    Barriers are in eV.  ``rot_barrier_ev > 0`` requires
    ``rot_moment_of_inertia_amu_ang2``; ``rot_barrier_ev == 0`` yields the
    classical free rotor when an inertia is supplied and no rotational mode
    otherwise.  ``trans_barrier_ev == 0`` yields the ideal 2D translator on
    one site cell (the barrier -> 0 limit of the same model).  The free
    energy correction is relative to the bare 0 K electronic energy (ZPE
    included), like the other adsorbate models.
    """

    vib_frequencies_cm1: tuple[float, ...]  # pure harmonic modes (excluding hindered ones)
    trans_barrier_ev: float  # 2D hindered translation barrier
    rot_barrier_ev: float  # 1D hindered rotation barrier
    mass_amu: float  # molecular mass
    site_area_ang2: float  # area per site in Å² (b = sqrt(area), 4-fold-site convention)
    rot_moment_of_inertia_amu_ang2: float | None = None  # reduced moment of inertia I_r
    rot_periodicity: float = 1.0  # equivalent minima per full rotation (n in the reference)
    rot_symmetry_number: float = 1.0  # rotational symmetry factor sigma
    enthalpy_reference_k: ClassVar[float | None] = 0.0

    def __post_init__(self) -> None:
        for name in ("trans_barrier_ev", "rot_barrier_ev"):
            raw = getattr(self, name)
            value = float(raw)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0; got {raw!r}")
        if not math.isfinite(self.mass_amu) or self.mass_amu <= 0.0:
            raise ValueError(f"mass_amu must be finite and > 0; got {self.mass_amu!r}")
        if not math.isfinite(self.site_area_ang2) or self.site_area_ang2 <= 0.0:
            raise ValueError(f"site_area_ang2 must be finite and > 0; got {self.site_area_ang2!r}")
        if not math.isfinite(self.rot_periodicity) or self.rot_periodicity <= 0.0:
            raise ValueError(
                f"rot_periodicity must be finite and > 0; got {self.rot_periodicity!r}"
            )
        if not math.isfinite(self.rot_symmetry_number) or self.rot_symmetry_number <= 0.0:
            raise ValueError(
                f"rot_symmetry_number must be finite and > 0; got {self.rot_symmetry_number!r}"
            )
        if self.rot_moment_of_inertia_amu_ang2 is not None:
            inertia = float(self.rot_moment_of_inertia_amu_ang2)
            if not math.isfinite(inertia) or inertia <= 0.0:
                raise ValueError(
                    "rot_moment_of_inertia_amu_ang2 must be finite and > 0; "
                    f"got {self.rot_moment_of_inertia_amu_ang2!r}"
                )
        if self.rot_barrier_ev > 0.0 and self.rot_moment_of_inertia_amu_ang2 is None:
            raise ValueError(
                "rot_moment_of_inertia_amu_ang2 is required when rot_barrier_ev > 0: "
                "the hindered-rotor frequency nu_r = sqrt(n^2 W_r / (2 I_r)) / (2 pi) "
                "needs the reduced moment of inertia"
            )

    def _trans_frequency_hz(self) -> float:
        """Translator characteristic frequency ``nu_t = sqrt(W_t / (2 m b^2))`` (Hz)."""
        b_m = math.sqrt(self.site_area_ang2) * _ANG_M
        w_j = self.trans_barrier_ev * _EV_TO_J
        return math.sqrt(w_j / (2.0 * self.mass_amu * _AMU_KG * b_m * b_m))

    def _rot_frequency_hz(self) -> float:
        """Rotor characteristic frequency ``nu_r = sqrt(n^2 W_r / (2 I_r)) / (2 pi)`` (Hz)."""
        inertia = self.rot_moment_of_inertia_amu_ang2
        assert inertia is not None  # __post_init__ guarantees I_r when rot_barrier_ev > 0
        inertia_kg_m2 = float(inertia) * _AMU_KG * _ANG_M**2
        w_j = self.rot_barrier_ev * _EV_TO_J
        return math.sqrt(self.rot_periodicity**2 * w_j / (2.0 * inertia_kg_m2)) / (2.0 * math.pi)

    def _hindered_zero_point_ev(self) -> float:
        """``T -> 0`` limit of the hindered modes ``(h*nu/2) * (1 - 1/(1 + 8r))``."""
        total = 0.0
        if self.trans_barrier_ev > 0.0:
            hnu_ev = PLANCK_EV_S * self._trans_frequency_hz()
            r = self.trans_barrier_ev / hnu_ev
            total += hnu_ev * (1.0 - 1.0 / (1.0 + 8.0 * r))  # two dimensions
        if self.rot_barrier_ev > 0.0:
            hnu_ev = PLANCK_EV_S * self._rot_frequency_hz()
            r = self.rot_barrier_ev / hnu_ev
            total += 0.5 * hnu_ev * (1.0 - 1.0 / (1.0 + 8.0 * r))
        return total

    def _harmonic_vib(self, kT: float) -> tuple[float, float]:
        """ZPE + harmonic H_vib, TS_vib for pure vibrational modes."""
        zpe = 0.0
        h_vib = 0.0
        ts_vib = 0.0
        for nu in self.vib_frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            zpe += 0.5 * h_nu
            if kT < 1.0e-12:
                continue
            u = h_nu / kT
            u_safe = min(u, 700.0)
            exp_u = math.exp(u_safe)
            h_vib += h_nu / (exp_u - 1.0)
            ts_vib += kT * (u_safe / (exp_u - 1.0) - math.log(1.0 - math.exp(-u_safe)))
        return zpe + h_vib, ts_vib

    def _trans_free_energy_ev(self, k_t_ev: float) -> float:
        """2D hindered translator free energy (eV) at ``kT = k_t_ev``."""
        if self.trans_barrier_ev <= 0.0:
            # Ideal 2D translator over one site cell (the barrier -> 0 limit
            # of the Sprowl model): q = (2*pi*m*kT/h^2) * b^2.
            mass_kg = self.mass_amu * _AMU_KG
            b_m = math.sqrt(self.site_area_ang2) * _ANG_M
            q_2d = 2.0 * math.pi * mass_kg * (k_t_ev * _EV_TO_J) * b_m * b_m / _H_J**2
            return -k_t_ev * math.log(q_2d)
        nu_hz = self._trans_frequency_hz()
        ln_q_1d = _hindered_1d_log_partition(self.trans_barrier_ev, nu_hz, k_t_ev, 0.0)
        return -2.0 * k_t_ev * ln_q_1d

    def _rot_free_energy_ev(self, k_t_ev: float) -> float:
        """1D hindered rotor free energy (eV) at ``kT = k_t_ev``."""
        if self.rot_barrier_ev <= 0.0:
            if self.rot_moment_of_inertia_amu_ang2 is None:
                return 0.0  # no rotational mode specified
            # Classical free rotor (barrier -> 0 limit of the normalised
            # rotor partition function): q = sqrt(8*pi^3*I*kT/h^2) / sigma.
            inertia_kg_m2 = float(self.rot_moment_of_inertia_amu_ang2) * _AMU_KG * _ANG_M**2
            q_rot = (
                math.sqrt(8.0 * math.pi**3 * inertia_kg_m2 * (k_t_ev * _EV_TO_J) / _H_J**2)
                / self.rot_symmetry_number
            )
            return -k_t_ev * math.log(q_rot)
        nu_hz = self._rot_frequency_hz()
        ln_q_rot = _hindered_1d_log_partition(
            self.rot_barrier_ev,
            nu_hz,
            k_t_ev,
            math.log(self.rot_periodicity / self.rot_symmetry_number),
        )
        return -k_t_ev * ln_q_rot

    def g_correction_ev(self, temperature: float) -> float:
        k_t_ev = K_B_EV * temperature
        h_vib, ts_vib = self._harmonic_vib(k_t_ev)
        if temperature <= 0.0:
            # Zero-point of the harmonic modes plus the barrier-corrected
            # zero point of the hindered modes.
            return h_vib - ts_vib + self._hindered_zero_point_ev()
        return (
            h_vib - ts_vib + self._trans_free_energy_ev(k_t_ev) + self._rot_free_energy_ev(k_t_ev)
        )

    def g_correction_jax(self, temperature: jax.Array) -> jax.Array:
        """JAX-traced variant of :meth:`g_correction_ev` (same partition functions)."""
        t_arr = jnp.asarray(temperature, dtype=float)
        k_t = K_B_EV * t_arr
        k_t_safe = jnp.maximum(k_t, 1.0e-12)
        above_floor = k_t > 1.0e-12

        zpe_scalar = 0.5 * sum(_CM1_TO_EV * nu for nu in self.vib_frequencies_cm1)
        h_vib = jnp.zeros((), dtype=float)
        ts_vib = jnp.zeros((), dtype=float)
        for nu in self.vib_frequencies_cm1:
            h_nu = _CM1_TO_EV * nu
            u = h_nu / k_t_safe
            u_clamped = jnp.minimum(u, 700.0)
            exp_u = jnp.exp(u_clamped)
            h_vib = h_vib + jnp.where(above_floor, h_nu / (exp_u - 1.0), 0.0)
            ts_vib = ts_vib + jnp.where(
                above_floor,
                k_t * (u_clamped / (exp_u - 1.0) - jnp.log(1.0 - jnp.exp(-u_clamped))),
                0.0,
            )

        if self.trans_barrier_ev > 0.0:
            ln_q_trans = 2.0 * _hindered_1d_log_partition_jax(
                self.trans_barrier_ev, self._trans_frequency_hz(), k_t_safe, 0.0
            )
        else:
            # Ideal 2D translator on one site cell (barrier -> 0 limit)
            mass_kg = self.mass_amu * _AMU_KG
            b_m = math.sqrt(self.site_area_ang2) * _ANG_M
            log_q_prefactor = math.log(2.0 * math.pi * mass_kg * _EV_TO_J * b_m * b_m / _H_J**2)
            ln_q_trans = log_q_prefactor + jnp.log(k_t_safe)

        if self.rot_barrier_ev > 0.0:
            ln_q_rot = _hindered_1d_log_partition_jax(
                self.rot_barrier_ev,
                self._rot_frequency_hz(),
                k_t_safe,
                math.log(self.rot_periodicity / self.rot_symmetry_number),
            )
        elif self.rot_moment_of_inertia_amu_ang2 is not None:
            # Classical free rotor (barrier -> 0 limit)
            inertia_kg_m2 = float(self.rot_moment_of_inertia_amu_ang2) * _AMU_KG * _ANG_M**2
            log_q_prefactor = 0.5 * math.log(8.0 * math.pi**3 * inertia_kg_m2 * _EV_TO_J / _H_J**2)
            ln_q_rot = (
                log_q_prefactor + 0.5 * jnp.log(k_t_safe) - math.log(self.rot_symmetry_number)
            )
        else:
            ln_q_rot = jnp.zeros((), dtype=float)

        total = (
            jnp.asarray(zpe_scalar, dtype=float)
            + h_vib
            - ts_vib
            - k_t_safe * (ln_q_trans + ln_q_rot)
        )
        zero_limit = jnp.asarray(zpe_scalar + self._hindered_zero_point_ev(), dtype=float)
        return jnp.where(above_floor, total, zero_limit)


# ---------------------------------------------------------------------------
# Wiring helpers: thermo models <-> equilibrium / multiphase paths
# ---------------------------------------------------------------------------
#
# These functions are the single junction point between the temperature-
# dependent thermo models above and the equilibrium / multiphase / isotherm
# analysis paths (``hetkin.core.equilibrium``, ``hetkin.meanfield.multiphase``,
# ``hetkin.analysis.isotherm``).  They stay pure array transforms on
# ``(thermo_models, species_names, temperature)`` so the consuming modules
# never need to reach into model internals.


def _thermo_temperature_bounds_model(model: object) -> tuple[float, float] | None:
    """Valid temperature range of a thermo model, if it declares one.

    Mirrors ``hetkin.core.thermo._thermo_temperature_bounds`` locally so this
    module can clamp temperatures without importing the core package (which
    imports this module only under ``TYPE_CHECKING``).
    """
    segments = getattr(model, "segments", None)
    if isinstance(segments, tuple) and segments:
        lowers: list[float] = []
        uppers: list[float] = []
        for segment in segments:
            if not isinstance(segment, tuple) or len(segment) < 2:
                continue
            lower = float(segment[0])
            upper = float(segment[1])
            if math.isfinite(lower) and math.isfinite(upper):
                lowers.append(lower)
                uppers.append(upper)
        if lowers and uppers:
            return min(lowers), max(uppers)
    if model.__class__.__name__ == "JanafGasThermo":
        t_min_attr = getattr(model, "T_min", None)
        t_max_attr = getattr(model, "T_max", None)
        if not isinstance(t_min_attr, (int, float)) or not isinstance(t_max_attr, (int, float)):
            return None
        lower_value = float(t_min_attr)
        upper_value = float(t_max_attr)
        if math.isfinite(lower_value) and math.isfinite(upper_value):
            return lower_value, upper_value
    return None


def species_free_energy_corrections(
    thermo_models: Mapping[str, ThermoModel],
    species_names: Sequence[str],
    temperature: float | jax.Array,
) -> jax.Array:
    """Per-species temperature-dependent free-energy corrections (eV).

    ``thermo_models`` maps species names to models exposing
    ``g_correction_jax(temperature)``; species without a model contribute 0.
    Out-of-range temperatures are clamped to the model's valid range with a
    ``UserWarning`` (matching the runtime behaviour of the compiled path).
    ``jit``/``vmap``-compatible: the loop over species iterates static names,
    only ``temperature`` is traced.
    """
    temperature_array = jnp.asarray(temperature, dtype=float)
    corrections = jnp.zeros((len(species_names),), dtype=float)
    for index, name in enumerate(species_names):
        model = thermo_models.get(name)
        if model is None:
            continue
        bounds = _thermo_temperature_bounds_model(model)
        if bounds is None:
            model_temperature = temperature_array
        else:
            lower = max(float(bounds[0]), 1.0e-12)
            upper = max(float(bounds[1]), lower)
            model_temperature = jnp.clip(temperature_array, lower, upper)
        corrections = corrections.at[index].set(model.g_correction_jax(model_temperature))
    return corrections


def effective_species_energies(
    base_energies_ev: jax.Array,
    thermo_models: Mapping[str, ThermoModel],
    species_names: Sequence[str],
    temperature: float | jax.Array,
) -> jax.Array:
    """Base species energies plus thermo-model free-energy corrections (eV).

    Convenience composition of :func:`species_free_energy_corrections` on top
    of a static (e.g. DFT) energy vector; this is the energy input the
    equilibrium and multiphase paths expect.
    """
    base = jnp.asarray(base_energies_ev, dtype=float)
    return base + species_free_energy_corrections(thermo_models, species_names, temperature)


def equilibrium_constant_from_gibbs(
    delta_g_ev: float | jax.Array,
    temperature: float | jax.Array,
    *,
    boltzmann_ev_per_k: float | None = None,
) -> jax.Array:
    """``Keq = exp(-dG / (k_B T))`` for one reaction free-energy change.

    Scalar or array input; ``jit``/``vmap``-compatible.
    """
    kT = (K_B_EV if boltzmann_ev_per_k is None else boltzmann_ev_per_k) * jnp.asarray(
        temperature, dtype=float
    )
    return jnp.exp(-jnp.asarray(delta_g_ev, dtype=float) / jnp.maximum(kT, 1.0e-300))


def gibbs_from_equilibrium_constant(
    keq: float | jax.Array,
    temperature: float | jax.Array,
    *,
    boltzmann_ev_per_k: float | None = None,
) -> jax.Array:
    """Inverse of :func:`equilibrium_constant_from_gibbs`: ``dG = -k_B T ln Keq``."""
    kT = (K_B_EV if boltzmann_ev_per_k is None else boltzmann_ev_per_k) * jnp.asarray(
        temperature, dtype=float
    )
    return -kT * jnp.log(jnp.asarray(keq, dtype=float))
