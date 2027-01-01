"""1D Generalized Modified Poisson--Nernst--Planck (GMPNP) and EDL solver.

Resolves both the nanometer-scale Stern/diffuse electrical double layer (EDL)
and the tens-of-micrometers Nernst diffusion boundary layer simultaneously on
geometrically stretched finite-volume grids in pure JAX, including:

* Full electrostatic Poisson potential with Stern-layer Robin capacitance
  boundary condition (``sigma = C_S * ((U_M - U_PZC) - phi_OHP)``)
* Bikerman / Kilic--Bazant--Ajdari finite ion-size steric exclusion
  (``phi_steric = sum_i a_i^3 N_A c_i``, activity ``gamma = 1 / (1 - phi_steric)``)
* Optional Booth electric-field dielectric saturation in the diffuse layer
* Scharfetter--Gummel exponential finite-volume fluxes (unconditionally positive
  and oscillation-free across multi-volt potential drops)
* Coupling to surface microkinetics with local activity, local pH, Frumkin OHP
  potential drop, and Stern electric-field dipole/polarizability shifts
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal, cast

from diffrax import Kvaerno3, ODETerm, PIDController, SaveAt, diffeqsolve
import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.components import (
    RuntimeContext,
    RuntimeControls,
    RuntimeParameters,
    StateSpec,
)
from hetkin.core.units import (
    AVOGADRO_PER_MOL as _AVOGADRO,
    ELEMENTARY_CHARGE_C as _ELEMENTARY_CHARGE_C,
    FARADAY,
    GAS_CONSTANT_J,
)
from hetkin.electrochem.barriers import smooth_max2, smooth_max3
from hetkin.electrochem.ir_drop import solve_ir_drop
from hetkin.transport.grid import FiniteVolumeGrid1D

_VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
_DEFAULT_SITE_DENSITY_MOL_M2 = 1.0e15 * 1.0e4 / _AVOGADRO
_ANGSTROM_PER_M = 1.0e10

_PNP_SS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_PNP_ODE_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_COUPLED_EDL_SS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_COUPLED_EDL_ODE_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)


def _bernoulli(eta: jax.Array) -> jax.Array:
    """Smooth, NaN-free Bernoulli function ``eta / (exp(eta) - 1)`` for AD/JAX."""
    eta_c = jnp.clip(eta, -160.0, 160.0)
    small = jnp.abs(eta_c) < 1.0e-4
    safe_eta = jnp.where(small, 1.0, eta_c)
    exact = safe_eta / jnp.expm1(safe_eta)
    taylor = 1.0 - 0.5 * eta_c + (eta_c * eta_c) / 12.0 - jnp.power(eta_c, 4) / 720.0
    return jnp.where(small, taylor, exact)


def _booth_permittivity(
    e_field_v_m: jax.Array,
    *,
    eps_0_rel: jax.Array | float,
    temperature_k: jax.Array | float,
) -> jax.Array:
    """Booth (1951) field-dependent relative permittivity of aqueous electrolyte."""
    n_sq = 1.77
    temp_arr = jnp.maximum(jnp.asarray(temperature_k, dtype=float), 1.0)
    beta = 1.41e-8 * (298.15 / temp_arr)
    e_abs = jnp.sqrt(e_field_v_m * e_field_v_m + 1.0e-12)
    x = jnp.clip(beta * e_abs, 0.0, 500.0)
    small = x < 1.0e-3
    safe_x = jnp.where(small, 1.0, x)
    langevin_exact = 1.0 / jnp.tanh(safe_x) - 1.0 / safe_x
    langevin_taylor = x / 3.0 - (x * x * x) / 45.0
    langevin = jnp.where(small, langevin_taylor, langevin_exact)
    ratio = jnp.where(small, 1.0 - (x * x) / 15.0, 3.0 * langevin / safe_x)
    return n_sq + (jnp.asarray(eps_0_rel, dtype=float) - n_sq) * ratio


# Smooth saturation floor for the Bikerman solvent free fraction (1 - theta).
# Physical jamming in every certified benchmark stays below theta ~ 0.99, so the
# floor only engages beyond the C0 kink of the legacy hard clamp and keeps
# gamma = 1 / (1 - theta) finite and C-infinity differentiable for IFT/AD.
_STERIC_MIN_FREE_FRACTION = 1.0e-15
_LOG_STERIC_MIN_FREE_FRACTION = math.log(_STERIC_MIN_FREE_FRACTION)


def smooth_steric_log_free_fraction(theta: jax.Array) -> jax.Array:
    """Log of the C-infinity saturated solvent free fraction ``f(theta) ~ 1 - theta``.

    Implements a strictly ``C^infinity`` softplus floor approximating
    ``max(1 - theta, f_floor)`` with ``f_floor = 2 * _STERIC_MIN_FREE_FRACTION``
    and transition width ``0.1 * _STERIC_MIN_FREE_FRACTION``:
    far from jamming (``theta <= 1 - 1e-13``) this reproduces ``log1p(-theta)``
    to double precision (exact ``0.0`` at ``theta == 0``), and across
    ``theta -> 1`` it transitions smoothly without the ``C^0`` kink of a hard
    clamp, saturating at ``log(2 * f_min)`` (``gamma_sat = 5.0e14``).
    Overpacked states (``theta >= 1``, e.g. rejected Newton trial steps)
    saturate smoothly to the same finite floor with exponentially vanishing
    slope (exact ``0.0`` in float64 for ``theta >= 1 + 1e-12``), so ``gamma``
    stays finite and ``C^infinity`` differentiable everywhere.
    """
    theta_arr = jnp.asarray(theta, dtype=float)
    free_linear = 1.0 - theta_arr
    floor = 2.0 * _STERIC_MIN_FREE_FRACTION
    scale = 0.1 * _STERIC_MIN_FREE_FRACTION
    free = floor + scale * jnp.logaddexp(0.0, (free_linear - floor) / scale)
    return jnp.log(free)


def smooth_steric_gamma(theta: jax.Array) -> jax.Array:
    """Uniform lattice-gas activity coefficient ``gamma = 1 / f(theta)``, smooth at jamming."""
    return jnp.exp(-smooth_steric_log_free_fraction(theta))


def water_pkw(temperature_k: float) -> float:
    """Temperature-dependent water autoionization ``pKw`` used by all local-pH reads.

    Shares the correlation of :func:`hetkin.electrochem.microenvironment._carbonate_pka_values`
    so interfacial-pH readings stay consistent with the carbonate buffer
    equilibria; returns exactly 14.0 at the 298.15 K reference temperature.
    """
    temp = float(temperature_k)
    if temp <= 0.0 or not math.isfinite(temp):
        raise ValueError(f"temperature_k must be positive and finite, got {temperature_k}")
    t_ref = 298.15
    return 14.0 + (4471.33 / temp + 0.017053 * temp - (4471.33 / t_ref + 0.017053 * t_ref))


def build_edl_grid(
    *,
    thickness_m: float,
    n_points: int,
    first_cell_width_m: float | None = None,
) -> FiniteVolumeGrid1D:
    """Build a cell-centered 1D grid stretched geometrically from sub-nm OHP to bulk."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    if not math.isfinite(thickness_m) or thickness_m <= 0.0:
        raise ValueError("thickness_m must be positive and finite")
    uniform_w = thickness_m / n_points
    if first_cell_width_m is None:
        if n_points < 12 or uniform_w <= 2.5e-10:
            return FiniteVolumeGrid1D.geometric(
                length=thickness_m, n_cells=n_points, growth_factor=1.0
            )
        w0 = min(1.5e-10, 0.25 * uniform_w)
    else:
        w0 = float(first_cell_width_m)
        if not math.isfinite(w0) or w0 <= 0.0:
            raise ValueError("first_cell_width_m must be positive")
        if w0 >= uniform_w * (1.0 - 1.0e-9):
            return FiniteVolumeGrid1D.geometric(
                length=thickness_m, n_cells=n_points, growth_factor=1.0
            )

    target_ratio = thickness_m / w0
    lo, hi = 1.000001, 2.5
    while ((hi**n_points - 1.0) / (hi - 1.0)) < target_ratio:
        hi *= 1.5
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        geom_sum = (mid**n_points - 1.0) / (mid - 1.0)
        if geom_sum < target_ratio:
            lo = mid
        else:
            hi = mid
    return FiniteVolumeGrid1D.geometric(
        length=thickness_m, n_cells=n_points, growth_factor=0.5 * (lo + hi)
    )


@dataclass(frozen=True)
class PNPSteadySolution:
    """Steady-state solution of the 1D GMPNP + Stern EDL equations."""

    concentrations: jax.Array  # (n_points, n_species)
    potentials_v: jax.Array  # (n_points,)
    grid: jax.Array  # (n_points,)
    species: tuple[str, ...]
    surface_fluxes: jax.Array  # (n_species,)
    phi_ohp_v: float
    electrode_potential_v: float
    pzc_potential_v: float
    surface_charge_c_m2: float
    stern_electric_field_v_m: float
    steric_fraction: jax.Array  # (n_points,)
    activity_coefficients: jax.Array  # (n_points, n_species)
    local_ph: float | None
    residual_norm: float
    converged: bool
    boundary_concentrations: jax.Array | None = None  # (n_species,) extrapolated to x=0+
    boundary_potential_v: float | None = None  # exact OHP boundary value at x=0
    boundary_steric_fraction: float | None = None  # packing fraction extrapolated to x=0+


@dataclass(frozen=True)
class PNPSolution:
    """Transient trajectory of the 1D GMPNP + Stern EDL solver."""

    times: jax.Array
    concentrations: jax.Array  # (n_time, n_points, n_species)
    potentials_v: jax.Array  # (n_time, n_points)
    grid: jax.Array
    species: tuple[str, ...]
    phi_ohp_v: jax.Array
    surface_charge_c_m2: jax.Array
    steric_fraction: jax.Array
    local_ph: jax.Array | None = None


@dataclass(frozen=True)
class PNPPolarizationResult:
    """Potential-sweep diagnostics from coupled EDL microkinetics."""

    potentials: jax.Array
    applied_potentials: jax.Array
    interfacial_potentials: jax.Array
    current_densities: jax.Array
    kinetic_current_densities: jax.Array
    limiting_current_densities: Mapping[str, float]
    rates_per_step: Mapping[str, jax.Array]
    coverages: Mapping[str, jax.Array]
    surface_concentrations: Mapping[str, jax.Array]
    surface_activities: Mapping[str, jax.Array]
    concentrations: jax.Array  # (n_pot, n_points, n_species)
    electrolyte_potentials_v: jax.Array  # (n_pot, n_points)
    phi_ohp_v: jax.Array  # (n_pot,)
    surface_charge_c_m2: jax.Array  # (n_pot,)
    stern_electric_field_v_m: jax.Array  # (n_pot,)
    steric_fraction_surface: jax.Array  # (n_pot,)
    grid: jax.Array
    converged: jax.Array
    temperature: float
    pH: float
    local_ph: jax.Array | None
    ohmic_resistance_ohm_cm2: float
    potential_basis: Literal["applied", "interfacial"]


@dataclass(frozen=True)
class CoupledEDLSteadySolution:
    """Steady-state solution of coupled EDL GMPNP transport and surface microkinetics."""

    coverages: jax.Array
    adsorbate_coverages: jax.Array
    surface_species: tuple[str, ...]
    concentrations: jax.Array
    potentials_v: jax.Array
    grid: jax.Array
    bl_species: tuple[str, ...]
    surface_concentrations: jax.Array
    surface_activities: jax.Array
    surface_partial_pressures: jax.Array
    surface_fluxes: jax.Array
    net_rates: jax.Array
    reaction_labels: tuple[str, ...]
    phi_ohp_v: float
    surface_charge_c_m2: float
    stern_electric_field_v_m: float
    steric_fraction_surface: float
    residual_norm: float
    converged: bool
    current_density: float | None = None
    local_ph: float | None = None
    interfacial_potential: float | None = None
    applied_potential: float | None = None


@dataclass(frozen=True)
class CoupledEDLSolution:
    """Transient trajectory of coupled EDL GMPNP transport and surface microkinetics."""

    times: jax.Array
    coverages: jax.Array
    surface_species: tuple[str, ...]
    concentrations: jax.Array
    potentials_v: jax.Array
    grid: jax.Array
    bl_species: tuple[str, ...]
    surface_concentrations: jax.Array
    surface_partial_pressures: jax.Array
    net_rates: jax.Array
    reaction_labels: tuple[str, ...]
    phi_ohp_v: jax.Array
    surface_charge_c_m2: jax.Array
    current_densities: jax.Array | None = None
    local_ph: jax.Array | None = None


def _compute_gmpnp_residuals(
    concentrations: jax.Array,
    potentials: jax.Array,
    *,
    widths: jax.Array,
    center_distances: jax.Array,
    diffusivities: jax.Array,
    charges: jax.Array,
    v_steric_m3_mol: jax.Array,
    surface_fluxes: jax.Array,
    bulk_concentrations: jax.Array,
    bulk_mass_transfer_coefficients: jax.Array | None,
    surface_supply_conductances: jax.Array | None,
    surface_supply_concentrations: jax.Array | None,
    reaction_source: Callable[[jax.Array], jax.Array] | None,
    electrode_potential_v: jax.Array | float,
    pzc_potential_v: jax.Array | float,
    bulk_potential_v: jax.Array | float,
    stern_capacitance_f_m2: jax.Array | float | None,
    relative_permittivity: jax.Array | float,
    temperature_k: jax.Array | float,
    booth_dielectric: bool,
    has_stern: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate finite-volume GMPNP fluxes and Poisson residual on stretched grid.

    Returns ``(cell_c_rhs_mol_m2_s, cell_phi_balance_c_m2, phi_ohp, sigma_c_m2, phi_steric)``
    where ``cell_c_rhs_mol_m2_s = w_k * dc_k/dt`` and ``cell_phi_balance_c_m2`` is
    the integrated Gauss law residual per control volume.
    """
    n_pts = concentrations.shape[0]
    temp_arr = jnp.asarray(temperature_k, dtype=float)
    rel_perm_arr = jnp.asarray(relative_permittivity, dtype=float)
    bulk_v_arr = jnp.asarray(bulk_potential_v, dtype=float)
    stern_enabled = (stern_capacitance_f_m2 is not None) if has_stern is None else bool(has_stern)
    thermal_v = GAS_CONSTANT_J * temp_arr / FARADAY
    eps0 = _VACUUM_PERMITTIVITY_F_M

    phi_steric = jnp.sum(concentrations * v_steric_m3_mol[None, :], axis=1)
    log_free = smooth_steric_log_free_fraction(phi_steric)

    bulk_steric = jnp.sum(bulk_concentrations * v_steric_m3_mol)
    log_free_bulk = smooth_steric_log_free_fraction(bulk_steric)

    # Interior Scharfetter-Gummel molar fluxes
    dphi_int = potentials[1:] - potentials[:-1]
    dlog_int = log_free[:-1] - log_free[1:]
    eta_int = (dphi_int[:, None] / thermal_v) * charges[None, :] + dlog_int[:, None]
    d_dx_int = diffusivities[None, :] / center_distances[:, None]
    interior_fluxes = d_dx_int * (
        _bernoulli(eta_int) * concentrations[:-1] - _bernoulli(-eta_int) * concentrations[1:]
    )

    # Left (surface x=0) molar boundary flux
    surface_face_flux = -surface_fluxes
    if surface_supply_conductances is not None and surface_supply_concentrations is not None:
        surface_face_flux = surface_face_flux + surface_supply_conductances * (
            surface_supply_concentrations - concentrations[0]
        )

    # Right (bulk x=L) molar boundary flux
    half_bulk_dx = 0.5 * widths[-1]
    if bulk_mass_transfer_coefficients is not None:
        bulk_face_flux = bulk_mass_transfer_coefficients * (
            concentrations[-1] - bulk_concentrations
        )
    else:
        dphi_bulk = bulk_v_arr - potentials[-1]
        dlog_bulk = log_free[-1] - log_free_bulk
        eta_bulk = (dphi_bulk / thermal_v) * charges + dlog_bulk
        bulk_face_flux = (diffusivities / half_bulk_dx) * (
            _bernoulli(eta_bulk) * concentrations[-1] - _bernoulli(-eta_bulk) * bulk_concentrations
        )

    all_molar_fluxes = jnp.concatenate(
        [surface_face_flux[None, :], interior_fluxes, bulk_face_flux[None, :]], axis=0
    )
    c_balance = -(all_molar_fluxes[1:] - all_molar_fluxes[:-1])
    if reaction_source is not None:
        rxn = jnp.asarray(reaction_source(concentrations), dtype=float)
        c_balance = c_balance + widths[:, None] * rxn

    # Electrostatics (Poisson + Stern Robin BC)
    if booth_dielectric:
        e_int = -(potentials[1:] - potentials[:-1]) / center_distances
        eps_int = eps0 * _booth_permittivity(e_int, eps_0_rel=rel_perm_arr, temperature_k=temp_arr)
        if stern_enabled:
            # The OHP-adjacent half-cell still sees the strongest diffuse-layer
            # field; estimate it from the first interior face instead of reading
            # zero (which would leave the unsaturated bulk permittivity there).
            e_left = e_int[0]
        else:
            e_left = -(
                potentials[0] - (jnp.asarray(electrode_potential_v) - jnp.asarray(pzc_potential_v))
            ) / (0.5 * widths[0])
        eps_surf = eps0 * _booth_permittivity(
            e_left, eps_0_rel=rel_perm_arr, temperature_k=temp_arr
        )
        e_right = -(bulk_v_arr - potentials[-1]) / half_bulk_dx
        eps_bulk = eps0 * _booth_permittivity(
            e_right, eps_0_rel=rel_perm_arr, temperature_k=temp_arr
        )
    else:
        eps_const = eps0 * rel_perm_arr
        eps_int = jnp.full((n_pts - 1,), eps_const)
        eps_surf = eps_const
        eps_bulk = eps_const

    delta_u_pzc = jnp.asarray(electrode_potential_v, dtype=float) - jnp.asarray(
        pzc_potential_v, dtype=float
    )
    half_cell_cap = eps_surf / (0.5 * widths[0])
    if stern_enabled and stern_capacitance_f_m2 is not None:
        c_stern = jnp.asarray(stern_capacitance_f_m2, dtype=float)
        c_left_eff = 1.0 / (1.0 / c_stern + 1.0 / half_cell_cap)
        sigma_c_m2 = c_left_eff * (delta_u_pzc - potentials[0])
        phi_ohp = delta_u_pzc - sigma_c_m2 / c_stern
    else:
        sigma_c_m2 = half_cell_cap * (delta_u_pzc - potentials[0])
        phi_ohp = delta_u_pzc

    # Gauss's law: flux F = -eps * dphi/dx; left F_{-1/2} = +sigma_c_m2
    flux_phi_left = sigma_c_m2
    flux_phi_int = -eps_int * (potentials[1:] - potentials[:-1]) / center_distances
    flux_phi_right = -eps_bulk * (bulk_v_arr - potentials[-1]) / half_bulk_dx
    rho_e = FARADAY * jnp.sum(charges[None, :] * concentrations, axis=1)
    all_phi_fluxes = jnp.concatenate(
        [flux_phi_left[None], flux_phi_int, flux_phi_right[None]], axis=0
    )
    phi_balance = (all_phi_fluxes[1:] - all_phi_fluxes[:-1]) - widths * rho_e
    return c_balance, phi_balance, phi_ohp, sigma_c_m2, phi_steric


def _solve_poisson_for_concentrations(
    concentrations: jax.Array,
    *,
    widths: jax.Array,
    center_distances: jax.Array,
    charges: jax.Array,
    electrode_potential_v: jax.Array | float,
    pzc_potential_v: jax.Array | float,
    bulk_potential_v: jax.Array | float,
    stern_capacitance_f_m2: jax.Array | float | None,
    relative_permittivity: jax.Array | float,
    temperature_k: jax.Array | float,
    booth_dielectric: bool,
    has_stern: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Solve electrostatic potential ``phi`` from instantaneous ionic charge density."""
    n_pts = concentrations.shape[0]
    eps0 = _VACUUM_PERMITTIVITY_F_M
    temp_arr = jnp.asarray(temperature_k, dtype=float)
    rel_perm_arr = jnp.asarray(relative_permittivity, dtype=float)
    bulk_v_arr = jnp.asarray(bulk_potential_v, dtype=float)
    stern_enabled = (stern_capacitance_f_m2 is not None) if has_stern is None else bool(has_stern)
    rho_e = FARADAY * jnp.sum(charges[None, :] * concentrations, axis=1)
    delta_u_pzc = jnp.asarray(electrode_potential_v, dtype=float) - jnp.asarray(
        pzc_potential_v, dtype=float
    )
    half_w0 = 0.5 * widths[0]
    half_wn = 0.5 * widths[-1]

    def _assemble_and_solve(phi_ref: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        if booth_dielectric:
            e_int = -(phi_ref[1:] - phi_ref[:-1]) / center_distances
            eps_int = eps0 * _booth_permittivity(
                e_int, eps_0_rel=rel_perm_arr, temperature_k=temp_arr
            )
            # With a Stern layer the strongest diffuse-layer field sits in the
            # first half-cell: estimate the OHP-adjacent field from the first
            # interior face so Booth saturation is not lost to a zero field.
            e_left = e_int[0] if stern_enabled else -(phi_ref[0] - delta_u_pzc) / half_w0
            eps_surf = eps0 * _booth_permittivity(
                e_left, eps_0_rel=rel_perm_arr, temperature_k=temp_arr
            )
            e_right = -(bulk_v_arr - phi_ref[-1]) / half_wn
            eps_bulk = eps0 * _booth_permittivity(
                e_right, eps_0_rel=rel_perm_arr, temperature_k=temp_arr
            )
        else:
            eps_c = eps0 * rel_perm_arr
            eps_int = jnp.full((n_pts - 1,), eps_c)
            eps_surf = eps_c
            eps_bulk = eps_c

        half_cap = eps_surf / half_w0
        c_stern_arr = (
            jnp.asarray(stern_capacitance_f_m2, dtype=float)
            if stern_enabled and stern_capacitance_f_m2 is not None
            else jnp.asarray(1.0, dtype=float)
        )
        c_left_eff = (
            1.0 / (1.0 / c_stern_arr + 1.0 / half_cap)
            if stern_enabled and stern_capacitance_f_m2 is not None
            else half_cap
        )
        k_int = eps_int / center_distances
        k_right = eps_bulk / half_wn

        diag = jnp.zeros((n_pts,), dtype=float)
        diag = diag.at[0].add(c_left_eff)
        diag = diag.at[:-1].add(k_int)
        diag = diag.at[1:].add(k_int)
        diag = diag.at[-1].add(k_right)

        mat = jnp.diag(diag) + jnp.diag(-k_int, k=1) + jnp.diag(-k_int, k=-1)
        rhs = widths * rho_e
        rhs = rhs.at[0].add(c_left_eff * delta_u_pzc)
        rhs = rhs.at[-1].add(k_right * bulk_v_arr)
        phi = jnp.linalg.solve(mat, rhs)
        sigma = c_left_eff * (delta_u_pzc - phi[0])
        phi_ohp = (
            delta_u_pzc - sigma / c_stern_arr
            if stern_enabled and stern_capacitance_f_m2 is not None
            else delta_u_pzc
        )
        return phi, phi_ohp, sigma

    phi0 = jnp.zeros((n_pts,), dtype=float)
    phi_lin, ohp_lin, sig_lin = _assemble_and_solve(phi0)
    if not booth_dielectric:
        return phi_lin, ohp_lin, sig_lin

    def _picard_body(_idx: int, cur: jax.Array) -> jax.Array:
        nxt, _, _ = _assemble_and_solve(cur)
        return 0.5 * nxt + 0.5 * cur

    phi_final = jax.lax.fori_loop(0, 6, _picard_body, phi_lin)
    return _assemble_and_solve(phi_final)


@dataclass(frozen=True)
class PoissonNernstPlanckModel:
    """1D Generalized Modified Poisson--Nernst--Planck + Stern EDL continuum model."""

    species: tuple[str, ...]
    diffusivities: tuple[float, ...]
    charges: tuple[float, ...]
    bulk_concentrations: tuple[float, ...]
    thickness: float = 80.0e-6
    n_points: int = 48
    grid: FiniteVolumeGrid1D | None = None
    first_cell_width_m: float | None = None
    electrode_potential_v: float = 0.0
    pzc_potential_v: float = 0.0
    stern_capacitance_f_m2: float | None = 0.20
    stern_relative_permittivity: float = 2.0
    relative_permittivity: float = 78.36
    booth_dielectric: bool = False
    ion_diameters_m: tuple[float, ...] | None = None
    bulk_mass_transfer_coefficients: tuple[float, ...] | None = None
    bulk_potential_v: float = 0.0
    temperature_k: float = 298.15
    reaction_source: Callable[[jax.Array], jax.Array] | None = None
    ph_species: str | None = None
    surface_supply_conductances: tuple[float, ...] | None = None
    surface_supply_concentrations: tuple[float, ...] | None = None
    reaction_plane: Literal["ihp", "ohp"] = "ihp"
    reaction_plane_offset_m: float = 0.0
    activity_coupled_equilibria: bool = True
    _resolved_reaction_source: Callable[[jax.Array], jax.Array] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        n_sp = len(self.species)
        if n_sp < 1 or len(set(self.species)) != n_sp:
            raise ValueError("species must be non-empty and unique")
        for attr_name in ("diffusivities", "charges", "bulk_concentrations"):
            vals = getattr(self, attr_name)
            if len(vals) != n_sp:
                raise ValueError(f"{attr_name} must match species length {n_sp}")
            if any(not math.isfinite(float(v)) for v in vals):
                raise ValueError(f"{attr_name} must contain finite values")
        if any(float(v) <= 0.0 for v in self.diffusivities):
            raise ValueError("diffusivities must be positive")
        if any(float(v) < 0.0 for v in self.bulk_concentrations):
            raise ValueError("bulk_concentrations must be non-negative")
        if not math.isfinite(self.temperature_k) or self.temperature_k <= 0.0:
            raise ValueError("temperature_k must be positive and finite")
        if not math.isfinite(self.relative_permittivity) or self.relative_permittivity <= 0.0:
            raise ValueError("relative_permittivity must be positive")
        if self.stern_capacitance_f_m2 is not None and (
            not math.isfinite(self.stern_capacitance_f_m2) or self.stern_capacitance_f_m2 <= 0.0
        ):
            raise ValueError("stern_capacitance_f_m2 must be positive when provided")
        if self.ion_diameters_m is not None:
            if len(self.ion_diameters_m) != n_sp:
                raise ValueError(f"ion_diameters_m must match species length {n_sp}")
            if any(not math.isfinite(float(d)) or float(d) < 0.0 for d in self.ion_diameters_m):
                raise ValueError("ion_diameters_m must be finite and non-negative")
        if self.bulk_mass_transfer_coefficients is not None:
            if len(self.bulk_mass_transfer_coefficients) != n_sp:
                raise ValueError(
                    f"bulk_mass_transfer_coefficients must match species length {n_sp}"
                )
            if any(
                not math.isfinite(float(k)) or float(k) < 0.0
                for k in self.bulk_mass_transfer_coefficients
            ):
                raise ValueError("bulk_mass_transfer_coefficients must be finite and non-negative")
        if (self.surface_supply_conductances is None) != (
            self.surface_supply_concentrations is None
        ):
            raise ValueError(
                "surface_supply_conductances and surface_supply_concentrations must be set together"
            )
        if self.ph_species is not None and self.ph_species not in set(self.species):
            raise ValueError(f"ph_species {self.ph_species!r} not in species")
        norm_rp = str(self.reaction_plane).strip().lower()
        if norm_rp not in {"ihp", "ohp"}:
            raise ValueError("reaction_plane must be 'ihp' or 'ohp'")
        object.__setattr__(self, "reaction_plane", norm_rp)
        rp_offset = float(self.reaction_plane_offset_m)
        if not math.isfinite(rp_offset) or rp_offset < 0.0:
            raise ValueError("reaction_plane_offset_m must be finite and non-negative")
        object.__setattr__(self, "reaction_plane_offset_m", rp_offset)
        if self.grid is None:
            resolved = build_edl_grid(
                thickness_m=float(self.thickness),
                n_points=int(self.n_points),
                first_cell_width_m=self.first_cell_width_m,
            )
            object.__setattr__(self, "grid", resolved)
        else:
            object.__setattr__(self, "thickness", float(self.grid.length))
            object.__setattr__(self, "n_points", int(self.grid.n_cells))

        if self.reaction_source is not None and self.activity_coupled_equilibria:
            if getattr(self.reaction_source, "_hetkin_activity_coupled", False):
                # Source already evaluates mass action on steric activities
                # (e.g. built by make_aqueous_carbonate_source with explicit
                # steric volumes); never apply the gamma factor twice.
                object.__setattr__(self, "_resolved_reaction_source", self.reaction_source)
            else:
                v_mol_tuple = (
                    tuple(float(d) ** 3 * _AVOGADRO for d in self.ion_diameters_m)
                    if self.ion_diameters_m is not None
                    else (0.0,) * n_sp
                )
                raw_source = self.reaction_source
                v_mol_arr = np.asarray(v_mol_tuple, dtype=float)

                def _activity_source(conc: jax.Array) -> jax.Array:
                    v_jax = jnp.asarray(v_mol_arr, dtype=float)
                    theta = jnp.sum(conc * v_jax[None, :], axis=1)
                    gamma = smooth_steric_gamma(theta)
                    return raw_source(conc * gamma[:, None])

                object.__setattr__(self, "_resolved_reaction_source", _activity_source)
        else:
            object.__setattr__(self, "_resolved_reaction_source", self.reaction_source)

    @property
    def n_species(self) -> int:
        return len(self.species)

    def resolved_grid(self) -> FiniteVolumeGrid1D:
        assert self.grid is not None
        return self.grid

    def grid_positions(self) -> jax.Array:
        return self.resolved_grid().centers

    def steric_volumes_m3_per_mol(self) -> jax.Array:
        if self.ion_diameters_m is None:
            return jnp.zeros((self.n_species,), dtype=float)
        diam = jnp.asarray(self.ion_diameters_m, dtype=float)
        return (diam * diam * diam) * _AVOGADRO

    def steric_fraction(self, concentrations: jax.Array) -> jax.Array:
        v_mol = self.steric_volumes_m3_per_mol()
        return jnp.sum(jnp.asarray(concentrations, dtype=float) * v_mol[None, :], axis=-1)

    def activity_coefficients(self, concentrations: jax.Array) -> jax.Array:
        theta = self.steric_fraction(concentrations)
        gamma_scalar = smooth_steric_gamma(theta)
        return jnp.broadcast_to(gamma_scalar[..., None], concentrations.shape)

    def local_ph_from_surface_conc(self, surface_conc: jax.Array) -> jax.Array | None:
        if self.ph_species is None:
            return None
        idx = self.species.index(self.ph_species)
        theta0 = jnp.sum(surface_conc * self.steric_volumes_m3_per_mol())
        gamma = smooth_steric_gamma(theta0)
        molar = jnp.maximum(gamma * surface_conc[idx] / 1000.0, 1.0e-14)
        log10_m = jnp.log10(molar)
        if self.ph_species == "OH-":
            return jnp.asarray(water_pkw(float(self.temperature_k)), dtype=float) + log10_m
        return -log10_m

    def reaction_plane_position_m(self) -> float:
        """Axial position (m) used for interfacial sampling (`ihp` = 0, `ohp` = Stern)."""
        if self.reaction_plane_offset_m > 0.0:
            return float(self.reaction_plane_offset_m)
        if self.reaction_plane == "ihp":
            return 0.0
        stern_c = 0.2 if self.stern_capacitance_f_m2 is None else float(self.stern_capacitance_f_m2)
        return (
            _VACUUM_PERMITTIVITY_F_M
            * max(float(self.stern_relative_permittivity), 1.0e-12)
            / max(stern_c, 1.0e-12)
        )

    def reaction_plane_concentrations(self, concentrations: jax.Array) -> jax.Array:
        """Return concentration vector at the configured reaction plane (`ihp` or `ohp`)."""
        if self.reaction_plane == "ihp" and self.reaction_plane_offset_m <= 0.0:
            return concentrations[0]
        x_rp = self.reaction_plane_position_m()
        x_grid = self.grid_positions()
        return jax.vmap(lambda col: jnp.interp(x_rp, x_grid, col), in_axes=1, out_axes=0)(
            concentrations
        )

    def _effective_reaction_source(self) -> Callable[[jax.Array], jax.Array] | None:
        return (
            self.reaction_source
            if self._resolved_reaction_source is None
            else self._resolved_reaction_source
        )

    def extrapolate_boundary_state(
        self,
        concentrations: jax.Array,
        potentials_v: jax.Array,
        *,
        surface_face_flux: jax.Array,
        phi_ohp_v: float,
    ) -> tuple[jax.Array, jax.Array, float]:
        """Extrapolate the cell-centered FVM state to the exact wall ``x = 0+``.

        Cell-centered finite volumes sample the first cell at ``x_0 = w_0 / 2``
        (0.1 A for the CatINT grid), while nodal BVP references (e.g. CatINT
        ``solve_bvp``) report the exact boundary node. This helper reconstructs
        the wall state from the surface face flux using the electrochemical
        activity ``g_i = gamma * c_i * exp(z_i phi / R T)`` whose gradient is
        proportional to the flux:

        ``g_i(0) = g_i(x_0) + J_i * x_0 * exp(z_i phi_0 / R T) / (D_i * f_0)``
        with ``f = 1 - theta`` the smooth saturated free fraction, followed by
        ``phi(0) = phi_OHP`` (exact Stern Robin value) and re-packing
        ``c_i(0) = gamma(0) * ...`` via the smooth saturation map, so the
        result stays finite and differentiable near jamming.

        Returns ``(c_face, theta_face, phi_face)``.
        """
        fv = self.resolved_grid()
        x0 = 0.5 * float(fv.widths[0])
        v_mol = self.steric_volumes_m3_per_mol()
        thermal_v = GAS_CONSTANT_J * float(self.temperature_k) / FARADAY
        charges = jnp.asarray(self.charges, dtype=float)
        diffs = jnp.asarray(self.diffusivities, dtype=float)
        flux = jnp.asarray(surface_face_flux, dtype=float)

        c0 = jnp.asarray(concentrations, dtype=float)[0]
        phi0 = jnp.asarray(potentials_v, dtype=float)[0]
        theta0 = jnp.sum(c0 * v_mol)
        log_f0 = smooth_steric_log_free_fraction(theta0)
        a0 = c0 * jnp.exp(-log_f0)  # gamma_0 * c_0
        boltz0 = jnp.exp(charges * phi0 / thermal_v)
        g0 = a0 * boltz0
        g_face = g0 + flux * x0 * boltz0 / (diffs * jnp.exp(log_f0))
        phi_face = jnp.asarray(phi_ohp_v, dtype=float)
        a_face = g_face * jnp.exp(-charges * phi_face / thermal_v)
        # Repack concentrations from wall activities: theta = S / (1 + S),
        # f = 1 / (1 + S) with S = sum_j v_j a_j (always < 1, C-infinity smooth).
        s_face = jnp.sum(v_mol * a_face)
        f_face = 1.0 / (1.0 + s_face)
        c_face = a_face * f_face
        theta_face = s_face * f_face
        return c_face, theta_face, float(phi_face)

    def initial_concentrations(self) -> jax.Array:
        return jnp.broadcast_to(
            jnp.asarray(self.bulk_concentrations, dtype=float)[None, :],
            (self.n_points, self.n_species),
        )

    def solve_poisson(
        self,
        concentrations: jax.Array,
        *,
        electrode_potential_v: float | jax.Array | None = None,
    ) -> tuple[jax.Array, float, float]:
        """Solve instantaneous 1D Poisson potential for a given concentration field."""
        fv = self.resolved_grid()
        u_m: float | jax.Array = (
            float(self.electrode_potential_v)
            if electrode_potential_v is None
            else jnp.asarray(electrode_potential_v, dtype=float)
        )
        phi, ohp, sigma = _solve_poisson_for_concentrations(
            jnp.asarray(concentrations, dtype=float),
            widths=fv.widths,
            center_distances=fv.center_distances,
            charges=jnp.asarray(self.charges, dtype=float),
            electrode_potential_v=u_m,
            pzc_potential_v=float(self.pzc_potential_v),
            bulk_potential_v=float(self.bulk_potential_v),
            stern_capacitance_f_m2=self.stern_capacitance_f_m2,
            relative_permittivity=float(self.relative_permittivity),
            temperature_k=float(self.temperature_k),
            booth_dielectric=bool(self.booth_dielectric),
        )
        return phi, float(ohp), float(sigma)

    def _packed_arrays(self) -> tuple[Any, ...]:
        fv = self.resolved_grid()
        diffs = jnp.asarray(self.diffusivities, dtype=float)
        charges = jnp.asarray(self.charges, dtype=float)
        bulk_c = jnp.asarray(self.bulk_concentrations, dtype=float)
        v_mol = self.steric_volumes_m3_per_mol()
        bulk_km = (
            None
            if self.bulk_mass_transfer_coefficients is None
            else jnp.asarray(self.bulk_mass_transfer_coefficients, dtype=float)
        )
        sup_k = (
            None
            if self.surface_supply_conductances is None
            else jnp.asarray(self.surface_supply_conductances, dtype=float)
        )
        sup_c = (
            None
            if self.surface_supply_concentrations is None
            else jnp.asarray(self.surface_supply_concentrations, dtype=float)
        )
        return (
            fv.widths,
            fv.center_distances,
            diffs,
            charges,
            v_mol,
            bulk_c,
            bulk_km,
            sup_k,
            sup_c,
        )

    def solve_steady_state(
        self,
        *,
        surface_fluxes: jax.Array | Sequence[float] | None = None,
        electrode_potential_v: float | None = None,
        initial_concentrations: jax.Array | None = None,
        max_iterations: int = 120,
        tolerance: float = 1.0e-8,
    ) -> PNPSteadySolution:
        """Monolithic DAE SER-PTC solver for steady 1D GMPNP + Stern EDL."""
        flux_vec = (
            jnp.zeros((self.n_species,), dtype=float)
            if surface_fluxes is None
            else jnp.asarray(surface_fluxes, dtype=float)
        )
        if flux_vec.shape != (self.n_species,):
            raise ValueError(f"surface_fluxes must have shape {(self.n_species,)}")
        u_m = (
            float(self.electrode_potential_v)
            if electrode_potential_v is None
            else float(electrode_potential_v)
        )
        c_init = (
            self.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        pzc = float(self.pzc_potential_v)
        du = u_m - pzc
        use_ramp = initial_concentrations is None and abs(du) > 0.20
        step_v = 0.15 if self.booth_dielectric else 0.25
        n_stages = min(max(2, int(math.ceil(abs(du) / step_v))), 16) if use_ramp else 1
        phi_init, _, _ = self.solve_poisson(c_init, electrode_potential_v=pzc if use_ramp else u_m)
        y_init = jnp.concatenate([jnp.reshape(c_init, (-1,)), phi_init])

        widths, cdists, diffs, charges, v_mol, bulk_c, bulk_km, sup_k, sup_c = self._packed_arrays()
        has_steric = self.ion_diameters_m is not None
        rxn_src = self._effective_reaction_source()
        n_pts = self.n_points
        n_sp = self.n_species
        n_c = n_pts * n_sp

        # Cell-local scaling balances sub-nm Stern cells and um diffusion tail equally
        c_scale = max(float(jnp.max(bulk_c)), 1.0)
        cell_flux_scale = jnp.reshape(
            jnp.broadcast_to((jnp.max(diffs) * c_scale / widths)[:, None], (n_pts, n_sp)), (-1,)
        )
        eps_const = _VACUUM_PERMITTIVITY_F_M * float(self.relative_permittivity)
        phi_cell_scale = jnp.maximum(eps_const * 0.025 / widths, 1.0e-6)
        mass_diag = jnp.concatenate(
            [
                jnp.reshape(jnp.broadcast_to(widths[:, None], (n_pts, n_sp)), (-1,)),
                jnp.zeros((n_pts,), dtype=float),
            ]
        )

        pzc_v = float(self.pzc_potential_v)
        bulk_v = float(self.bulk_potential_v)
        stern_c = self.stern_capacitance_f_m2
        has_stern = stern_c is not None
        has_bulk_km = bulk_km is not None
        has_sup = sup_k is not None and sup_c is not None
        rel_perm = float(self.relative_permittivity)
        temp_k = float(self.temperature_k)
        use_booth = bool(self.booth_dielectric)
        ss_key = (
            n_pts,
            n_sp,
            use_booth,
            has_steric,
            has_stern,
            has_bulk_km,
            has_sup,
            identity_token(rxn_src) if rxn_src is not None else None,
            int(max_iterations),
        )
        solver_fn = _PNP_SS_CACHE.get(ss_key)
        if solver_fn is None:
            alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.004), dtype=float)
            get_rxn_pnp_ss = weak_object_accessor(rxn_src) if rxn_src is not None else None
            rxn_pnp_ss = (lambda c: get_rxn_pnp_ss()(c)) if get_rxn_pnp_ss is not None else None

            @jax.jit
            def _solve_ss(
                y0: jax.Array,
                f_in: jax.Array,
                u_in: jax.Array,
                phys: tuple[jax.Array, ...],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                (
                    w_in,
                    cd_in,
                    d_in,
                    q_in,
                    vm_in,
                    bc_in,
                    bkm_in,
                    sk_in,
                    sc_in,
                    pzc_in,
                    bv_in,
                    stern_in,
                    rp_in,
                    tk_in,
                    c_scale_in,
                    cf_scale_in,
                    pf_scale_in,
                    mass_in,
                    tol_in,
                ) = phys

                def _scaled_norm(raw_res: jax.Array) -> jax.Array:
                    rc_s = raw_res[:n_c] / cf_scale_in
                    rp_s = raw_res[n_c:] / pf_scale_in
                    return jnp.sqrt(jnp.mean(rc_s * rc_s) + jnp.mean(rp_s * rp_s))

                def res_fn(yv: jax.Array) -> jax.Array:
                    c = jnp.reshape(yv[:n_c], (n_pts, n_sp))
                    p = yv[n_c:]
                    rc, rp, _, _, _ = _compute_gmpnp_residuals(
                        c,
                        p,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=f_in,
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_pnp_ss,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=use_booth,
                        has_stern=has_stern,
                    )
                    return jnp.concatenate([jnp.reshape(rc, (-1,)), rp])

                r0 = res_fn(y0)
                n0 = _scaled_norm(r0)
                dt0 = jnp.asarray(1.0e12, dtype=float)
                conv0 = jnp.isfinite(n0) & (n0 <= tol_in)

                def cond_fn(carry: tuple[Any, ...]) -> jax.Array:
                    it, _, _, _, _, _, _, conv = carry
                    return cast(jax.Array, (it < max_iterations) & (~conv))

                def body_fn(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                    it, y_cur, f_cur, norm_cur, n_best, stall, dt_cur, _ = carry
                    jac = jax.jacfwd(res_fn)(y_cur)
                    step = jnp.linalg.solve(jnp.diag(mass_in / dt_cur) - jac, f_cur)
                    step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

                    c_cur = jnp.reshape(y_cur[:n_c], (n_pts, n_sp))
                    dc_step = jnp.reshape(step[:n_c], (n_pts, n_sp))
                    neg_mask = (dc_step < -1.0e-18) & (c_cur > 1.0e-3 * c_scale_in)
                    ratios_c = jnp.where(
                        neg_mask,
                        -0.95 * c_cur / jnp.where(neg_mask, dc_step, -1.0),
                        jnp.inf,
                    )
                    alpha_pos = jnp.min(ratios_c)
                    if has_steric:
                        phi_cur = jnp.sum(c_cur * vm_in[None, :], axis=1)
                        d_phi = jnp.sum(dc_step * vm_in[None, :], axis=1)
                        inc_mask = d_phi > 1.0e-18
                        room = jnp.maximum((1.0 - 1.0e-11) - phi_cur, 1.0e-11)
                        ratios_s = jnp.where(
                            inc_mask,
                            0.90 * room / jnp.where(inc_mask, d_phi, 1.0),
                            jnp.inf,
                        )
                        alpha_pos = jnp.minimum(alpha_pos, jnp.min(ratios_s))

                    dphi_step = step[n_c:]
                    dphi_max = jnp.max(jnp.abs(dphi_step))
                    alpha_pos = jnp.minimum(alpha_pos, 0.25 / jnp.maximum(dphi_max, 1.0e-12))
                    alpha_cap = jnp.clip(alpha_pos, 1.0e-9, 1.0)
                    cand_alphas = jnp.minimum(1.0, alpha_cap * alphas)

                    def _try_a(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                        yc = y_cur + alpha * step
                        c_cand = jnp.maximum(jnp.reshape(yc[:n_c], (n_pts, n_sp)), 0.0)
                        yc = jnp.concatenate([jnp.reshape(c_cand, (-1,)), yc[n_c:]])
                        fc = res_fn(yc)
                        nc = _scaled_norm(fc)
                        steric_ok = (
                            jnp.max(jnp.sum(c_cand * vm_in[None, :], axis=1)) < (1.0 - 1.0e-12)
                            if has_steric
                            else jnp.asarray(True)
                        )
                        ok = jnp.isfinite(nc) & jnp.all(jnp.isfinite(yc)) & steric_ok
                        return jnp.where(ok, nc, jnp.inf), yc, fc

                    ncs, ycs, fcs = jax.vmap(_try_a)(cand_alphas)
                    best = jnp.argmin(ncs)
                    # Bounded Grippo trust guard allows initial boundary propagation without runaway
                    use_full = (
                        (ncs[0] <= jnp.maximum(20.0 * n_best, 1.0))
                        & (ncs[0] < jnp.inf)
                        & (stall < 4)
                    )
                    idx = jnp.where(use_full, 0, best)
                    cn, cy, cf = ncs[idx], ycs[idx], fcs[idx]
                    accept = (cn < jnp.inf) & (use_full | (cn < norm_cur) | (stall < 3))
                    ny = jnp.where(accept, cy, y_cur)
                    nf = jnp.where(accept, cf, f_cur)
                    nn = jnp.where(accept, cn, norm_cur)
                    new_best = jnp.minimum(n_best, nn)
                    new_stall = jnp.where(nn < n_best, jnp.asarray(0, dtype=jnp.int32), stall + 1)
                    ndt = jnp.where(
                        cn < norm_cur,
                        jnp.clip(dt_cur * 10.0, 1.0e-12, 1.0e14),
                        jnp.where(accept, dt_cur, jnp.maximum(dt_cur * 0.1, 1.0e-14)),
                    )
                    return (
                        it + 1,
                        ny,
                        nf,
                        nn,
                        new_best,
                        new_stall,
                        ndt,
                        (nn <= tol_in) & jnp.all(jnp.isfinite(ny)),
                    )

                _, y_sol, _, n_sol, _, _, _, conv_sol = jax.lax.while_loop(
                    cond_fn,
                    body_fn,
                    (
                        jnp.asarray(0, dtype=jnp.int32),
                        y0,
                        r0,
                        n0,
                        n0,
                        jnp.asarray(0, dtype=jnp.int32),
                        dt0,
                        conv0,
                    ),
                )
                return y_sol, n_sol, conv_sol

            _PNP_SS_CACHE.set(ss_key, _solve_ss, tracked_objects=(rxn_src,))
            solver_fn = _solve_ss

        phys_args = (
            widths,
            cdists,
            diffs,
            charges,
            v_mol,
            bulk_c,
            bulk_km if bulk_km is not None else jnp.zeros((n_sp,), dtype=float),
            sup_k if sup_k is not None else jnp.zeros((n_sp,), dtype=float),
            sup_c if sup_c is not None else jnp.zeros((n_sp,), dtype=float),
            jnp.asarray(pzc_v, dtype=float),
            jnp.asarray(bulk_v, dtype=float),
            jnp.asarray(float(stern_c) if stern_c is not None else 1.0, dtype=float),
            jnp.asarray(rel_perm, dtype=float),
            jnp.asarray(temp_k, dtype=float),
            jnp.asarray(c_scale, dtype=float),
            cell_flux_scale,
            phi_cell_scale,
            mass_diag,
            jnp.asarray(float(tolerance), dtype=float),
        )
        y_sol = y_init
        norm_jax = jnp.asarray(0.0, dtype=float)
        conv_jax = jnp.asarray(False, dtype=bool)
        for stage_idx in range(1, n_stages + 1):
            frac = stage_idx / n_stages
            u_stage = pzc + frac * du if use_ramp else u_m
            f_stage = flux_vec * frac if use_ramp else flux_vec
            if use_ramp and stage_idx > 1:
                c_cur = jnp.reshape(y_sol[:n_c], (n_pts, n_sp))
                phi_cur, _, _ = self.solve_poisson(c_cur, electrode_potential_v=u_stage)
                y_sol = jnp.concatenate([jnp.reshape(c_cur, (-1,)), phi_cur])
            y_sol, norm_jax, conv_jax = solver_fn(
                y_sol, f_stage, jnp.asarray(u_stage, dtype=float), phys_args
            )
        conc_sol = jnp.reshape(y_sol[:n_c], (n_pts, n_sp))
        phi_sol = y_sol[n_c:]
        _, _, ohp_jax, sigma_jax, steric_jax = _compute_gmpnp_residuals(
            conc_sol,
            phi_sol,
            widths=widths,
            center_distances=cdists,
            diffusivities=diffs,
            charges=charges,
            v_steric_m3_mol=v_mol,
            surface_fluxes=flux_vec,
            bulk_concentrations=bulk_c,
            bulk_mass_transfer_coefficients=bulk_km,
            surface_supply_conductances=sup_k,
            surface_supply_concentrations=sup_c,
            reaction_source=rxn_src,
            electrode_potential_v=u_m,
            pzc_potential_v=float(self.pzc_potential_v),
            bulk_potential_v=float(self.bulk_potential_v),
            stern_capacitance_f_m2=self.stern_capacitance_f_m2,
            relative_permittivity=float(self.relative_permittivity),
            temperature_k=float(self.temperature_k),
            booth_dielectric=bool(self.booth_dielectric),
        )
        gamma_sol = self.activity_coefficients(conc_sol)
        e_stern = float(sigma_jax) / (
            _VACUUM_PERMITTIVITY_F_M * max(float(self.stern_relative_permittivity), 1.0e-12)
        )
        local_ph = self.local_ph_from_surface_conc(self.reaction_plane_concentrations(conc_sol))
        surface_face_flux = -flux_vec
        if has_sup:
            surface_face_flux = surface_face_flux + sup_k * (sup_c - conc_sol[0])
        bnd_c, bnd_theta, bnd_phi = self.extrapolate_boundary_state(
            conc_sol,
            phi_sol,
            surface_face_flux=surface_face_flux,
            phi_ohp_v=float(ohp_jax),
        )
        return PNPSteadySolution(
            concentrations=conc_sol,
            potentials_v=phi_sol,
            grid=self.grid_positions(),
            species=tuple(self.species),
            surface_fluxes=flux_vec,
            phi_ohp_v=float(ohp_jax),
            electrode_potential_v=u_m,
            pzc_potential_v=float(self.pzc_potential_v),
            surface_charge_c_m2=float(sigma_jax),
            stern_electric_field_v_m=e_stern,
            steric_fraction=steric_jax,
            activity_coefficients=gamma_sol,
            local_ph=None if local_ph is None else float(local_ph),
            residual_norm=float(norm_jax),
            converged=bool(conv_jax),
            boundary_concentrations=bnd_c,
            boundary_potential_v=bnd_phi,
            boundary_steric_fraction=float(bnd_theta),
        )

    def integrate(
        self,
        *,
        final_time: float,
        num_points: int = 21,
        surface_fluxes: jax.Array | Sequence[float] | None = None,
        electrode_potential_v: float | None = None,
        initial_concentrations: jax.Array | None = None,
    ) -> PNPSolution:
        """Stiff implicit Diffrax integration of 1D GMPNP with exact Poisson potential."""
        if final_time <= 0.0:
            raise ValueError("final_time must be positive")
        if num_points < 2:
            raise ValueError("num_points must be at least 2")
        flux_vec = (
            jnp.zeros((self.n_species,), dtype=float)
            if surface_fluxes is None
            else jnp.asarray(surface_fluxes, dtype=float)
        )
        u_m = (
            float(self.electrode_potential_v)
            if electrode_potential_v is None
            else float(electrode_potential_v)
        )
        c0 = (
            self.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        widths, cdists, diffs, charges, v_mol, bulk_c, bulk_km, sup_k, sup_c = self._packed_arrays()
        rxn_src = self._effective_reaction_source()
        n_pts = self.n_points
        n_sp = self.n_species

        pzc_v = float(self.pzc_potential_v)
        bulk_v = float(self.bulk_potential_v)
        stern_c = self.stern_capacitance_f_m2
        has_stern = stern_c is not None
        has_bulk_km = bulk_km is not None
        has_sup = sup_k is not None and sup_c is not None
        rel_perm = float(self.relative_permittivity)
        temp_k = float(self.temperature_k)
        use_booth = bool(self.booth_dielectric)
        ode_key = (
            n_pts,
            n_sp,
            int(num_points),
            use_booth,
            has_stern,
            has_bulk_km,
            has_sup,
            identity_token(rxn_src) if rxn_src is not None else None,
        )
        solve_ode = _PNP_ODE_CACHE.get(ode_key)
        if solve_ode is None:
            solver = Kvaerno3()
            controller = PIDController(rtol=1.0e-4, atol=1.0e-5)
            get_rxn_pnp_ode = weak_object_accessor(rxn_src) if rxn_src is not None else None
            rxn_pnp_ode = (lambda c: get_rxn_pnp_ode()(c)) if get_rxn_pnp_ode is not None else None

            def _rhs(
                _t: Any,
                y_flat: jax.Array,
                args: tuple[jax.Array, jax.Array, tuple[jax.Array, ...]],
            ) -> jax.Array:
                flux_in, u_in, phys_in = args
                (
                    w_in,
                    cd_in,
                    d_in,
                    q_in,
                    vm_in,
                    bc_in,
                    bkm_in,
                    sk_in,
                    sc_in,
                    pzc_in,
                    bv_in,
                    stern_in,
                    rp_in,
                    tk_in,
                ) = phys_in
                conc = jnp.reshape(y_flat, (n_pts, n_sp))
                phi, _, _ = _solve_poisson_for_concentrations(
                    conc,
                    widths=w_in,
                    center_distances=cd_in,
                    charges=q_in,
                    electrode_potential_v=u_in,
                    pzc_potential_v=pzc_in,
                    bulk_potential_v=bv_in,
                    stern_capacitance_f_m2=stern_in if has_stern else None,
                    relative_permittivity=rp_in,
                    temperature_k=tk_in,
                    booth_dielectric=use_booth,
                    has_stern=has_stern,
                )
                c_bal, _, _, _, _ = _compute_gmpnp_residuals(
                    conc,
                    phi,
                    widths=w_in,
                    center_distances=cd_in,
                    diffusivities=d_in,
                    charges=q_in,
                    v_steric_m3_mol=vm_in,
                    surface_fluxes=flux_in,
                    bulk_concentrations=bc_in,
                    bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                    surface_supply_conductances=sk_in if has_sup else None,
                    surface_supply_concentrations=sc_in if has_sup else None,
                    reaction_source=rxn_pnp_ode,
                    electrode_potential_v=u_in,
                    pzc_potential_v=pzc_in,
                    bulk_potential_v=bv_in,
                    stern_capacitance_f_m2=stern_in if has_stern else None,
                    relative_permittivity=rp_in,
                    temperature_k=tk_in,
                    booth_dielectric=use_booth,
                    has_stern=has_stern,
                )
                return jnp.reshape(c_bal / w_in[:, None], (-1,))

            term = ODETerm(_rhs)

            @jax.jit
            def _run(
                y0_f: jax.Array,
                t1: jax.Array,
                dt0: jax.Array,
                ts: jax.Array,
                args: tuple[jax.Array, jax.Array, tuple[jax.Array, ...]],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                sol = diffeqsolve(
                    term,
                    solver=solver,
                    t0=0.0,
                    t1=t1,
                    dt0=dt0,
                    y0=y0_f,
                    args=args,
                    stepsize_controller=controller,
                    max_steps=200_000,
                    saveat=SaveAt(ts=ts),
                )
                c_traj = jnp.maximum(jnp.reshape(sol.ys, (int(num_points), n_pts, n_sp)), 0.0)
                _, u_in, phys_in = args
                (
                    w_in,
                    cd_in,
                    _d_in,
                    q_in,
                    _vm_in,
                    _bc_in,
                    _bkm_in,
                    _sk_in,
                    _sc_in,
                    pzc_in,
                    bv_in,
                    stern_in,
                    rp_in,
                    tk_in,
                ) = phys_in

                def _poisson_step(c_i: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                    return _solve_poisson_for_concentrations(
                        c_i,
                        widths=w_in,
                        center_distances=cd_in,
                        charges=q_in,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=use_booth,
                        has_stern=has_stern,
                    )

                phis, ohps, sigmas = jax.vmap(_poisson_step)(c_traj)
                return c_traj, phis, ohps, sigmas

            _PNP_ODE_CACHE.set(ode_key, _run, tracked_objects=(rxn_src,))
            solve_ode = _run

        tau_edl = float(widths[0]) ** 2 / max(float(jnp.max(diffs)), 1.0e-18)
        times = jnp.linspace(0.0, float(final_time), int(num_points))
        dt0 = min(float(final_time) / max(num_points - 1, 1), max(10.0 * tau_edl, 1.0e-9), 1.0e-6)
        phys_ode = (
            widths,
            cdists,
            diffs,
            charges,
            v_mol,
            bulk_c,
            bulk_km if bulk_km is not None else jnp.zeros((n_sp,), dtype=float),
            sup_k if sup_k is not None else jnp.zeros((n_sp,), dtype=float),
            sup_c if sup_c is not None else jnp.zeros((n_sp,), dtype=float),
            jnp.asarray(pzc_v, dtype=float),
            jnp.asarray(bulk_v, dtype=float),
            jnp.asarray(float(stern_c) if stern_c is not None else 1.0, dtype=float),
            jnp.asarray(rel_perm, dtype=float),
            jnp.asarray(temp_k, dtype=float),
        )
        c_traj, phis, ohps, sigmas = solve_ode(
            jnp.reshape(c0, (-1,)),
            jnp.asarray(final_time, dtype=float),
            jnp.asarray(dt0, dtype=float),
            times,
            (flux_vec, jnp.asarray(u_m, dtype=float), phys_ode),
        )
        steric = self.steric_fraction(c_traj)
        local_ph_traj = (
            jax.vmap(
                lambda c_field: self.local_ph_from_surface_conc(
                    self.reaction_plane_concentrations(c_field)
                )
            )(c_traj)
            if self.ph_species is not None
            else None
        )
        return PNPSolution(
            times=times,
            concentrations=c_traj,
            potentials_v=phis,
            grid=self.grid_positions(),
            species=tuple(self.species),
            phi_ohp_v=ohps,
            surface_charge_c_m2=sigmas,
            steric_fraction=steric,
            local_ph=local_ph_traj,
        )


@dataclass(frozen=True)
class CoupledEDLMicrokineticModel:
    """Self-consistent 1D GMPNP + Stern EDL coupled with surface microkinetics."""

    edl_transport: PoissonNernstPlanckModel
    model: Any
    species_mapping: Mapping[str, str] = field(default_factory=dict)
    site_density_mol_m2: float = _DEFAULT_SITE_DENSITY_MOL_M2
    activity_reference_mol_m3: float | Mapping[str, float] = 1000.0
    stoich_flux_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    ph_species: str | None = None
    couple_ph_to_kinetics: bool = True
    ph_reference_mol_m3: float = 1000.0
    potential_drop_mode: Literal["stern", "full"] = "stern"
    field_dipole_coefficients: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    surface_supply_conductances: tuple[float, ...] | None = None
    surface_supply_concentrations: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if float(self.site_density_mol_m2) <= 0.0:
            raise ValueError("site_density_mol_m2 must be positive")
        if self.potential_drop_mode not in {"stern", "full"}:
            raise ValueError("potential_drop_mode must be 'stern' or 'full'")
        sp_set = set(self.edl_transport.species)
        gas_set = set(self.model.gas_species)
        rxn_set = set(self.model.network.reaction_labels)
        surf_set = set(self.model.network.species_names)
        for bl_sp, gas_sp in self.species_mapping.items():
            if bl_sp not in sp_set:
                raise ValueError(f"unknown transport species {bl_sp!r} in species_mapping")
            if gas_sp not in gas_set:
                raise ValueError(f"unknown model gas species {gas_sp!r} in species_mapping")
        for bl_sp, weights in self.stoich_flux_weights.items():
            if bl_sp not in sp_set:
                raise ValueError(f"unknown transport species {bl_sp!r} in stoich_flux_weights")
            for rxn in weights:
                if rxn not in rxn_set:
                    raise ValueError(f"unknown reaction {rxn!r} in stoich_flux_weights")
        for surf_sp in self.field_dipole_coefficients:
            if surf_sp not in surf_set:
                raise ValueError(f"unknown species {surf_sp!r} in field_dipole_coefficients")
        if self.ph_species is not None and self.ph_species not in sp_set:
            raise ValueError(f"ph_species {self.ph_species!r} is not in edl_transport.species")
        if self.ph_species is not None and self.ph_species not in {"OH-", "H+"}:
            raise ValueError("ph_species must be 'OH-' or 'H+'")
        if (self.surface_supply_conductances is None) != (
            self.surface_supply_concentrations is None
        ):
            raise ValueError(
                "surface_supply_conductances and surface_supply_concentrations must be set together"
            )
        n_sp = self.edl_transport.n_species
        if self.surface_supply_conductances is not None:
            if len(self.surface_supply_conductances) != n_sp:
                raise ValueError(
                    "surface_supply_conductances must match edl_transport species length "
                    f"({n_sp})"
                )
            for v in self.surface_supply_conductances:
                if not math.isfinite(float(v)) or float(v) < 0.0:
                    raise ValueError("surface_supply_conductances must be finite and non-negative")
        if self.surface_supply_concentrations is not None:
            if len(self.surface_supply_concentrations) != n_sp:
                raise ValueError(
                    "surface_supply_concentrations must match edl_transport species length "
                    f"({n_sp})"
                )
            for v in self.surface_supply_concentrations:
                if not math.isfinite(float(v)) or float(v) < 0.0:
                    raise ValueError(
                        "surface_supply_concentrations must be finite and non-negative"
                    )

    def _effective_transport(self) -> PoissonNernstPlanckModel:
        if (
            self.surface_supply_conductances is not None
            and self.surface_supply_concentrations is not None
        ):
            return replace(
                self.edl_transport,
                surface_supply_conductances=self.surface_supply_conductances,
                surface_supply_concentrations=self.surface_supply_concentrations,
            )
        return self.edl_transport

    def _coupling_matrices(
        self,
    ) -> tuple[jax.Array, tuple[int, ...], tuple[int, ...], jax.Array]:
        edl = self.edl_transport
        gas_species = tuple(self.model.gas_species)
        rxn_labels = tuple(self.model.network.reaction_labels)
        sp_names = tuple(self.model.network.species_names)
        stoich_np = np.asarray(self.model.network.stoichiometric_matrix, dtype=float)
        rxn_to_idx = {label: idx for idx, label in enumerate(rxn_labels)}
        gamma = float(self.site_density_mol_m2)

        prod_flux = np.zeros((edl.n_species, len(rxn_labels)), dtype=float)
        for b_idx, b_name in enumerate(edl.species):
            if b_name in self.stoich_flux_weights:
                for rxn_label, coeff in self.stoich_flux_weights[b_name].items():
                    prod_flux[b_idx, rxn_to_idx[rxn_label]] += gamma * float(coeff)
            elif b_name in self.species_mapping:
                gas_name = self.species_mapping[b_name]
                sp_idx = sp_names.index(gas_name)
                prod_flux[b_idx, :] += gamma * stoich_np[sp_idx, :]

        map_bl_idx: list[int] = []
        map_gas_idx: list[int] = []
        map_refs: list[float] = []
        gas_to_idx = {name: idx for idx, name in enumerate(gas_species)}
        for b_idx, b_name in enumerate(edl.species):
            if b_name not in self.species_mapping:
                continue
            ref_val = (
                float(self.activity_reference_mol_m3.get(b_name, 1000.0))
                if isinstance(self.activity_reference_mol_m3, Mapping)
                else float(self.activity_reference_mol_m3)
            )
            map_bl_idx.append(b_idx)
            map_gas_idx.append(gas_to_idx[self.species_mapping[b_name]])
            map_refs.append(ref_val)
        return (
            jnp.asarray(prod_flux, dtype=float),
            tuple(map_bl_idx),
            tuple(map_gas_idx),
            jnp.asarray(map_refs, dtype=float),
        )

    def _dipole_shift_vectors(self) -> tuple[jax.Array, jax.Array, bool]:
        sp_names = tuple(self.model.network.species_names)
        mu = np.zeros((len(sp_names),), dtype=float)
        alpha = np.zeros((len(sp_names),), dtype=float)
        has_dipole = bool(self.field_dipole_coefficients)
        for sp_name, (mu_val, alpha_val) in self.field_dipole_coefficients.items():
            idx = sp_names.index(sp_name)
            mu[idx] = float(mu_val)
            alpha[idx] = float(alpha_val)
        return jnp.asarray(mu, dtype=float), jnp.asarray(alpha, dtype=float), has_dipole

    def _surface_pressures_from_conc(
        self,
        surface_conc: jax.Array,
        *,
        base_pressures: jax.Array,
        map_bl_idx: tuple[int, ...],
        map_gas_idx: tuple[int, ...],
        c_refs: jax.Array,
    ) -> jax.Array:
        if not map_bl_idx:
            return base_pressures
        v_mol = self.edl_transport.steric_volumes_m3_per_mol()
        gamma = smooth_steric_gamma(jnp.sum(surface_conc * v_mol))
        bl_arr = jnp.asarray(map_bl_idx, dtype=jnp.int32)
        gas_arr = jnp.asarray(map_gas_idx, dtype=jnp.int32)
        mapped = gamma * jnp.maximum(surface_conc[bl_arr], 0.0) / c_refs
        return base_pressures.at[gas_arr].set(mapped)

    def _local_ph_from_surface_conc(self, surface_conc: jax.Array) -> jax.Array | None:
        if self.ph_species is None:
            return None
        idx = self.edl_transport.species.index(self.ph_species)
        v_mol = self.edl_transport.steric_volumes_m3_per_mol()
        gamma = smooth_steric_gamma(jnp.sum(surface_conc * v_mol))
        molar = jnp.maximum(gamma * surface_conc[idx] / float(self.ph_reference_mol_m3), 1.0e-14)
        log10_m = jnp.log10(molar)
        if self.ph_species == "OH-":
            pkw = water_pkw(float(self.edl_transport.temperature_k))
            return jnp.asarray(pkw, dtype=float) + log10_m
        return -log10_m

    def _resolve_params_for_edl_state(
        self,
        *,
        electrode_potential_v: jax.Array,
        pH: jax.Array,
        temperature: float | jax.Array,
        surface_conc: jax.Array,
        phi_ohp: jax.Array,
        sigma_c_m2: jax.Array,
        base_params: Any,
        mu_vec: jax.Array,
        alpha_vec: jax.Array,
        has_dipole: bool,
    ) -> tuple[Any, jax.Array | None, jax.Array]:
        local_ph = self._local_ph_from_surface_conc(surface_conc)
        u_eff = (
            electrode_potential_v - phi_ohp
            if self.potential_drop_mode == "stern"
            else electrode_potential_v
        )
        resolved_ph = local_ph if (self.couple_ph_to_kinetics and local_ph is not None) else pH
        if hasattr(self.model, "parameters_at_potential_ph"):
            if hasattr(self.model, "unshifted_base_parameters"):
                params = self.model.parameters_at_potential_ph(
                    potential=u_eff,
                    pH=resolved_ph,
                    temperature=temperature,
                    base_parameters=base_params,
                )
            else:
                params = self.model.parameters_at_potential_ph(
                    potential=u_eff, pH=resolved_ph, temperature=temperature
                )
        else:
            params = base_params
        if has_dipole:
            e_stern_v_per_m = sigma_c_m2 / (
                _VACUUM_PERMITTIVITY_F_M
                * jnp.maximum(
                    jnp.asarray(self.edl_transport.stern_relative_permittivity, dtype=float),
                    1.0e-12,
                )
            )
            e_v_per_ang = e_stern_v_per_m / _ANGSTROM_PER_M
            shift_ev = mu_vec * e_v_per_ang + 0.5 * alpha_vec * (e_v_per_ang * e_v_per_ang)
            new_sp = params.species_energies + shift_ev
            dg_dipole = self.model.network.stoichiometric_matrix.T @ shift_ev
            beta_eff = jnp.where(params.bep_alpha > 0.0, params.bep_alpha, 0.5)
            raw_f = params.base_activation_energy + beta_eff * dg_dipole
            rev_e = params.reverse_activation_energy
            # Smooth thermodynamic envelope on the SAME tau as the elementary-step
            # side (BARRIER_SMOOTH_TAU_EV): replaces the hard max(·, 0) /
            # max(-min(f, r), 0) clamps whose C0 kinks break AD gradients.  The
            # reversible clamp-up keeps ea_f - ea_r = raw_f - raw_r exactly, so
            # k_f / k_r = exp(-(raw_f - raw_r) / k_B T) is unchanged.
            if rev_e is None:
                ea_f = smooth_max2(raw_f, jnp.zeros_like(raw_f))
                ea_r = None
            else:
                rev_finite = jnp.isfinite(rev_e)
                safe_rev = jnp.where(rev_finite, rev_e, 0.0)
                raw_r = safe_rev - (1.0 - beta_eff) * dg_dipole
                clamp_up = smooth_max3(-raw_f, -raw_r, jnp.zeros_like(raw_f))
                ea_f = jnp.where(
                    rev_finite, raw_f + clamp_up, smooth_max2(raw_f, jnp.zeros_like(raw_f))
                )
                ea_r = jnp.where(rev_finite, raw_r + clamp_up, rev_e)
            params = replace(
                params,
                species_energies=new_sp,
                base_activation_energy=ea_f,
                reverse_activation_energy=ea_r,
            )
        return params, local_ph, u_eff

    def solve_coupled_steady_state(
        self,
        *,
        potential: float | None = None,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array | None = None,
        warmup_time_s: float | None = None,
        max_iterations: int = 120,
        tolerance: float = 1.0e-8,
    ) -> CoupledEDLSteadySolution:
        """Monolithic DAE SER-PTC solver on ``[theta, c(x), phi(x)]``."""
        edl = self._effective_transport()
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        u_val = float(edl.electrode_potential_v if potential is None else potential)
        ph_val = float(getattr(self.model, "pH", 7.0) if pH is None else pH)

        th0 = self.model._coerce_adsorbate_coverages(initial_coverages)
        if initial_concentrations is not None:
            c0 = jnp.asarray(initial_concentrations, dtype=float)
            phi0, _, _ = edl.solve_poisson(c0, electrode_potential_v=u_val)
        elif warmup_time_s is not None and warmup_time_s > 0.0:
            warm = self.integrate_coupled(
                final_time=float(warmup_time_s),
                num_points=2,
                potential=u_val,
                pH=ph_val,
                temperature=resolved_t,
                initial_coverages=th0,
                initial_concentrations=edl.initial_concentrations(),
            )
            th0 = self.model._coerce_adsorbate_coverages(
                {sp: float(warm.coverages[-1, i]) for i, sp in enumerate(warm.surface_species)}
            )
            c0 = warm.concentrations[-1]
            phi0 = warm.potentials_v[-1]
        elif abs(u_val - float(edl.pzc_potential_v)) > 0.25:
            edl_warm = edl.solve_steady_state(electrode_potential_v=u_val)
            c0 = edl_warm.concentrations
            phi0 = edl_warm.potentials_v
        else:
            c0 = edl.initial_concentrations()
            phi0, _, _ = edl.solve_poisson(c0, electrode_potential_v=u_val)
        y0 = jnp.concatenate([th0, jnp.reshape(c0, (-1,)), phi0])

        base_params = (
            self.model.unshifted_base_parameters()
            if hasattr(self.model, "unshifted_base_parameters")
            else (
                self.model.build_runtime_parameters(
                    temperature=resolved_t, potential=u_val, pH=ph_val
                )
                if hasattr(self.model, "parameters_at_potential_ph")
                else self.model.build_runtime_parameters(temperature=resolved_t)
            )
        )
        p_leaves, p_treedef = jax.tree_util.tree_flatten(base_params)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        mu_vec, alpha_vec, has_dipole = self._dipole_shift_vectors()
        widths, cdists, diffs, charges, v_mol, bulk_c, bulk_km, sup_k, sup_c = edl._packed_arrays()
        rxn_src = edl._effective_reaction_source()
        base_press = jnp.asarray(self.model.gas_partial_pressures, dtype=float)

        n_ads = int(self.model.n_adsorbates)
        n_pts = edl.n_points
        n_sp = edl.n_species
        n_c = n_pts * n_sp
        c_scale = max(float(jnp.max(bulk_c)), 1.0)
        cell_flux_scale = jnp.reshape(
            jnp.broadcast_to((jnp.max(diffs) * c_scale / widths)[:, None], (n_pts, n_sp)), (-1,)
        )
        eps_const = _VACUUM_PERMITTIVITY_F_M * float(edl.relative_permittivity)
        phi_cell_scale = jnp.maximum(eps_const * 0.025 / widths, 1.0e-6)
        has_steric = edl.ion_diameters_m is not None
        mass_diag = jnp.concatenate(
            [
                jnp.ones((n_ads,), dtype=float),
                jnp.reshape(jnp.broadcast_to(widths[:, None], (n_pts, n_sp)), (-1,)),
                jnp.zeros((n_pts,), dtype=float),
            ]
        )

        edl_pzc_v = float(edl.pzc_potential_v)
        edl_bulk_v = float(edl.bulk_potential_v)
        edl_stern_c = edl.stern_capacitance_f_m2
        has_stern = edl_stern_c is not None
        has_bulk_km = bulk_km is not None
        has_sup = sup_k is not None and sup_c is not None
        edl_rel_perm = float(edl.relative_permittivity)
        edl_temp_k = float(edl.temperature_k)
        edl_booth = bool(edl.booth_dielectric)
        ss_key = (
            identity_token(self),
            identity_token(self.model),
            n_pts,
            n_sp,
            edl_booth,
            has_steric,
            has_stern,
            has_bulk_km,
            has_sup,
            identity_token(rxn_src) if rxn_src is not None else None,
            self.potential_drop_mode,
            self.ph_species,
            self.couple_ph_to_kinetics,
            has_dipole,
            p_treedef,
            int(max_iterations),
        )
        ss_fn = _COUPLED_EDL_SS_CACHE.get(ss_key)
        if ss_fn is None:
            alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.004), dtype=float)
            get_coupled_ss = weak_object_accessor(self)
            get_rxn_css = weak_object_accessor(rxn_src) if rxn_src is not None else None
            rxn_css = (lambda c: get_rxn_css()(c)) if get_rxn_css is not None else None

            @jax.jit
            def _solve_ss(
                y_in: jax.Array,
                u_in: jax.Array,
                ph_in: jax.Array,
                t_in: jax.Array,
                bp_leaves: tuple[Any, ...],
                edl_phys: tuple[jax.Array, ...],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                bp = jax.tree_util.tree_unflatten(p_treedef, bp_leaves)
                live_self = get_coupled_ss()
                (
                    w_in,
                    cd_in,
                    d_in,
                    q_in,
                    vm_in,
                    bc_in,
                    bkm_in,
                    sk_in,
                    sc_in,
                    pzc_in,
                    bv_in,
                    stern_in,
                    rp_in,
                    tk_in,
                    c_scale_in,
                    cf_scale_in,
                    pf_scale_in,
                    mass_in,
                    tol_in,
                ) = edl_phys

                def _res(y_vec: jax.Array) -> jax.Array:
                    th = y_vec[:n_ads]
                    conc = jnp.reshape(y_vec[n_ads : n_ads + n_c], (n_pts, n_sp))
                    phi = y_vec[n_ads + n_c :]
                    rp_conc = live_self.edl_transport.reaction_plane_concentrations(conc)
                    p_surf = live_self._surface_pressures_from_conc(
                        rp_conc,
                        base_pressures=base_press,
                        map_bl_idx=map_bl_idx,
                        map_gas_idx=map_gas_idx,
                        c_refs=c_refs,
                    )
                    _, _, phi_ohp, sigma_val, _ = _compute_gmpnp_residuals(
                        conc,
                        phi,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=jnp.zeros((n_sp,), dtype=float),
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_css,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=edl_booth,
                        has_stern=has_stern,
                    )
                    eff_p, _, _ = live_self._resolve_params_for_edl_state(
                        electrode_potential_v=u_in,
                        pH=ph_in,
                        temperature=t_in,
                        surface_conc=rp_conc,
                        phi_ohp=phi_ohp,
                        sigma_c_m2=sigma_val,
                        base_params=bp,
                        mu_vec=mu_vec,
                        alpha_vec=alpha_vec,
                        has_dipole=has_dipole,
                    )
                    r_surf = live_self.model.surface_source_terms(
                        th, parameters=eff_p, temperature=t_in, gas_partial_pressures=p_surf
                    )
                    rates = live_self.model.net_rates_array(
                        th, parameters=eff_p, temperature=t_in, gas_partial_pressures=p_surf
                    )
                    flux = -(prod_flux @ rates)
                    c_bal, p_bal, _, _, _ = _compute_gmpnp_residuals(
                        conc,
                        phi,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=flux,
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_css,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=edl_booth,
                        has_stern=has_stern,
                    )
                    return jnp.concatenate([r_surf, jnp.reshape(c_bal, (-1,)), p_bal])

                def _snorm(raw: jax.Array) -> jax.Array:
                    rs = raw[:n_ads]
                    rc = raw[n_ads : n_ads + n_c] / cf_scale_in
                    rp = raw[n_ads + n_c :] / pf_scale_in
                    return jnp.sqrt(jnp.mean(rs * rs) + jnp.mean(rc * rc) + jnp.mean(rp * rp))

                r0 = _res(y_in)
                n0 = _snorm(r0)
                dt0 = jnp.asarray(1.0e12, dtype=float)
                conv0 = jnp.isfinite(n0) & (n0 <= tol_in)

                def cond_fn(carry: tuple[Any, ...]) -> jax.Array:
                    it, _, _, _, _, _, _, conv = carry
                    return cast(jax.Array, (it < max_iterations) & (~conv))

                def body_fn(carry: tuple[Any, ...]) -> tuple[Any, ...]:
                    it, yc, fc, nc, n_best, stall, dtc, _ = carry
                    jac = jax.jacfwd(_res)(yc)
                    step = jnp.linalg.solve(jnp.diag(mass_in / dtc) - jac, fc)
                    step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

                    c_cur = jnp.reshape(yc[n_ads : n_ads + n_c], (n_pts, n_sp))
                    dc_step = jnp.reshape(step[n_ads : n_ads + n_c], (n_pts, n_sp))
                    neg_mask = (dc_step < -1.0e-18) & (c_cur > 1.0e-3 * c_scale_in)
                    ratios = jnp.where(
                        neg_mask, -0.95 * c_cur / jnp.where(neg_mask, dc_step, -1.0), jnp.inf
                    )
                    alpha_lim = jnp.min(ratios)
                    if has_steric:
                        phi_cur = jnp.sum(c_cur * vm_in[None, :], axis=1)
                        d_phi = jnp.sum(dc_step * vm_in[None, :], axis=1)
                        inc_mask = d_phi > 1.0e-18
                        room = jnp.maximum((1.0 - 1.0e-11) - phi_cur, 1.0e-11)
                        alpha_s = jnp.where(
                            inc_mask, 0.90 * room / jnp.where(inc_mask, d_phi, 1.0), jnp.inf
                        )
                        alpha_lim = jnp.minimum(alpha_lim, jnp.min(alpha_s))

                    dphi_step = step[n_ads + n_c :]
                    dphi_max = jnp.max(jnp.abs(dphi_step))
                    alpha_lim = jnp.minimum(alpha_lim, 0.25 / jnp.maximum(dphi_max, 1.0e-12))
                    alpha_cap = jnp.clip(alpha_lim, 1.0e-9, 1.0)
                    cand_alphas = jnp.minimum(1.0, alpha_cap * alphas)

                    def _try(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                        cand = yc + a * step
                        th_c = live_self.model._project_adsorbates(cand[:n_ads])
                        c_c = jnp.maximum(
                            jnp.reshape(cand[n_ads : n_ads + n_c], (n_pts, n_sp)), 0.0
                        )
                        cand_p = jnp.concatenate(
                            [th_c, jnp.reshape(c_c, (-1,)), cand[n_ads + n_c :]]
                        )
                        fc_c = _res(cand_p)
                        nc_c = _snorm(fc_c)
                        s_ok = (
                            jnp.max(jnp.sum(c_c * vm_in[None, :], axis=1)) < (1.0 - 1.0e-12)
                            if has_steric
                            else jnp.asarray(True)
                        )
                        ok = jnp.isfinite(nc_c) & jnp.all(jnp.isfinite(cand_p)) & s_ok
                        return jnp.where(ok, nc_c, jnp.inf), cand_p, fc_c

                    ncs, ycs, fcs = jax.vmap(_try)(cand_alphas)
                    best = jnp.argmin(ncs)
                    use_full = (
                        (ncs[0] <= jnp.maximum(20.0 * n_best, 1.0))
                        & (ncs[0] < jnp.inf)
                        & (stall < 4)
                    )
                    idx = jnp.where(use_full, 0, best)
                    cn, cy, cf = ncs[idx], ycs[idx], fcs[idx]
                    accept = (cn < jnp.inf) & (use_full | (cn < nc) | (stall < 3))
                    ny = jnp.where(accept, cy, yc)
                    nf = jnp.where(accept, cf, fc)
                    nn = jnp.where(accept, cn, nc)
                    new_best = jnp.minimum(n_best, nn)
                    new_stall = jnp.where(nn < n_best, jnp.asarray(0, dtype=jnp.int32), stall + 1)
                    ndt = jnp.where(
                        cn < nc,
                        jnp.clip(dtc * 10.0, 1.0e-12, 1.0e14),
                        jnp.where(accept, dtc, jnp.maximum(dtc * 0.1, 1.0e-14)),
                    )
                    return (
                        it + 1,
                        ny,
                        nf,
                        nn,
                        new_best,
                        new_stall,
                        ndt,
                        (nn <= tol_in) & jnp.all(jnp.isfinite(ny)),
                    )

                _, y_sol, _, n_sol, _, _, _, conv_sol = jax.lax.while_loop(
                    cond_fn,
                    body_fn,
                    (
                        jnp.asarray(0, dtype=jnp.int32),
                        y_in,
                        r0,
                        n0,
                        n0,
                        jnp.asarray(0, dtype=jnp.int32),
                        dt0,
                        conv0,
                    ),
                )
                return y_sol, n_sol, conv_sol

            _COUPLED_EDL_SS_CACHE.set(
                ss_key,
                _solve_ss,
                tracked_objects=(self, self.model, rxn_src),
            )
            ss_fn = _solve_ss

        edl_phys_args = (
            widths,
            cdists,
            diffs,
            charges,
            v_mol,
            bulk_c,
            bulk_km if bulk_km is not None else jnp.zeros((n_sp,), dtype=float),
            sup_k if sup_k is not None else jnp.zeros((n_sp,), dtype=float),
            sup_c if sup_c is not None else jnp.zeros((n_sp,), dtype=float),
            jnp.asarray(edl_pzc_v, dtype=float),
            jnp.asarray(edl_bulk_v, dtype=float),
            jnp.asarray(float(edl_stern_c) if edl_stern_c is not None else 1.0, dtype=float),
            jnp.asarray(edl_rel_perm, dtype=float),
            jnp.asarray(edl_temp_k, dtype=float),
            jnp.asarray(c_scale, dtype=float),
            cell_flux_scale,
            phi_cell_scale,
            mass_diag,
            jnp.asarray(float(tolerance), dtype=float),
        )
        y_sol, norm_jax, conv_jax = ss_fn(
            y0,
            jnp.asarray(u_val, dtype=float),
            jnp.asarray(ph_val, dtype=float),
            jnp.asarray(resolved_t, dtype=float),
            tuple(p_leaves),
            edl_phys_args,
        )
        if not bool(conv_jax) and initial_concentrations is not None:
            edl_warm = edl.solve_steady_state(electrode_potential_v=u_val)
            y_warm = jnp.concatenate(
                [th0, jnp.reshape(edl_warm.concentrations, (-1,)), edl_warm.potentials_v]
            )
            y_sol2, norm_jax2, conv_jax2 = ss_fn(
                y_warm,
                jnp.asarray(u_val, dtype=float),
                jnp.asarray(ph_val, dtype=float),
                jnp.asarray(resolved_t, dtype=float),
                tuple(p_leaves),
                edl_phys_args,
            )
            if bool(conv_jax2) or float(norm_jax2) < float(norm_jax):
                y_sol, norm_jax, conv_jax = y_sol2, norm_jax2, conv_jax2
        th_ads = y_sol[:n_ads]
        conc_sol = jnp.reshape(y_sol[n_ads : n_ads + n_c], (n_pts, n_sp))
        phi_sol = y_sol[n_ads + n_c :]
        full_cov = self.model.full_coverages(th_ads)
        rp_conc = edl.reaction_plane_concentrations(conc_sol)
        p_surf = self._surface_pressures_from_conc(
            rp_conc,
            base_pressures=base_press,
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        _, _, phi_ohp_jax, sigma_jax, steric_jax = _compute_gmpnp_residuals(
            conc_sol,
            phi_sol,
            widths=widths,
            center_distances=cdists,
            diffusivities=diffs,
            charges=charges,
            v_steric_m3_mol=v_mol,
            surface_fluxes=jnp.zeros((n_sp,), dtype=float),
            bulk_concentrations=bulk_c,
            bulk_mass_transfer_coefficients=bulk_km,
            surface_supply_conductances=sup_k,
            surface_supply_concentrations=sup_c,
            reaction_source=rxn_src,
            electrode_potential_v=u_val,
            pzc_potential_v=float(edl.pzc_potential_v),
            bulk_potential_v=float(edl.bulk_potential_v),
            stern_capacitance_f_m2=edl.stern_capacitance_f_m2,
            relative_permittivity=float(edl.relative_permittivity),
            temperature_k=float(edl.temperature_k),
            booth_dielectric=bool(edl.booth_dielectric),
        )
        eff_p, local_ph, _ = self._resolve_params_for_edl_state(
            electrode_potential_v=jnp.asarray(u_val, dtype=float),
            pH=jnp.asarray(ph_val, dtype=float),
            temperature=resolved_t,
            surface_conc=rp_conc,
            phi_ohp=phi_ohp_jax,
            sigma_c_m2=sigma_jax,
            base_params=base_params,
            mu_vec=mu_vec,
            alpha_vec=alpha_vec,
            has_dipole=has_dipole,
        )
        rates = self.model.net_rates_array(
            th_ads, parameters=eff_p, temperature=resolved_t, gas_partial_pressures=p_surf
        )
        fluxes = -(prod_flux @ rates)
        current = None
        if n_electrons is not None and hasattr(self.model, "_coerce_n_electrons_vector"):
            n_vec = self.model._coerce_n_electrons_vector(n_electrons)
            site_cm2 = float(self.site_density_mol_m2) * _AVOGADRO / 1.0e4
            current = float(-_ELEMENTARY_CHARGE_C * site_cm2 * jnp.sum(rates * n_vec))
        e_stern = float(sigma_jax) / (
            _VACUUM_PERMITTIVITY_F_M * max(float(edl.stern_relative_permittivity), 1.0e-12)
        )
        rp_steric = float(edl.steric_fraction(rp_conc[None, :])[0])
        gamma0 = 1.0 / max(1.0 - min(rp_steric, 1.0 - 1.0e-12), 1.0e-12)
        surf_act = gamma0 * rp_conc
        surf_indices = tuple(self.model.network.surface_indices)
        surf_names = tuple(self.model.network.species_names[i] for i in surf_indices)
        return CoupledEDLSteadySolution(
            coverages=full_cov[jnp.asarray(surf_indices)],
            adsorbate_coverages=th_ads,
            surface_species=surf_names,
            concentrations=conc_sol,
            potentials_v=phi_sol,
            grid=edl.grid_positions(),
            bl_species=tuple(edl.species),
            surface_concentrations=rp_conc,
            surface_activities=surf_act,
            surface_partial_pressures=p_surf,
            surface_fluxes=fluxes,
            net_rates=rates,
            reaction_labels=tuple(self.model.network.reaction_labels),
            phi_ohp_v=float(phi_ohp_jax),
            surface_charge_c_m2=float(sigma_jax),
            stern_electric_field_v_m=e_stern,
            steric_fraction_surface=rp_steric,
            residual_norm=float(norm_jax),
            converged=bool(conv_jax),
            current_density=current,
            local_ph=None if local_ph is None else float(local_ph),
            interfacial_potential=u_val,
            applied_potential=u_val,
        )

    def integrate_coupled(
        self,
        *,
        final_time: float,
        num_points: int = 51,
        potential: float | None = None,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array | None = None,
    ) -> CoupledEDLSolution:
        """Integrate coupled surface microkinetics + 1D GMPNP EDL transient dynamics."""
        if final_time <= 0.0:
            raise ValueError("final_time must be positive")
        if num_points < 2:
            raise ValueError("num_points must be at least 2")

        edl = self._effective_transport()
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        u_val = float(edl.electrode_potential_v if potential is None else potential)
        ph_val = float(getattr(self.model, "pH", 7.0) if pH is None else pH)

        th0 = self.model._coerce_adsorbate_coverages(initial_coverages)
        c0 = (
            edl.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        if c0.shape != (edl.n_points, edl.n_species):
            raise ValueError(
                f"initial_concentrations must have shape {(edl.n_points, edl.n_species)}, "
                f"got {c0.shape}"
            )
        phi0, _, _ = edl.solve_poisson(c0, electrode_potential_v=u_val)
        y0 = jnp.concatenate([th0, jnp.reshape(c0, (-1,)), phi0])

        base_params = (
            self.model.unshifted_base_parameters()
            if hasattr(self.model, "unshifted_base_parameters")
            else (
                self.model.build_runtime_parameters(
                    temperature=resolved_t, potential=u_val, pH=ph_val
                )
                if hasattr(self.model, "parameters_at_potential_ph")
                else self.model.build_runtime_parameters(temperature=resolved_t)
            )
        )
        p_leaves, p_treedef = jax.tree_util.tree_flatten(base_params)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        mu_vec, alpha_vec, has_dipole = self._dipole_shift_vectors()
        widths, cdists, diffs, charges, v_mol, bulk_c, bulk_km, sup_k, sup_c = edl._packed_arrays()
        rxn_src = edl._effective_reaction_source()
        base_press = jnp.asarray(self.model.gas_partial_pressures, dtype=float)

        n_ads = int(self.model.n_adsorbates)
        n_pts = edl.n_points
        n_sp = edl.n_species
        n_c = n_pts * n_sp
        has_steric = edl.ion_diameters_m is not None
        c_scale = max(float(jnp.max(bulk_c)), 1.0)
        cell_flux_scale = jnp.reshape(
            jnp.broadcast_to((jnp.max(diffs) * c_scale / widths)[:, None], (n_pts, n_sp)), (-1,)
        )
        eps_const = _VACUUM_PERMITTIVITY_F_M * float(edl.relative_permittivity)
        phi_cell_scale = jnp.maximum(eps_const * 0.025 / widths, 1.0e-6)
        mass_diag = jnp.concatenate(
            [
                jnp.ones((n_ads,), dtype=float),
                jnp.reshape(jnp.broadcast_to(widths[:, None], (n_pts, n_sp)), (-1,)),
                jnp.zeros((n_pts,), dtype=float),
            ]
        )

        edl_pzc_v = float(edl.pzc_potential_v)
        edl_bulk_v = float(edl.bulk_potential_v)
        edl_stern_c = edl.stern_capacitance_f_m2
        has_stern = edl_stern_c is not None
        has_bulk_km = bulk_km is not None
        has_sup = sup_k is not None and sup_c is not None
        edl_rel_perm = float(edl.relative_permittivity)
        edl_temp_k = float(edl.temperature_k)
        edl_booth = bool(edl.booth_dielectric)
        ode_key = (
            identity_token(self),
            identity_token(self.model),
            n_pts,
            n_sp,
            int(num_points),
            edl_booth,
            has_steric,
            has_stern,
            has_bulk_km,
            has_sup,
            identity_token(rxn_src) if rxn_src is not None else None,
            map_bl_idx,
            map_gas_idx,
            self.potential_drop_mode,
            self.ph_species,
            self.couple_ph_to_kinetics,
            has_dipole,
            p_treedef,
        )
        run_ode = _COUPLED_EDL_ODE_CACHE.get(ode_key)
        if run_ode is None:
            alphas_be = jnp.asarray((1.0, 0.5, 0.25, 0.05), dtype=float)
            get_coupled_ode = weak_object_accessor(self)
            get_rxn_code = weak_object_accessor(rxn_src) if rxn_src is not None else None
            rxn_code = (lambda c: get_rxn_code()(c)) if get_rxn_code is not None else None

            @jax.jit
            def _run(
                y_in: jax.Array,
                dt0: jax.Array,
                ts: jax.Array,
                args: tuple[
                    tuple[Any, ...], jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...]
                ],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                bp_leaves, u_in, ph_in, t_in, edl_phys = args
                bp = jax.tree_util.tree_unflatten(p_treedef, bp_leaves)
                live_self = get_coupled_ode()
                (
                    w_in,
                    cd_in,
                    d_in,
                    q_in,
                    vm_in,
                    bc_in,
                    bkm_in,
                    sk_in,
                    sc_in,
                    pzc_in,
                    bv_in,
                    stern_in,
                    rp_in,
                    tk_in,
                    c_scale_in,
                    cf_scale_in,
                    pf_scale_in,
                    mass_in,
                ) = edl_phys

                def _res_dae(yv: jax.Array) -> jax.Array:
                    th = yv[:n_ads]
                    conc = jnp.reshape(yv[n_ads : n_ads + n_c], (n_pts, n_sp))
                    phi = yv[n_ads + n_c :]
                    _, _, phi_ohp, sigma_val, _ = _compute_gmpnp_residuals(
                        conc,
                        phi,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=jnp.zeros((n_sp,), dtype=float),
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_code,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=edl_booth,
                        has_stern=has_stern,
                    )
                    rp_conc = live_self.edl_transport.reaction_plane_concentrations(conc)
                    p_surf = live_self._surface_pressures_from_conc(
                        rp_conc,
                        base_pressures=base_press,
                        map_bl_idx=map_bl_idx,
                        map_gas_idx=map_gas_idx,
                        c_refs=c_refs,
                    )
                    eff_p, _, _ = live_self._resolve_params_for_edl_state(
                        electrode_potential_v=u_in,
                        pH=ph_in,
                        temperature=t_in,
                        surface_conc=rp_conc,
                        phi_ohp=phi_ohp,
                        sigma_c_m2=sigma_val,
                        base_params=bp,
                        mu_vec=mu_vec,
                        alpha_vec=alpha_vec,
                        has_dipole=has_dipole,
                    )
                    d_th = live_self.model.surface_source_terms(
                        th, parameters=eff_p, temperature=t_in, gas_partial_pressures=p_surf
                    )
                    rates = live_self.model.net_rates_array(
                        th, parameters=eff_p, temperature=t_in, gas_partial_pressures=p_surf
                    )
                    flux = -(prod_flux @ rates)
                    c_bal, p_bal, _, _, _ = _compute_gmpnp_residuals(
                        conc,
                        phi,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=flux,
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_code,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=edl_booth,
                        has_stern=has_stern,
                    )
                    return jnp.concatenate([d_th, jnp.reshape(c_bal, (-1,)), p_bal])

                def _snorm(raw: jax.Array) -> jax.Array:
                    rs = raw[:n_ads]
                    rc = raw[n_ads : n_ads + n_c] / cf_scale_in
                    rp = raw[n_ads + n_c :] / pf_scale_in
                    return jnp.sqrt(jnp.mean(rs * rs) + jnp.mean(rc * rc) + jnp.mean(rp * rp))

                def advance_interval(
                    carry: tuple[jax.Array, jax.Array, jax.Array],
                    t_target: jax.Array,
                ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
                    t_cur, y_cur, dt_cur = carry

                    def cond(st: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
                        return cast(jax.Array, (st[0] < t_target - 1.0e-15) & (st[3] < 2000))

                    def step_fn(
                        st: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
                    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                        t, y_old, dt, nsteps = st
                        h = jnp.minimum(dt, t_target - t)

                        def be_solve(dt_try: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                            def r_be(y_try: jax.Array) -> jax.Array:
                                return _res_dae(y_try) - (mass_in / dt_try) * (y_try - y_old)

                            def n_cond(nc: tuple[Any, ...]) -> jax.Array:
                                return cast(jax.Array, (nc[0] < 12) & (~nc[4]))

                            def n_body(nc: tuple[Any, ...]) -> tuple[Any, ...]:
                                it, yy, ff, nn, _ = nc
                                jac = jax.jacfwd(r_be)(yy)
                                s = jnp.linalg.solve(-jac, ff)
                                s = jnp.where(jnp.all(jnp.isfinite(s)), s, 0.0)
                                cc = jnp.reshape(yy[n_ads : n_ads + n_c], (n_pts, n_sp))
                                dc = jnp.reshape(s[n_ads : n_ads + n_c], (n_pts, n_sp))
                                neg = (dc < -1.0e-18) & (cc > 1.0e-3 * c_scale_in)
                                ap = jnp.min(
                                    jnp.where(neg, -0.95 * cc / jnp.where(neg, dc, -1.0), jnp.inf)
                                )
                                if has_steric:
                                    phic = jnp.sum(cc * vm_in[None, :], axis=1)
                                    dp = jnp.sum(dc * vm_in[None, :], axis=1)
                                    inc = dp > 1.0e-18
                                    room = jnp.maximum((1.0 - 1.0e-11) - phic, 1.0e-11)
                                    ap = jnp.minimum(
                                        ap,
                                        jnp.min(
                                            jnp.where(
                                                inc,
                                                0.90 * room / jnp.where(inc, dp, 1.0),
                                                jnp.inf,
                                            )
                                        ),
                                    )
                                ap = jnp.minimum(
                                    ap,
                                    0.25 / jnp.maximum(jnp.max(jnp.abs(s[n_ads + n_c :])), 1.0e-12),
                                )
                                acap = jnp.clip(ap, 1.0e-6, 1.0)
                                cands = acap * alphas_be

                                def _tr(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                                    yc = yy + a * s
                                    tc = live_self.model._project_adsorbates(yc[:n_ads])
                                    ccc = jnp.maximum(
                                        jnp.reshape(yc[n_ads : n_ads + n_c], (n_pts, n_sp)), 0.0
                                    )
                                    yp = jnp.concatenate(
                                        [tc, jnp.reshape(ccc, (-1,)), yc[n_ads + n_c :]]
                                    )
                                    fp = r_be(yp)
                                    np_ = _snorm(fp)
                                    s_ok = (
                                        jnp.max(jnp.sum(ccc * vm_in[None, :], axis=1))
                                        < (1.0 - 1.0e-12)
                                        if has_steric
                                        else jnp.asarray(True)
                                    )
                                    ok = jnp.isfinite(np_) & jnp.all(jnp.isfinite(yp)) & s_ok
                                    return jnp.where(ok, np_, jnp.inf), yp, fp

                                ns, ys_arr, fs_arr = jax.vmap(_tr)(cands)
                                b = jnp.argmin(ns)
                                imp = ns[b] < nn
                                nn_new = jnp.where(imp, ns[b], nn)
                                return (
                                    it + 1,
                                    jnp.where(imp, ys_arr[b], yy),
                                    jnp.where(imp, fs_arr[b], ff),
                                    nn_new,
                                    nn_new <= 1.0e-5,
                                )

                            f0 = r_be(y_old)
                            n0 = _snorm(f0)
                            itf, yf, _, _, ok = jax.lax.while_loop(
                                n_cond,
                                n_body,
                                (
                                    jnp.asarray(0, dtype=jnp.int32),
                                    y_old,
                                    f0,
                                    n0,
                                    n0 <= 1.0e-5,
                                ),
                            )
                            return itf, yf, ok

                        def retry_c(
                            rc: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
                        ) -> jax.Array:
                            return cast(jax.Array, (~rc[2]) & (rc[3] < 8))

                        def retry_b(
                            rc: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
                        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                            h_try, _, _, k = rc
                            itf, yf, ok = be_solve(h_try)
                            del itf
                            return (
                                jnp.where(ok, h_try, 0.25 * h_try),
                                yf,
                                ok,
                                k + 1,
                            )

                        h0, yf, ok, _ = jax.lax.while_loop(
                            retry_c,
                            retry_b,
                            (h, y_old, jnp.asarray(False), jnp.asarray(0, dtype=jnp.int32)),
                        )
                        dt_next = jnp.where(
                            ok, jnp.clip(h0 * 2.5, 1.0e-11, 2.0), jnp.maximum(0.25 * h0, 1.0e-12)
                        )
                        return (
                            jnp.where(ok, t + h0, t_target),
                            jnp.where(ok, yf, y_old),
                            dt_next,
                            nsteps + 1,
                        )

                    _, y_fin, dt_fin, _ = jax.lax.while_loop(
                        cond, step_fn, (t_cur, y_cur, dt_cur, jnp.asarray(0, dtype=jnp.int32))
                    )
                    return (t_target, y_fin, dt_fin), y_fin

                _, traj_tail = jax.lax.scan(
                    advance_interval,
                    (ts[0], y_in, dt0),
                    ts[1:],
                )
                ys = jnp.concatenate([y_in[None, :], traj_tail], axis=0)
                th_traj = ys[:, :n_ads]
                c_traj = jnp.maximum(
                    jnp.reshape(ys[:, n_ads : n_ads + n_c], (int(num_points), n_pts, n_sp)), 0.0
                )
                phis = ys[:, n_ads + n_c :]

                def _diag_step(c_i: jax.Array, phi_i: jax.Array) -> tuple[jax.Array, jax.Array]:
                    _, _, ohp_i, sig_i, _ = _compute_gmpnp_residuals(
                        c_i,
                        phi_i,
                        widths=w_in,
                        center_distances=cd_in,
                        diffusivities=d_in,
                        charges=q_in,
                        v_steric_m3_mol=vm_in,
                        surface_fluxes=jnp.zeros((n_sp,), dtype=float),
                        bulk_concentrations=bc_in,
                        bulk_mass_transfer_coefficients=bkm_in if has_bulk_km else None,
                        surface_supply_conductances=sk_in if has_sup else None,
                        surface_supply_concentrations=sc_in if has_sup else None,
                        reaction_source=rxn_code,
                        electrode_potential_v=u_in,
                        pzc_potential_v=pzc_in,
                        bulk_potential_v=bv_in,
                        stern_capacitance_f_m2=stern_in if has_stern else None,
                        relative_permittivity=rp_in,
                        temperature_k=tk_in,
                        booth_dielectric=edl_booth,
                        has_stern=has_stern,
                    )
                    return ohp_i, sig_i

                ohps, sigmas = jax.vmap(_diag_step)(c_traj, phis)
                return th_traj, c_traj, phis, ohps, sigmas

            _COUPLED_EDL_ODE_CACHE.set(ode_key, _run, tracked_objects=(self, self.model, rxn_src))
            run_ode = _run

        tau_edl = float(widths[0]) ** 2 / max(float(jnp.max(diffs)), 1.0e-18)
        times = jnp.linspace(0.0, float(final_time), int(num_points))
        dt0 = min(float(final_time) / max(num_points - 1, 1), max(10.0 * tau_edl, 1.0e-9), 1.0e-7)
        edl_phys_ode = (
            widths,
            cdists,
            diffs,
            charges,
            v_mol,
            bulk_c,
            bulk_km if bulk_km is not None else jnp.zeros((n_sp,), dtype=float),
            sup_k if sup_k is not None else jnp.zeros((n_sp,), dtype=float),
            sup_c if sup_c is not None else jnp.zeros((n_sp,), dtype=float),
            jnp.asarray(edl_pzc_v, dtype=float),
            jnp.asarray(edl_bulk_v, dtype=float),
            jnp.asarray(float(edl_stern_c) if edl_stern_c is not None else 1.0, dtype=float),
            jnp.asarray(edl_rel_perm, dtype=float),
            jnp.asarray(edl_temp_k, dtype=float),
            jnp.asarray(c_scale, dtype=float),
            cell_flux_scale,
            phi_cell_scale,
            mass_diag,
        )
        th_traj, c_traj, phis, ohps, sigmas = run_ode(
            y0,
            jnp.asarray(dt0, dtype=float),
            times,
            (
                tuple(p_leaves),
                jnp.asarray(u_val, dtype=float),
                jnp.asarray(ph_val, dtype=float),
                jnp.asarray(resolved_t, dtype=float),
                edl_phys_ode,
            ),
        )
        full_covs = jax.vmap(self.model.full_coverages)(th_traj)
        surf_concs = jax.vmap(edl.reaction_plane_concentrations)(c_traj)

        def _eval_step(
            th_i: jax.Array,
            cs_i: jax.Array,
            ohp_i: jax.Array,
            sig_i: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            p_s = self._surface_pressures_from_conc(
                cs_i,
                base_pressures=base_press,
                map_bl_idx=map_bl_idx,
                map_gas_idx=map_gas_idx,
                c_refs=c_refs,
            )
            eff_p, _, _ = self._resolve_params_for_edl_state(
                electrode_potential_v=jnp.asarray(u_val, dtype=float),
                pH=jnp.asarray(ph_val, dtype=float),
                temperature=resolved_t,
                surface_conc=cs_i,
                phi_ohp=ohp_i,
                sigma_c_m2=sig_i,
                base_params=base_params,
                mu_vec=mu_vec,
                alpha_vec=alpha_vec,
                has_dipole=has_dipole,
            )
            r_i = self.model.net_rates_array(
                th_i, parameters=eff_p, temperature=resolved_t, gas_partial_pressures=p_s
            )
            return r_i, p_s

        rates_traj, p_surf_traj = jax.vmap(_eval_step)(th_traj, surf_concs, ohps, sigmas)
        currents = None
        if n_electrons is not None and hasattr(self.model, "_coerce_n_electrons_vector"):
            n_vec = self.model._coerce_n_electrons_vector(n_electrons)
            site_cm2 = float(self.site_density_mol_m2) * _AVOGADRO / 1.0e4
            currents = (
                -_ELEMENTARY_CHARGE_C * site_cm2 * jnp.sum(rates_traj * n_vec[None, :], axis=1)
            )
        local_ph_traj = (
            jax.vmap(edl.local_ph_from_surface_conc)(surf_concs)
            if edl.ph_species is not None
            else (
                jax.vmap(self._local_ph_from_surface_conc)(surf_concs)
                if self.ph_species is not None
                else None
            )
        )
        surf_indices = tuple(self.model.network.surface_indices)
        surf_names = tuple(self.model.network.species_names[i] for i in surf_indices)
        return CoupledEDLSolution(
            times=times,
            coverages=full_covs[:, jnp.asarray(surf_indices)],
            surface_species=surf_names,
            concentrations=c_traj,
            potentials_v=phis,
            grid=edl.grid_positions(),
            bl_species=tuple(edl.species),
            surface_concentrations=surf_concs,
            surface_partial_pressures=p_surf_traj,
            net_rates=rates_traj,
            reaction_labels=tuple(self.model.network.reaction_labels),
            phi_ohp_v=ohps,
            surface_charge_c_m2=sigmas,
            current_densities=currents,
            local_ph=local_ph_traj,
        )

    def coupled_polarization_sweep(
        self,
        potentials: Sequence[float] | jax.Array,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        ohmic_resistance_ohm_cm2: float = 0.0,
        potential_basis: Literal["applied", "interfacial"] = "interfacial",
        max_iterations: int = 120,
        tolerance: float = 1.0e-8,
    ) -> PNPPolarizationResult:
        """Warm-started continuation polarization sweep with GMPNP + Stern EDL."""
        if potential_basis not in {"applied", "interfacial"}:
            raise ValueError("potential_basis must be 'applied' or 'interfacial'")
        u_input = np.asarray(potentials, dtype=float)
        if u_input.ndim != 1 or u_input.size == 0:
            raise ValueError("potentials must be a non-empty 1D sequence")
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        resolved_ph = float(getattr(self.model, "pH", 7.0) if pH is None else pH)
        edl = self._effective_transport()
        site_cm2 = float(self.site_density_mol_m2) * _AVOGADRO / 1.0e4
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()

        p_bulk = self._surface_pressures_from_conc(
            jnp.asarray(edl.bulk_concentrations, dtype=float),
            base_pressures=jnp.asarray(self.model.gas_partial_pressures, dtype=float),
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        if hasattr(self.model, "polarization_sweep"):
            kin_res = self.model.polarization_sweep(
                u_input,
                n_electrons=n_electrons,
                site_density_per_cm2=site_cm2,
                pH=resolved_ph,
                temperature=resolved_t,
                gas_partial_pressures=p_bulk,
            )
            j_kin = jnp.asarray(kin_res.current_densities, dtype=float)
        else:
            j_kin = jnp.zeros((u_input.shape[0],), dtype=float)

        th_seed = initial_coverages
        c_seed = initial_concentrations
        u_int_vals: list[float] = []
        sols: list[CoupledEDLSteadySolution] = []
        guess_u = float(u_input[0])

        for u_pt in u_input:
            u_target = float(u_pt)
            if potential_basis == "applied" and ohmic_resistance_ohm_cm2 > 0.0:

                def _cur_a_m2(
                    u_surf: float,
                    ts: Any = th_seed,
                    cs: Any = c_seed,
                ) -> float:
                    s_try = self.solve_coupled_steady_state(
                        potential=u_surf,
                        pH=resolved_ph,
                        temperature=resolved_t,
                        initial_coverages=ts,
                        initial_concentrations=cs,
                        n_electrons=n_electrons,
                        max_iterations=max_iterations,
                        tolerance=tolerance,
                    )
                    assert s_try.current_density is not None
                    return float(s_try.current_density) * 1.0e4

                ir_sol = solve_ir_drop(
                    applied_potential_v=u_target,
                    uncompensated_resistance_ohm_m2=float(ohmic_resistance_ohm_cm2) * 1.0e-4,
                    total_current_density=_cur_a_m2,
                    initial_surface_potential_v=guess_u,
                )
                u_s = float(ir_sol.surface_potential_v)
            else:
                u_s = u_target

            sol = self.solve_coupled_steady_state(
                potential=u_s,
                pH=resolved_ph,
                temperature=resolved_t,
                initial_coverages=th_seed,
                initial_concentrations=c_seed,
                n_electrons=n_electrons,
                max_iterations=max_iterations,
                tolerance=tolerance,
            )
            sols.append(sol)
            u_int_vals.append(u_s)
            if sol.converged:
                th_seed = sol.adsorbate_coverages
                c_seed = sol.concentrations
                guess_u = u_s

        u_int_arr = jnp.asarray(u_int_vals, dtype=float)
        j_arr = jnp.asarray(
            [0.0 if s.current_density is None else s.current_density for s in sols],
            dtype=float,
        )
        u_app_arr = u_int_arr + j_arr * float(ohmic_resistance_ohm_cm2)
        display_u = u_app_arr if potential_basis == "applied" else u_int_arr

        surf_names = sols[0].surface_species
        rxn_labels = sols[0].reaction_labels
        cov_dict = {
            sp: jnp.asarray([float(s.coverages[i]) for s in sols], dtype=float)
            for i, sp in enumerate(surf_names)
        }
        rates_dict = {
            lbl: jnp.asarray([float(s.net_rates[i]) for s in sols], dtype=float)
            for i, lbl in enumerate(rxn_labels)
        }
        surf_concs_dict = {
            sp: jnp.asarray([float(s.surface_concentrations[i]) for s in sols], dtype=float)
            for i, sp in enumerate(edl.species)
        }
        surf_act_dict = {
            sp: jnp.asarray([float(s.surface_activities[i]) for s in sols], dtype=float)
            for i, sp in enumerate(edl.species)
        }

        n_vec = np.asarray(self.model._coerce_n_electrons_vector(n_electrons), dtype=float)
        prod_np = np.asarray(prod_flux, dtype=float)
        limits: dict[str, float] = {}
        for b_idx in map_bl_idx:
            b_name = edl.species[b_idx]
            diff = float(edl.diffusivities[b_idx])
            c_b = float(edl.bulk_concentrations[b_idx])
            res = edl.thickness / diff
            if edl.bulk_mass_transfer_coefficients is not None:
                km = float(edl.bulk_mass_transfer_coefficients[b_idx])
                res += 1.0 / km if km > 0.0 else float("inf")
            flux_lim = c_b / res
            if self.surface_supply_conductances is not None and self.surface_supply_concentrations:
                flux_lim += float(self.surface_supply_conductances[b_idx]) * float(
                    self.surface_supply_concentrations[b_idx]
                )
            best_r = int(np.argmax(np.abs(prod_np[b_idx, :])))
            nu_abs = abs(float(prod_np[b_idx, best_r])) / max(
                float(self.site_density_mol_m2), 1e-30
            )
            n_eff = abs(float(n_vec[best_r])) / nu_abs if nu_abs > 0.0 else 0.0
            sign = -1.0 if float(n_vec[best_r]) < 0.0 else 1.0
            limits[b_name] = -sign * 1.0e-4 * FARADAY * n_eff * flux_lim

        return PNPPolarizationResult(
            potentials=display_u,
            applied_potentials=u_app_arr,
            interfacial_potentials=u_int_arr,
            current_densities=j_arr,
            kinetic_current_densities=j_kin,
            limiting_current_densities=limits,
            rates_per_step=rates_dict,
            coverages=cov_dict,
            surface_concentrations=surf_concs_dict,
            surface_activities=surf_act_dict,
            concentrations=jnp.stack([s.concentrations for s in sols], axis=0),
            electrolyte_potentials_v=jnp.stack([s.potentials_v for s in sols], axis=0),
            phi_ohp_v=jnp.asarray([s.phi_ohp_v for s in sols], dtype=float),
            surface_charge_c_m2=jnp.asarray([s.surface_charge_c_m2 for s in sols], dtype=float),
            stern_electric_field_v_m=jnp.asarray(
                [s.stern_electric_field_v_m for s in sols], dtype=float
            ),
            steric_fraction_surface=jnp.asarray(
                [s.steric_fraction_surface for s in sols], dtype=float
            ),
            grid=edl.grid_positions(),
            converged=jnp.asarray([s.converged for s in sols], dtype=bool),
            temperature=resolved_t,
            pH=resolved_ph,
            local_ph=(
                None
                if self.ph_species is None
                else jnp.asarray([float(s.local_ph or resolved_ph) for s in sols], dtype=float)
            ),
            ohmic_resistance_ohm_cm2=float(ohmic_resistance_ohm_cm2),
            potential_basis=potential_basis,
        )


@dataclass(frozen=True)
class EDLBoundaryLayerComponent:
    """``PhysicsComponent`` adapter for a 1D GMPNP + Stern :class:`PoissonNernstPlanckModel`."""

    edl_model: PoissonNernstPlanckModel
    surface_fluxes: tuple[float, ...] | None = None
    flux_evaluator: (
        Callable[[jax.Array, jax.Array, RuntimeParameters, RuntimeControls], jax.Array] | None
    ) = None
    owner: str = "boundary_layer"
    state_name: str = "concentrations_mol_m3"
    state_input_scope: str = "local"
    local_slice_start: int = 0
    potential_control_name: str = "potential"
    external_potential_index: int | None = None

    def _local_concentrations(self, global_or_local_state: jax.Array) -> jax.Array:
        size = self.edl_model.n_points * self.edl_model.n_species
        local = (
            global_or_local_state
            if self.state_input_scope == "local"
            else global_or_local_state[self.local_slice_start : self.local_slice_start + size]
        )
        return jnp.reshape(local, (self.edl_model.n_points, self.edl_model.n_species))

    def _resolve_electrode_potential(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None,
    ) -> jax.Array:
        if self.external_potential_index is not None and self.state_input_scope == "global":
            return jnp.asarray(global_state[self.external_potential_index], dtype=float)
        if controls is not None and self.potential_control_name in controls.protocols:
            return jnp.asarray(controls.value(self.potential_control_name, time), dtype=float)
        return jnp.asarray(
            parameters.get("potential_v", self.edl_model.electrode_potential_v),
            dtype=float,
        )

    def _solve_instantaneous_edl(
        self,
        conc: jax.Array,
        electrode_potential_v: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        fv = self.edl_model.resolved_grid()
        return _solve_poisson_for_concentrations(
            conc,
            widths=fv.widths,
            center_distances=fv.center_distances,
            charges=jnp.asarray(self.edl_model.charges, dtype=float),
            electrode_potential_v=electrode_potential_v,
            pzc_potential_v=float(self.edl_model.pzc_potential_v),
            bulk_potential_v=float(self.edl_model.bulk_potential_v),
            stern_capacitance_f_m2=self.edl_model.stern_capacitance_f_m2,
            relative_permittivity=float(self.edl_model.relative_permittivity),
            temperature_k=float(self.edl_model.temperature_k),
            booth_dielectric=bool(self.edl_model.booth_dielectric),
        )

    def local_ph_from_conc(self, conc_or_rp: jax.Array) -> jax.Array | None:
        if conc_or_rp.ndim == 2:
            rp_c = self.edl_model.reaction_plane_concentrations(conc_or_rp)
        else:
            rp_c = conc_or_rp
        return self.edl_model.local_ph_from_surface_conc(rp_c)

    def phi_ohp_from_state(
        self,
        conc: jax.Array,
        electrode_potential_v: jax.Array,
    ) -> jax.Array:
        _, phi_ohp, _ = self._solve_instantaneous_edl(conc, electrode_potential_v)
        return phi_ohp

    def state_spec(self) -> StateSpec:
        return StateSpec(
            name=self.state_name,
            shape=(self.edl_model.n_points, self.edl_model.n_species),
            unit="mol/m3",
            owner=self.owner,
            constraints={"minimum": 0.0},
        )

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array:
        del problem, context
        return self.edl_model.initial_concentrations()

    def _resolve_fluxes(
        self,
        time: jax.Array,
        state_or_conc: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        if self.flux_evaluator is not None:
            return jnp.asarray(
                self.flux_evaluator(time, state_or_conc, parameters, controls), dtype=float
            )
        if "surface_fluxes" in controls.protocols:
            return jnp.asarray(controls.value("surface_fluxes", time), dtype=float)
        if self.surface_fluxes is not None:
            default = jnp.asarray(self.surface_fluxes, dtype=float)
        else:
            default = jnp.zeros((self.edl_model.n_species,), dtype=float)
        return jnp.asarray(parameters.get("surface_fluxes", default), dtype=float)

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        conc = self._local_concentrations(global_state)
        u_m = self._resolve_electrode_potential(time, global_state, parameters, controls)
        phi, _, _ = self._solve_instantaneous_edl(conc, u_m)
        flux_in = conc if self.state_input_scope == "local" else global_state
        fluxes = self._resolve_fluxes(time, flux_in, parameters, controls)
        widths, cdists, diffs, charges, v_mol, bulk_c, bulk_km, sup_k, sup_c = (
            self.edl_model._packed_arrays()
        )
        c_bal, _, _, _, _ = _compute_gmpnp_residuals(
            conc,
            phi,
            widths=widths,
            center_distances=cdists,
            diffusivities=diffs,
            charges=charges,
            v_steric_m3_mol=v_mol,
            surface_fluxes=fluxes,
            bulk_concentrations=bulk_c,
            bulk_mass_transfer_coefficients=bulk_km,
            surface_supply_conductances=sup_k,
            surface_supply_concentrations=sup_c,
            reaction_source=self.edl_model._effective_reaction_source(),
            electrode_potential_v=u_m,
            pzc_potential_v=float(self.edl_model.pzc_potential_v),
            bulk_potential_v=float(self.edl_model.bulk_potential_v),
            stern_capacitance_f_m2=self.edl_model.stern_capacitance_f_m2,
            relative_permittivity=float(self.edl_model.relative_permittivity),
            temperature_k=float(self.edl_model.temperature_k),
            booth_dielectric=bool(self.edl_model.booth_dielectric),
        )
        return jnp.asarray(c_bal / widths[:, None], dtype=float)

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls | None = None,
    ) -> Mapping[str, jax.Array]:
        conc = self._local_concentrations(global_state)
        u_m = self._resolve_electrode_potential(time, global_state, parameters, controls)
        _, phi_ohp, sigma_c = self._solve_instantaneous_edl(conc, u_m)
        rp_conc = self.edl_model.reaction_plane_concentrations(conc)
        phi_s0 = jnp.minimum(
            jnp.sum(rp_conc * self.edl_model.steric_volumes_m3_per_mol()),
            1.0 - 1.0e-12,
        )
        obs: dict[str, jax.Array] = {
            "phi_ohp_v": phi_ohp,
            "surface_charge_c_m2": sigma_c,
            "steric_fraction_surface": phi_s0,
        }
        for idx, sp_name in enumerate(self.edl_model.species):
            obs[f"surface_{sp_name}_mol_m3"] = rp_conc[idx]
            obs[f"bulk_{sp_name}_mol_m3"] = conc[-1, idx]
        local_ph = self.local_ph_from_conc(rp_conc)
        if local_ph is not None:
            obs["local_ph"] = local_ph
        return obs

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]:
        conc = self._local_concentrations(global_state)
        return {
            "min_concentration": jnp.min(conc),
            "finite": jnp.asarray(jnp.all(jnp.isfinite(conc)), dtype=float),
        }
