"""End-to-end differentiable Fe-N-C CO2RR polarization calibration model.

Purpose-built reduced model for the Wang et al. (2023) Fe-poN-C/Fe H-cell
benchmark (DOI: 10.1038/s41467-023-40667-2).
It couples

* the 4-step single-site mechanism (CO2 adsorption electron-transfer
  rate-controlling step, COOH* -> CO, HER Volmer rate-controlling step,
  Heyrovsky step) with all four steps treated as PCET (1 electron + 1
  proton-equivalent per turnover, consistent with the OH- production
  bookkeeping of the boundary-layer flux weights),
* a 1D Nernst-Planck carbonate-buffer boundary layer (interfacial pH and CO2
  depletion resolved self-consistently with ``couple_ph_to_kinetics``
  semantics),
* an area-specific uncompensated resistance solved *jointly* with the steady
  state: the extended fixed point is taken in
  ``(coverages, concentrations, U_interface)`` space,
* reference-centred effective activation free energies ``DG_ddag(U_ref)``
  with the elementary-step symmetry factors fixed at ``beta = 0.5``
  (optionally freed for the collinearity diagnostics).

Everything is expressed through explicit traced arrays so MAP gradients,
Laplace Hessians and Fisher information come from the framework's own
automatic differentiation.  The steady state is solved with a damped
pseudo-transient Newton loop (tolerance 1e-11 by default); gradients are
computed exactly by the implicit function theorem through ``jax.custom_vjp``
(the continuation warm start across potentials is detached with
``stop_gradient``, so each potential is an independent fixed point for the
backward pass).

The lean residual reproduces the framework's ``CoupledBoundaryLayerModel`` +
``ElectrochemicalMicrokineticModel`` rate machinery (same Arrhenius/BV
barrier composition, same carbonate buffer source, same FVM discretisation
via :func:`hetkin.electrochem.boundary_layer._compute_boundary_layer_source_terms`);
parity is asserted in ``tests/unit/test_fenc_calibration_model.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from dataclasses import dataclass
import math
import multiprocessing as mp
import os
from typing import Any, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares, minimize  # type: ignore[import-untyped]

from hetkin.core import Reaction, Species, SpeciesRole
from hetkin.core.thermo import arrhenius_rate_constants, reverse_arrhenius_rate_constants
from hetkin.core.units import (
    AVOGADRO_PER_MOL,
    ELEMENTARY_CHARGE_C,
    FARADAY,
    GAS_CONSTANT_J,
    K_B_EV,
    PLANCK_EV_S,
)
from hetkin.electrochem import ElectrochemicalMicrokineticModel
from hetkin.electrochem.boundary_layer import _compute_boundary_layer_source_terms
from hetkin.electrochem.microenvironment import make_aqueous_carbonate_source
from hetkin.meanfield._log_ratio_solver import equilibrated_linear_solve

REACTION_LABELS = ("CO2_ads_rds", "CO2_to_CO", "HER_rds", "HER_heyrovsky")

#: Boundary-layer species ordering (must match the carbonate source aliases).
BL_SPECIES = ("CO2", "CO", "OH-", "HCO3-", "CO3^2-", "H+")

#: Diffusivities (m^2/s), same values as the legacy validator.
BL_DIFFUSIVITIES = (1.91e-9, 2.23e-9, 5.273e-9, 1.185e-9, 0.923e-9, 9.311e-9)

#: Charge numbers for the boundary-layer species.
BL_CHARGES = (0.0, 0.0, -1.0, -1.0, -2.0, 1.0)

PKA1 = 14.0 - math.log10(4.44e7)  # Gupta carbonate pKa1
PKA2 = 14.0 - math.log10(4.66e3)  # Gupta carbonate pKa2
PKW = 14.0

C_CO2_BULK_MOL_M3 = 33.44
C_HCO3_MOL_M3 = 500.0

ACT_REF_CO2 = 33.44
ACT_REF_CO = 0.98

_NewtonCarry: TypeAlias = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
_VjpResiduals: TypeAlias = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]


def _adjoint_solve(jacobian_t: jax.Array, cotangent: jax.Array) -> jax.Array:
    """Adjoint solve of the implicit-function rule with the package's linear solve.

    Rows and columns are equilibrated, the system is solved by LU, and a truncated
    singular value decomposition is used only when the equilibrated condition number
    exceeds 1e11; no diagonal term is added, as the main text states for the implicit
    linear solve.  The coupled system is stiff (condition number of order 1e13 in the
    unscaled coordinates), which is why the equilibrated form is used.
    """
    active = jnp.ones(jacobian_t.shape[0], dtype=bool)
    lam, _cond = equilibrated_linear_solve(jacobian_t, cotangent, active, phase="adjoint")
    return lam


def equilibrium_khco3_bulk() -> tuple[float, np.ndarray, float]:
    """Bulk equilibrium (mol/m^3) for CO2-saturated 0.5 M KHCO3 (legacy convention)."""
    c_co2_m = 0.03344
    c_hco3_m = 0.50
    k1 = 10.0 ** (-PKA1)
    k2 = 10.0 ** (-PKA2)
    c_h_m = (k1 * c_co2_m) / c_hco3_m
    c_oh_m = 1.0e-14 / c_h_m
    c_co3_m = (k2 * c_hco3_m) / c_h_m
    bulk_ph = -math.log10(c_h_m)
    bulk_c = np.array(
        [
            c_co2_m * 1000.0,
            0.0,
            c_oh_m * 1000.0,
            c_hco3_m * 1000.0,
            c_co3_m * 1000.0,
            c_h_m * 1000.0,
        ],
        dtype=float,
    )
    return bulk_ph, bulk_c, PKW


@dataclass(frozen=True)
class FencConfig:
    """Fixed (non-fitted) model configuration."""

    temperature_k: float = 298.15
    n_points: int = 14
    site_density_mol_m2: float = 1.0e-4
    resistance_ohm_m2: float = 7.35e-4  # 7.35 Ohm cm^2 (Wang Fig. 3 caption Rs, A_geo)
    ea_followup_ev: float = 0.15  # DG_ddag(U_ref) of the fast follow-up steps
    beta_followup: float = 0.5
    u_ref_rhe: float = -0.45
    newton_max_iterations: int = 150
    newton_tolerance: float = 1.0e-11
    smooth_barrier_floor: bool = True
    barrier_floor_tau_ev: float = 1.0e-3

    def ea0_from_dg_ref(
        self,
        dg_co: float,
        dg_h2: float,
        beta_co: float = 0.5,
        beta_h2: float = 0.5,
    ) -> np.ndarray:
        """Zero-potential barriers from reference-centred effective barriers.

        ``DG_ddag(U_ref_RHE, pH_bulk)`` is the effective barrier at the
        reference point; with the PCET convention the BV shift is
        ``beta * (U_SHE + kTln10*pH_s)``, so ``ea0 = DG_ddag - beta*U_ref_RHE``.
        """
        return np.array(
            [
                dg_co - beta_co * self.u_ref_rhe,
                self.ea_followup_ev - self.beta_followup * self.u_ref_rhe,
                dg_h2 - beta_h2 * self.u_ref_rhe,
                self.ea_followup_ev - self.beta_followup * self.u_ref_rhe,
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class FencModel:
    """Bundle of jitted callables and metadata for the Fe-N-C calibration model.

    Core callables take ``(ea0, beta, dx, ...)`` where ``ea0`` are the
    zero-potential-referenced barriers (eV, shape ``(4,)``) and ``beta`` the
    symmetry factors (shape ``(4,)``); calibration scripts map their free
    parameter vectors onto these.
    """

    config: FencConfig
    reaction_labels: tuple[str, ...]
    bulk_ph: float
    bulk_concentrations: np.ndarray
    kt_ln10_ev: float
    pkw: float
    site_per_cm2: float
    u_ref_she_v: float
    potentials_she: np.ndarray
    residual: Callable[..., jax.Array]
    state_rates: Callable[..., tuple[jax.Array, jax.Array, jax.Array]]
    newton_solve: Callable[..., tuple[jax.Array, jax.Array, jax.Array]]
    robust_solve: Callable[..., tuple[jax.Array, jax.Array, jax.Array]]
    solve_potential: Callable[..., jax.Array]
    solve_scan: Callable[..., jax.Array]
    solve_scan_warm: Callable[..., jax.Array]
    solve_scan_fast: Callable[..., jax.Array]
    solve_vmap_fast: Callable[..., jax.Array]
    solve_vmap: Callable[..., jax.Array]
    observables: Callable[..., dict[str, jax.Array]]
    z_init_bulk: np.ndarray
    n_state: int
    n_reactions: int = len(REACTION_LABELS)

    def dx_from_thickness(self, thickness_um: float | jax.Array) -> jax.Array:
        return jnp.asarray(thickness_um, dtype=float) * 1.0e-6 / (self.config.n_points - 1)


def build_fenc_model(
    potentials_rhe: list[float] | np.ndarray,
    config: FencConfig | None = None,
    carbonate_forward_rate_overrides: dict[str, float] | None = None,
) -> FencModel:
    """Build the differentiable model bundle for the given applied potentials.

    ``carbonate_forward_rate_overrides`` (keys ``"co2_hydration"``,
    ``"hco3_acid"``, ``"water_dissociation"``, ``"co2_hydroxylation"``,
    ``"hco3_base"``) replaces homogeneous forward-rate constants while keeping
    every equilibrium constant fixed (CatINT-pair ablations).
    """
    cfg = config or FencConfig()
    temp_k = float(cfg.temperature_k)
    k_tst = (K_B_EV * temp_k) / PLANCK_EV_S
    kt_ln10 = math.log(10.0) * K_B_EV * temp_k
    bulk_ph, bulk_c, pkw = equilibrium_khco3_bulk()

    # ------------------------------------------------------------------
    # Surface microkinetic model (framework object; provides the network).
    # ------------------------------------------------------------------
    u_ref_she = cfg.u_ref_rhe - kt_ln10 * bulk_ph
    ea0_default = cfg.ea0_from_dg_ref(0.85, 0.85)
    species = (
        Species("CO2", SpeciesRole.GAS),
        Species("CO", SpeciesRole.GAS),
        Species("H2", SpeciesRole.GAS),
        Species("H2O", SpeciesRole.GAS),
        Species("*", SpeciesRole.SITE),
        Species("COOH*", SpeciesRole.SURFACE),
        Species("H*", SpeciesRole.SURFACE),
    )
    reactions = (
        Reaction(
            label="CO2_ads_rds",
            reactants=("CO2", "*"),
            products=("COOH*",),
            activation_energy=float(ea0_default[0]),
            pre_exponential=k_tst,
            reversible=False,
            electrons_transferred=1,
            symmetry_factor=0.5,
        ),
        Reaction(
            label="CO2_to_CO",
            reactants=("COOH*",),
            products=("CO", "*"),
            activation_energy=float(ea0_default[1]),
            pre_exponential=k_tst,
            reversible=False,
            electrons_transferred=1,
            symmetry_factor=cfg.beta_followup,
        ),
        Reaction(
            label="HER_rds",
            reactants=("H2O", "*"),
            products=("H*",),
            activation_energy=float(ea0_default[2]),
            pre_exponential=k_tst,
            reversible=False,
            electrons_transferred=1,
            symmetry_factor=0.5,
        ),
        Reaction(
            label="HER_heyrovsky",
            reactants=("H*",),
            products=("H2", "*"),
            activation_energy=float(ea0_default[3]),
            pre_exponential=k_tst,
            reversible=False,
            electrons_transferred=1,
            symmetry_factor=cfg.beta_followup,
        ),
    )
    emkm = ElectrochemicalMicrokineticModel(
        potential=float(u_ref_she),
        pH=bulk_ph,
        species={s.name: s for s in species},
        reactions=reactions,
        temperature=temp_k,
        pressure_bar=1.0,
        gas_partial_pressures={"CO2": 1.0, "CO": 1.0e-8, "H2": 1.0e-8, "H2O": 1.0},
    )
    network = emkm.network
    template = dataclasses.replace(
        emkm._build_legacy_parameters(),
        species_energies=jnp.zeros((network.n_species,), dtype=float),
        reverse_activation_energy=None,  # post_init -> NaN array (irreversible)
        electrochem_energy_shift=None,  # post_init -> zeros; BV shift added by us
    )

    n_rxn = len(reactions)
    n_sp = network.n_species
    ads_idx = jnp.asarray(emkm.adsorbate_indices, dtype=jnp.int32)
    gas_idx = jnp.asarray(network.gas_indices, dtype=jnp.int32)
    site_idx = int(emkm.site_index)
    stoich_ads = np.asarray(network.stoichiometric_matrix, dtype=float)[
        np.asarray(emkm.adsorbate_indices, dtype=int), :
    ]

    # ------------------------------------------------------------------
    # Boundary-layer host arrays.
    # ------------------------------------------------------------------
    gamma = float(cfg.site_density_mol_m2)
    prod_flux = np.zeros((len(BL_SPECIES), n_rxn), dtype=float)
    co2_row = BL_SPECIES.index("CO2")
    co_row = BL_SPECIES.index("CO")
    oh_row = BL_SPECIES.index("OH-")
    prod_flux[co2_row, 0] = -gamma  # CO2 consumed by the adsorption RDS
    prod_flux[co_row, 1] = gamma  # CO produced by the follow-up step
    prod_flux[oh_row, :] = gamma  # one OH- per transferred electron (PCET bookkeeping)
    ref_map = np.array([ACT_REF_CO2, ACT_REF_CO], dtype=float)
    map_bl = np.array([co2_row, co_row], dtype=int)
    # gas pressure vector order = network gas order (CO2, CO, H2, H2O)
    map_gas = np.array([0, 1], dtype=int)
    base_press = np.array([1.0, 1.0e-8, 1.0e-8, 1.0], dtype=float)
    diffs = np.asarray(BL_DIFFUSIVITIES, dtype=float)
    charges = np.asarray(BL_CHARGES, dtype=float)
    mig = charges * diffs * FARADAY / (GAS_CONSTANT_J * temp_k)
    c_scale = np.maximum(bulk_c, 1.0)
    rxn_src = make_aqueous_carbonate_source(
        BL_SPECIES,
        temperature_k=temp_k,
        pka1=PKA1,
        pka2=PKA2,
        pkw=PKW,
        forward_rate_overrides=carbonate_forward_rate_overrides,
    )

    n_pts = int(cfg.n_points)
    n_c = len(BL_SPECIES)
    n_state = 2 + n_pts * n_c + 1
    # Near-empty initial coverages: the fast follow-up steps (k ~ 1e9 s^-1) pin
    # the quasi-steady intermediates far below the naive uniform guess, and a
    # large initial guess makes the surface ODE stiff enough to break the
    # damped Newton path.
    z_init_bulk = np.concatenate(
        [
            np.full((2,), 1.0e-10, dtype=float),
            np.tile(bulk_c, n_pts),
            np.array([float(u_ref_she)], dtype=float),
        ]
    )
    site_cm2 = gamma * AVOGADRO_PER_MOL / 1.0e4  # sites per cm^2
    site_m2 = gamma * AVOGADRO_PER_MOL
    q_site_cm2_ma = ELEMENTARY_CHARGE_C * site_cm2 * 1.0e3  # mA/cm^2 per TOF
    q_site_m2 = ELEMENTARY_CHARGE_C * site_m2  # A/m^2 per TOF
    r_u = float(cfg.resistance_ohm_m2)
    tol = float(cfg.newton_tolerance)
    max_iter = int(cfg.newton_max_iterations)
    tiny = float(jnp.finfo(jnp.float64).tiny)
    ref_map_j = jnp.asarray(ref_map, dtype=float)
    map_bl_j = jnp.asarray(map_bl, dtype=jnp.int32)
    map_gas_j = jnp.asarray(map_gas, dtype=jnp.int32)
    prod_flux_j = jnp.asarray(prod_flux, dtype=float)
    stoich_ads_j = jnp.asarray(stoich_ads, dtype=float)
    bulk_j = jnp.asarray(bulk_c, dtype=float)
    c_scale_j = jnp.asarray(c_scale, dtype=float)
    base_press_j = jnp.asarray(base_press, dtype=float)
    diffs_j = jnp.asarray(diffs, dtype=float)
    mig_j = jnp.asarray(mig, dtype=float)

    # ------------------------------------------------------------------
    # Shared rate evaluation (explicit arrays; framework rate machinery).
    # ------------------------------------------------------------------
    def _rates_and_ph(
        z: jax.Array, ea0: jax.Array, beta: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        th = z[:2]
        conc = jnp.reshape(z[2 : 2 + n_pts * n_c], (n_pts, n_c))
        u_true = z[-1]
        th_p = jnp.clip(th, 0.0, 1.0)
        total = jnp.sum(th_p)
        scale = jnp.minimum(1.0, (1.0 - tiny) / jnp.maximum(total, tiny))
        th_p = jnp.where(total > 1.0 - tiny, th_p * scale, th_p)
        full = jnp.zeros((n_sp,), dtype=float)
        full = full.at[ads_idx].set(th_p)
        p_surf = base_press_j.at[map_gas_j].set(jnp.maximum(conc[0, map_bl_j], 0.0) / ref_map_j)
        full = full.at[gas_idx].set(jnp.maximum(p_surf, tiny))
        full = full.at[site_idx].set(jnp.maximum(1.0 - jnp.sum(th_p), tiny))
        c_oh = jnp.maximum(conc[0, oh_row], tiny)
        ph_s = pkw + jnp.log10(c_oh / 1000.0)
        dg = u_true + kt_ln10 * ph_s
        raw_ea = ea0 + beta * dg
        if cfg.smooth_barrier_floor and float(cfg.barrier_floor_tau_ev) > 0.0:
            tau_e = float(cfg.barrier_floor_tau_ev)
            ea_eff = tau_e * jnp.logaddexp(0.0, raw_ea / tau_e)
        else:
            ea_eff = jnp.maximum(raw_ea, 0.0)
        params = dataclasses.replace(template, base_activation_energy=ea_eff)
        k_f = arrhenius_rate_constants(network, params, temperature=temp_k, coverages=full)
        k_r = reverse_arrhenius_rate_constants(network, params, temperature=temp_k, coverages=full)
        log_a = jnp.log(jnp.maximum(full, tiny))
        act_r = jnp.exp(network.reactant_matrix.T @ log_a)
        act_p = jnp.exp(network.product_matrix.T @ log_a)
        rates = k_f * act_r - k_r * act_p
        return rates, ph_s, conc

    def residual(
        z: jax.Array, ea0: jax.Array, beta: jax.Array, dx: jax.Array, u_a: jax.Array
    ) -> jax.Array:
        rates, _ph_s, conc = _rates_and_ph(z, ea0, beta)
        u_true = z[-1]
        r_surf = stoich_ads_j @ rates
        flux = -(prod_flux_j @ rates)
        r_conc = _compute_boundary_layer_source_terms(
            conc,
            dx=dx,
            diffusivities=diffs_j,
            migration_coeff=mig_j,
            potential_gradient=0.0,
            surface_fluxes=flux,
            bulk_concentrations=bulk_j,
            reaction_source=rxn_src,
        )
        r_conc = r_conc.at[-1].set(conc[-1] - bulk_j)
        j_tot = q_site_m2 * jnp.sum(rates)
        r_ir = u_true - u_a - r_u * j_tot
        return jnp.concatenate(
            [r_surf, jnp.reshape(r_conc / c_scale_j, (-1,)), jnp.reshape(r_ir, (1,))]
        )

    # ------------------------------------------------------------------
    # Damped pseudo-transient Newton solve (forward only).
    # ------------------------------------------------------------------
    def _project(z: jax.Array) -> jax.Array:
        th = jnp.clip(z[:2], 0.0, 1.0)
        conc = jnp.maximum(jnp.reshape(z[2 : 2 + n_pts * n_c], (n_pts, n_c)), 0.0)
        conc = conc.at[-1].set(bulk_j)
        return jnp.concatenate([th, jnp.reshape(conc, (-1,)), jnp.reshape(z[-1], (1,))])

    def newton_solve(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        u_a: jax.Array,
        z_init: jax.Array,
        max_iterations: int = max_iter,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        z0 = _project(z_init)
        f0 = residual(z0, ea0, beta, dx, u_a)
        norm0 = jnp.linalg.norm(f0)
        dt0 = jnp.asarray(1.0e8, dtype=float)
        eye = jnp.eye(n_state, dtype=float)
        alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.004), dtype=float)

        def cond(carry: _NewtonCarry) -> jax.Array:
            it, _z, _f, norm, _dt, conv = carry
            return (it < max_iterations) & (~conv)

        def body(carry: _NewtonCarry) -> _NewtonCarry:
            it, z_cur, f_cur, norm_cur, dt_cur, _conv = carry
            jac = jax.jacfwd(lambda zz: residual(zz, ea0, beta, dx, u_a))(z_cur)
            step = jnp.linalg.solve(eye / dt_cur - jac, f_cur)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
            step = step.at[-1].set(jnp.clip(step[-1], -0.06, 0.06))
            th_cur = z_cur[:2]
            conc_cur = jnp.reshape(z_cur[2 : 2 + n_pts * n_c], (n_pts, n_c))
            dth = step[:2]
            dc = jnp.reshape(step[2 : 2 + n_pts * n_c], (n_pts, n_c))
            neg_th = (dth < -1.0e-18) & (th_cur > 1.0e-14)
            neg_c = (dc < -1.0e-18) & (conc_cur > 1.0e-14)
            ratios_th = jnp.where(neg_th, -0.85 * th_cur / jnp.where(neg_th, dth, -1.0), jnp.inf)
            ratios_c = jnp.where(neg_c, -0.85 * conc_cur / jnp.where(neg_c, dc, -1.0), jnp.inf)
            alpha_pos = jnp.clip(
                jnp.min(jnp.concatenate([ratios_th, jnp.reshape(ratios_c, (-1,))])),
                1.0e-5,
                0.98,
            )
            cand = jnp.concatenate([alphas, jnp.asarray([alpha_pos, 0.5 * alpha_pos], dtype=float)])

            def try_alpha(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                zc = _project(z_cur + alpha * step)
                fc_ = residual(zc, ea0, beta, dx, u_a)
                nc = jnp.linalg.norm(fc_)
                ok = jnp.isfinite(nc) & jnp.all(jnp.isfinite(zc))
                return jnp.where(ok, nc, jnp.inf), zc, fc_

            ncs, zcs, fcs = jax.vmap(try_alpha)(cand)
            best = jnp.argmin(ncs)
            n_new, z_new, f_new = ncs[best], zcs[best], fcs[best]
            improved = n_new < norm_cur
            z_out = jnp.where(improved, z_new, z_cur)
            f_out = jnp.where(improved, f_new, f_cur)
            n_out = jnp.where(improved, n_new, norm_cur)
            ratio = norm_cur / jnp.maximum(n_out, 1.0e-30)
            dt_new = jnp.where(
                improved,
                jnp.clip(dt_cur * jnp.clip(ratio, 2.0, 20.0), 1.0e-8, 1.0e14),
                jnp.maximum(jnp.minimum(dt_cur * 0.1, 1.0 / jnp.maximum(norm_cur, 1.0)), 1.0e-14),
            )
            # Full convergence at the requested tolerance, or an accepted
            # stall: past the sharp quadratic phase the floating-point floor
            # of the mixed-unit residual sits near 1e-11, and burning the
            # remaining iterations on a stalled sequence is pure waste.
            conv_full = (n_out <= tol) & jnp.all(jnp.isfinite(z_out))
            conv_stall = (
                (it + 1 >= 4)
                & (n_out > tol)
                & (n_out <= 1.0e-9)
                & (n_out >= 0.5 * norm_cur)
                & jnp.all(jnp.isfinite(z_out))
            )
            return it + 1, z_out, f_out, n_out, dt_new, conv_full | conv_stall

        it0 = jnp.asarray(0, dtype=jnp.int32)
        conv0 = (norm0 <= tol) & jnp.all(jnp.isfinite(z0))
        _, z_sol, _f, n_sol, _dt, conv_sol = jax.lax.while_loop(
            cond, body, (it0, z0, f0, norm0, dt0, conv0)
        )
        return z_sol, n_sol, conv_sol

    newton_jit = jax.jit(newton_solve)
    newton_short = jax.jit(lambda a, b, x, u, z: newton_solve(a, b, x, u, z, 96))

    # ------------------------------------------------------------------
    # Pseudo-transient ODE warmup fallback (same recipe as the framework's
    # CoupledBoundaryLayerModel.solve_coupled_steady_state: Kvaerno5 on the
    # true transient dynamics for ~3 diffusion times, then Newton again).
    # ------------------------------------------------------------------
    from diffrax import (
        Kvaerno5 as _Kvaerno5,
        ODETerm as _ODETerm,
        PIDController as _PIDController,
        SaveAt as _SaveAt,
        diffeqsolve as _diffeqsolve,
    )

    d_min = float(np.min(diffs))

    def ode_warmup(
        ea0: jax.Array, beta: jax.Array, dx: jax.Array, u_a: jax.Array, z_init: jax.Array
    ) -> jax.Array:
        def rhs(_t: Any, z: jax.Array, _args: Any) -> jax.Array:
            rates, _ph_s, conc = _rates_and_ph(z, ea0, beta)
            r_surf = stoich_ads_j @ rates
            flux = -(prod_flux_j @ rates)
            r_conc = _compute_boundary_layer_source_terms(
                conc,
                dx=dx,
                diffusivities=diffs_j,
                migration_coeff=mig_j,
                potential_gradient=0.0,
                surface_fluxes=flux,
                bulk_concentrations=bulk_j,
                reaction_source=rxn_src,
            )
            j_tot = q_site_m2 * jnp.sum(rates)
            du = -(z[-1] - u_a - r_u * j_tot)
            return jnp.concatenate([r_surf, jnp.reshape(r_conc, (-1,)), jnp.reshape(du, (1,))])

        t_final = 3.0 * (n_pts * dx) ** 2 / d_min
        sol = _diffeqsolve(
            _ODETerm(rhs),
            solver=_Kvaerno5(),
            t0=0.0,
            t1=t_final,
            dt0=jnp.minimum(2.7e-3, t_final),
            y0=z_init,
            stepsize_controller=_PIDController(rtol=1.0e-6, atol=1.0e-9),
            max_steps=200_000,
            saveat=_SaveAt(ts=jnp.asarray([t_final])),
        )
        return cast(jax.Array, sol.ys[-1])

    def robust_solve(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        u_a: jax.Array,
        z_init: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Newton; on stall, pseudo-transient warmup, then Newton again."""
        z1, n1, c1 = newton_short(ea0, beta, dx, u_a, z_init)

        def _fallback() -> tuple[jax.Array, jax.Array, jax.Array]:
            z_seed = jnp.where(jnp.all(jnp.isfinite(z1)), z1, z_init)
            z_warm = ode_warmup(ea0, beta, dx, u_a, z_seed)
            z2, n2, c2 = newton_jit(ea0, beta, dx, u_a, z_warm)
            n1_finite = jnp.all(jnp.isfinite(z1)) & jnp.isfinite(n1)
            use_z2 = jnp.all(jnp.isfinite(z2)) & jnp.isfinite(n2) & ((~n1_finite) | (n2 < n1))
            z_pick = jnp.where(use_z2, z2, z1)
            n_pick = jnp.where(use_z2, n2, n1)
            c_pick = jnp.where(use_z2, c2 | (n2 <= tol), c1)

            def _bulk_retry() -> tuple[jax.Array, jax.Array, jax.Array]:
                z_bwarm = ode_warmup(ea0, beta, dx, u_a, jnp.asarray(z_init_bulk, dtype=float))
                z3, n3, c3 = newton_jit(ea0, beta, dx, u_a, z_bwarm)
                pick_finite = jnp.all(jnp.isfinite(z_pick)) & jnp.isfinite(n_pick)
                use_z3 = (
                    jnp.all(jnp.isfinite(z3)) & jnp.isfinite(n3) & ((~pick_finite) | (n3 < n_pick))
                )
                return (
                    jnp.where(use_z3, z3, z_pick),
                    jnp.where(use_z3, n3, n_pick),
                    jnp.where(use_z3, c3 | (n3 <= tol), c_pick),
                )

            state, norm, converged = jax.lax.cond(
                (~c_pick) | (n_pick > 1.0e-9), _bulk_retry, lambda: (z_pick, n_pick, c_pick)
            )
            return state, norm, converged

        z_out, n_out, c_out = jax.lax.cond(c1, lambda: (z1, n1, c1), _fallback)
        return z_out, n_out, c_out

    # ------------------------------------------------------------------
    # IFT gradient through the converged root (jax.custom_vjp).
    # ------------------------------------------------------------------
    def _solve_raw(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        u_a: jax.Array,
        z_init: jax.Array,
    ) -> jax.Array:
        return robust_solve(ea0, beta, dx, u_a, z_init)[0]

    # Short-Newton path for the vectorised timing comparison: 12 iterations from a
    # warm carry, no ODE fallback.  It is not an evaluation path: one posterior
    # standard deviation away from its reference states its iterates are not steady
    # states (residual norms of order 1 on the Fe-N-C benchmark), because on this
    # stiff system the Newton iteration only converges from a pseudo-transient state.
    newton_fast = jax.jit(lambda a, b, x, u, z: newton_solve(a, b, x, u, z, 12))
    solve_z_fast = jax.custom_vjp(lambda a, b, x, u, z: newton_fast(a, b, x, u, z)[0])

    def _fast_fwd(
        a: jax.Array,
        b: jax.Array,
        x: jax.Array,
        u: jax.Array,
        z: jax.Array,
    ) -> tuple[jax.Array, _VjpResiduals]:
        zz = newton_fast(a, b, x, u, z)[0]
        return zz, (a, b, x, u, zz)

    def _fast_bwd(res: _VjpResiduals, g: jax.Array) -> _VjpResiduals:
        a, b, x, u, zz = res
        jac_z = jax.jacfwd(lambda yy: residual(yy, a, b, x, u))(zz)
        jac_e = jax.jacfwd(lambda p: residual(zz, p, b, x, u))(a)
        jac_b = jax.jacfwd(lambda q: residual(zz, a, q, x, u))(b)
        jac_x = jax.jacfwd(lambda xx: residual(zz, a, b, xx, u))(x)
        jac_u = jax.jacfwd(lambda uu: residual(zz, a, b, x, uu))(u)
        lam = _adjoint_solve(jac_z.T, g)
        return (
            -(jac_e.T @ lam),
            -(jac_b.T @ lam),
            -jnp.dot(jac_x, lam),
            -jnp.dot(jac_u, lam),
            jnp.zeros_like(zz),
        )

    solve_z_fast.defvjp(_fast_fwd, _fast_bwd)

    def solve_scan_fast(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        z_carry: ArrayLike,
    ) -> jax.Array:
        n_sub = 2
        z = jnp.asarray(z_carry, dtype=float)

        def body(z_carry_i: jax.Array, u_a: jax.Array) -> tuple[jax.Array, jax.Array]:
            u_from = z_carry_i[-1]
            z_i = z_carry_i

            def _sub(k: int, z_in: jax.Array) -> jax.Array:
                u_k = u_from + (u_a - u_from) * (k / n_sub)
                return cast(
                    jax.Array, solve_z_fast(ea0, beta, dx, u_k, jax.lax.stop_gradient(z_in))
                )

            for k in range(1, n_sub + 1):
                z_i = _sub(k, z_i)
            return z_i, z_i

        _carry, Z = jax.lax.scan(body, z, u_list_jax)
        return cast(jax.Array, Z)

    def solve_vmap_fast(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        Z_init: ArrayLike,
    ) -> jax.Array:
        """Vmapped fast solves with per-potential warm states (sampler path).

        The warm states are detached, so each solve is an independent fixed
        point for the implicit-function-theorem backward pass.
        """
        z_inits = jax.lax.stop_gradient(jnp.asarray(Z_init, dtype=float))
        return cast(
            jax.Array,
            jax.vmap(solve_z_fast, in_axes=(None, None, None, 0, 0))(
                ea0, beta, dx, u_list_jax, z_inits
            ),
        )

    solve_z = jax.custom_vjp(_solve_raw)

    def _solve_fwd(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        u_a: jax.Array,
        z_init: jax.Array,
    ) -> tuple[jax.Array, _VjpResiduals]:
        z = robust_solve(ea0, beta, dx, u_a, z_init)[0]
        return z, (ea0, beta, dx, u_a, z)

    def _solve_bwd(res: _VjpResiduals, g: jax.Array) -> _VjpResiduals:
        ea0, beta, dx, u_a, z = res
        jac_z = jax.jacfwd(lambda zz: residual(zz, ea0, beta, dx, u_a))(z)
        jac_e = jax.jacfwd(lambda p: residual(z, p, beta, dx, u_a))(ea0)
        jac_b = jax.jacfwd(lambda b: residual(z, ea0, b, dx, u_a))(beta)
        jac_x = jax.jacfwd(lambda x: residual(z, ea0, beta, x, u_a))(dx)
        jac_u = jax.jacfwd(lambda u: residual(z, ea0, beta, dx, u))(u_a)
        lam = _adjoint_solve(jac_z.T, g)
        return (
            -(jac_e.T @ lam),
            -(jac_b.T @ lam),
            -jnp.dot(jac_x, lam),
            -jnp.dot(jac_u, lam),
            jnp.zeros_like(z),
        )

    solve_z.defvjp(_solve_fwd, _solve_bwd)

    u_list_jax = jnp.asarray([float(u) - kt_ln10 * bulk_ph for u in potentials_rhe], dtype=float)

    def solve_scan(
        ea0: jax.Array,
        beta: jax.Array,
        dx: jax.Array,
        z_carry_init: ArrayLike | None = None,
    ) -> jax.Array:
        n_sub = 2
        z_start = (
            jnp.asarray(z_init_bulk, dtype=float)
            if z_carry_init is None
            else jnp.asarray(z_carry_init, dtype=float)
        )

        def body(z_carry: jax.Array, u_a: jax.Array) -> tuple[jax.Array, jax.Array]:
            u_from = z_carry[-1]
            z = z_carry

            def _sub(k: int, z_in: jax.Array) -> jax.Array:
                u_k = u_from + (u_a - u_from) * (k / n_sub)
                return cast(jax.Array, solve_z(ea0, beta, dx, u_k, jax.lax.stop_gradient(z_in)))

            for k in range(1, n_sub + 1):
                z = _sub(k, z)
            return z, z

        _carry, Z = jax.lax.scan(body, z_start, u_list_jax)
        return cast(jax.Array, Z)

    def solve_vmap(ea0: jax.Array, beta: jax.Array, dx: jax.Array) -> jax.Array:
        z_inits = jnp.broadcast_to(
            jnp.asarray(z_init_bulk, dtype=float), (u_list_jax.shape[0], n_state)
        )
        return cast(
            jax.Array,
            jax.vmap(solve_z, in_axes=(None, None, None, 0, 0))(ea0, beta, dx, u_list_jax, z_inits),
        )

    scan_jit = jax.jit(solve_scan)
    scan_warm_jit = jax.jit(lambda a, b, x, zc: solve_scan(a, b, x, zc))
    vmap_jit = jax.jit(solve_vmap)

    def observables(Z: jax.Array, ea0: jax.Array, beta: jax.Array) -> dict[str, jax.Array]:
        def _row(
            z: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            rates, ph_s, conc = _rates_and_ph(z, ea0, beta)
            j_co = q_site_cm2_ma * (rates[0] + rates[1])
            j_h2 = q_site_cm2_ma * (rates[2] + rates[3])
            j_tot = j_co + j_h2
            fe = 100.0 * j_co / jnp.maximum(j_tot, 1.0e-30)
            return j_co, j_h2, fe, ph_s, z[-1], conc[0, co2_row]

        j_co, j_h2, fe, ph_s, u_true, c_co2 = jax.vmap(_row)(Z)
        return {
            "j_co": j_co,
            "j_h2": j_h2,
            "fe_co": fe,
            "ph_s": ph_s,
            "u_true_she": u_true,
            "c_co2_s": c_co2,
        }

    obs_jit = jax.jit(observables)

    return FencModel(
        config=cfg,
        reaction_labels=REACTION_LABELS,
        bulk_ph=bulk_ph,
        bulk_concentrations=bulk_c,
        kt_ln10_ev=kt_ln10,
        pkw=float(pkw),
        site_per_cm2=float(site_cm2),
        u_ref_she_v=float(u_ref_she),
        potentials_she=np.asarray(u_list_jax, dtype=float),
        residual=residual,
        state_rates=_rates_and_ph,
        newton_solve=newton_jit,
        robust_solve=jax.jit(robust_solve),
        solve_potential=solve_z,
        solve_scan=scan_jit,
        solve_scan_warm=scan_warm_jit,
        solve_scan_fast=jax.jit(lambda a, b, x, zc: solve_scan_fast(a, b, x, zc)),
        solve_vmap_fast=jax.jit(lambda a, b, x, zi: solve_vmap_fast(a, b, x, zi)),
        solve_vmap=vmap_jit,
        observables=obs_jit,
        z_init_bulk=z_init_bulk,
        n_state=n_state,
    )


# ============================================================================
# Calibration workflow helpers (shared by tools/validate_literature_oos.py
# and paper/scripts/fenc_calibration.py).
# ============================================================================

SIGMA_MODEL_LNJ = 0.10
SIGMA_MODEL_FE_PP = 1.0
PRIOR_DG_MEAN = 0.90
PRIOR_DG_SD = 0.40
PRIOR_LN_XBL_MEAN = math.log(70.0)
PRIOR_LN_XBL_SD = math.log(90.0 / 70.0)
XBL_LO, XBL_HI = 20.0, 200.0
DG_LO, DG_HI = 0.20, 2.00
BETA_LO, BETA_HI = 0.15, 0.85
U_REF_RHE = -0.45
BETA_FIXED = 0.5
EA_FOLLOWUP_EV = 0.15
R_U_OHM_M2 = 7.35e-4
NORM_WALL = 1.0e-9

# The optimizers (fenc_map_optimize, fenc_profile_point) work in coordinates scaled by
# about a posterior standard deviation of the Fe-N-C calibration.  In the raw eV and
# log-micrometre coordinates the first quasi-Newton step overshoots by orders of
# magnitude wherever the gradient is large, the line search fails, and L-BFGS-B returns
# its starting point (measured on a refit with the resistance compensated: gradient
# infinity norm 140 at the returned point).
OPTIMIZER_SCALES = (0.01, 0.01, 0.1)  # dg_co (eV), dg_h2 (eV), ln x_bl
OPTIMIZER_SCALE_BETA = 0.05
OPTIMIZER_SCALE_BG = 0.5
OPTIMIZER_FTOL = 1.0e-12
OPTIMIZER_GTOL_SCALED = 1.0e-7  # on the scaled projected gradient: 1e-5 eV for a barrier
STATIONARITY_GATE = 1.0e-5  # infinity norm of the gradient at an estimate, in its own unit


class FencCalibrationProblem:
    """Whitened (ln j_CO, FE_CO) likelihood around :class:`FencModel`.

    Fixed-beta parameter vector (dim 3): ``(DG_CO_ddag, DG_H2_ddag, ln x_bl)``
    in eV at ``(U_ref_RHE, pH_bulk)`` and log-um.  Freed-beta mode (dim 5)
    appends ``(beta_CO, beta_H2)``.
    """

    def __init__(
        self,
        potentials: Sequence[float] | np.ndarray,
        j_obs: ArrayLike,
        sig_lnj: ArrayLike,
        fe_obs: ArrayLike,
        sig_fe: ArrayLike,
        keep: ArrayLike,
        *,
        free_beta: bool = False,
        extra_bg: bool = False,
        r_omega_ohm_m2: float = R_U_OHM_M2,
        sigma_model_lnj: float = SIGMA_MODEL_LNJ,
        sigma_model_fe_pp: float = SIGMA_MODEL_FE_PP,
        carbonate_forward_rate_overrides: dict[str, float] | None = None,
    ) -> None:
        cfg = FencConfig(resistance_ohm_m2=r_omega_ohm_m2, newton_tolerance=1.0e-11)
        self.cfg = cfg
        self.model = build_fenc_model(
            [float(p) for p in potentials],
            cfg,
            carbonate_forward_rate_overrides=carbonate_forward_rate_overrides,
        )
        self.free_beta = free_beta
        self.extra_bg = extra_bg
        base_dim = 5 if free_beta else 3
        self.dim = base_dim + (1 if extra_bg else 0)
        self.potentials = [float(p) for p in potentials]
        self.n_pot = len(potentials)
        self.j_obs = jnp.asarray(j_obs, dtype=float)
        self.sig_lnj = jnp.asarray(sig_lnj, dtype=float)
        self.fe_obs = jnp.asarray(fe_obs, dtype=float)
        self.sig_fe = jnp.asarray(sig_fe, dtype=float)
        self.keep = jnp.asarray(keep, dtype=float)
        self.keep_sum = float(np.sum(cast(np.ndarray, keep)))
        self.sigma_model_lnj = float(sigma_model_lnj)
        self.sigma_model_fe_pp = float(sigma_model_fe_pp)
        # the keyword arguments that rebuild this problem in a worker process
        self._spec = {
            "potentials": [float(p) for p in potentials],
            "j_obs": np.asarray(j_obs, dtype=float),
            "sig_lnj": np.asarray(sig_lnj, dtype=float),
            "fe_obs": np.asarray(fe_obs, dtype=float),
            "sig_fe": np.asarray(sig_fe, dtype=float),
            "keep": np.asarray(keep, dtype=float),
            "free_beta": bool(free_beta),
            "extra_bg": bool(extra_bg),
            "r_omega_ohm_m2": float(r_omega_ohm_m2),
            "sigma_model_lnj": float(sigma_model_lnj),
            "sigma_model_fe_pp": float(sigma_model_fe_pp),
            "carbonate_forward_rate_overrides": carbonate_forward_rate_overrides,
        }
        self.z_cold = jnp.asarray(self.model.z_init_bulk, dtype=float)
        self._compile()

    def spec(self) -> dict[str, Any]:
        """Keyword arguments that rebuild this problem (:func:`fenc_problem_from_spec`)."""
        return dict(self._spec)

    # -- parameter handling -------------------------------------------------
    def split(self, theta: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        bg = jnp.asarray(0.0)
        if self.free_beta:
            dg_co, dg_h2, ln_xbl, b_co, b_h2 = (theta[i] for i in range(5))
            if self.extra_bg:
                bg = theta[5]
        else:
            dg_co, dg_h2, ln_xbl = theta[0], theta[1], theta[2]
            one = jnp.asarray(1.0)
            b_co = BETA_FIXED * one
            b_h2 = BETA_FIXED * one
            if self.extra_bg:
                bg = theta[3]
        beta_f = BETA_FIXED * jnp.asarray(1.0)
        ea0 = jnp.stack(
            [
                dg_co - b_co * U_REF_RHE,
                EA_FOLLOWUP_EV - beta_f * U_REF_RHE,
                dg_h2 - b_h2 * U_REF_RHE,
                EA_FOLLOWUP_EV - beta_f * U_REF_RHE,
            ]
        )
        beta = jnp.stack([b_co, beta_f, b_h2, beta_f])
        dx = jnp.exp(ln_xbl) * 1.0e-6 / (self.cfg.n_points - 1)
        return ea0, beta, dx, bg

    def bounds(self) -> list[tuple[float, float]]:
        b = [(DG_LO, DG_HI), (DG_LO, DG_HI), (math.log(XBL_LO), math.log(XBL_HI))]
        if self.free_beta:
            b += [(BETA_LO, BETA_HI), (BETA_LO, BETA_HI)]
        if self.extra_bg:
            b += [(0.0, 5.0)]
        return b

    # -- jitted kernels -----------------------------------------------------
    def _compile(self) -> None:
        model = self.model
        keep = self.keep
        u_she_arr = jnp.asarray(model.potentials_she, dtype=float)

        def solve_and_observe(
            theta: jax.Array, z_carry: jax.Array
        ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
            ea0, beta, dx, _bg = self.split(theta)
            Z = model.solve_scan(ea0, beta, dx, z_carry)
            obs = model.observables(Z, ea0, beta)

            def _norm(i: jax.Array) -> jax.Array:
                f = model.residual(Z[i], ea0, beta, dx, u_she_arr[i])
                return cast(jax.Array, jnp.linalg.norm(f))

            norms = jax.lax.map(_norm, jnp.arange(self.n_pot))
            return Z, obs, norms

        def whitened(obs: dict[str, jax.Array], bg: jax.Array) -> jax.Array:
            lnj = jnp.log(jnp.maximum(obs["j_co"], 1.0e-12))
            r_lnj = (lnj - jnp.log(jnp.maximum(self.j_obs, 1.0e-12))) / self.sig_lnj
            fe_model = obs["fe_co"]
            if self.extra_bg:
                # constant potential-independent background current dilutes the
                # total Faradaic current: FE_CO = j_CO / (j_CO + j_H2 + j_bg)
                fe_model = (
                    100.0
                    * obs["j_co"]
                    / (jnp.maximum(obs["j_co"] + obs["j_h2"], 1e-300) + jnp.maximum(bg, 0.0))
                )
            r_fe = (fe_model - self.fe_obs) / self.sig_fe
            return jnp.reshape(jnp.stack([r_lnj, r_fe], axis=1) * keep[:, None], (-1,))

        def prior(theta: jax.Array) -> jax.Array:
            if self.free_beta:
                dg_co, dg_h2, ln_xbl, b_co, b_h2 = (theta[i] for i in range(5))
                pb = 0.5 * (((b_co - BETA_FIXED) / 0.10) ** 2 + ((b_h2 - BETA_FIXED) / 0.10) ** 2)
            else:
                dg_co, dg_h2, ln_xbl = theta[0], theta[1], theta[2]
                pb = jnp.asarray(0.0)
            return (
                0.5 * ((dg_co - PRIOR_DG_MEAN) / PRIOR_DG_SD) ** 2
                + 0.5 * ((dg_h2 - PRIOR_DG_MEAN) / PRIOR_DG_SD) ** 2
                + 0.5 * ((ln_xbl - PRIOR_LN_XBL_MEAN) / PRIOR_LN_XBL_SD) ** 2
                + pb
            )

        def nll_from(theta: jax.Array, z_carry: jax.Array) -> jax.Array:
            _Z, obs, norms = solve_and_observe(theta, z_carry)
            _ea0, _beta, _dx, bg = self.split(theta)
            res = whitened(obs, bg)
            pen = jnp.sum(
                keep * 25.0 * jax.nn.relu(jnp.log(jnp.maximum(norms, 1e-14) / NORM_WALL)) ** 2
            )
            # Standard joint negative log-posterior: 0.5 * ||r(theta)||_2^2 - log p(theta),
            # matching the Gauss-Newton Laplace curvature H = J^T J + P_prior in fenc_laplace.
            return 0.5 * jnp.sum(res**2) + prior(theta) + pen

        def solve_and_observe_fast(
            theta: jax.Array, z_carry: jax.Array
        ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
            ea0, beta, dx, _bg = self.split(theta)
            Z = model.solve_scan_fast(ea0, beta, dx, z_carry)
            obs = model.observables(Z, ea0, beta)

            def _norm_fast(i: jax.Array) -> jax.Array:
                f = model.residual(Z[i], ea0, beta, dx, u_she_arr[i])
                return cast(jax.Array, jnp.linalg.norm(f))

            norms = jax.lax.map(_norm_fast, jnp.arange(self.n_pot))
            return Z, obs, norms

        def solve_and_observe_vmap_fast(
            theta: jax.Array, Z_init: jax.Array
        ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
            ea0, beta, dx, _bg = self.split(theta)
            Z = model.solve_vmap_fast(ea0, beta, dx, Z_init)
            obs = model.observables(Z, ea0, beta)

            def _norm_v(i: jax.Array) -> jax.Array:
                f = model.residual(Z[i], ea0, beta, dx, u_she_arr[i])
                return cast(jax.Array, jnp.linalg.norm(f))

            norms = jax.lax.map(_norm_v, jnp.arange(self.n_pot))
            return Z, obs, norms

        def nll_from_fast(theta: jax.Array, z_carry: jax.Array) -> jax.Array:
            _Z, obs, _norms = solve_and_observe_fast(theta, z_carry)
            _ea0, _beta, _dx, bg = self.split(theta)
            res = whitened(obs, bg)
            return 0.5 * jnp.sum(res**2) + prior(theta)

        def nll_from_vmap_fast(theta: jax.Array, Z_init: jax.Array) -> jax.Array:
            _Z, obs, _norms = solve_and_observe_vmap_fast(theta, Z_init)
            _ea0, _beta, _dx, bg = self.split(theta)
            res = whitened(obs, bg)
            return 0.5 * jnp.sum(res**2) + prior(theta)

        self._solve_and_observe = solve_and_observe
        self._solve_and_observe_fast = solve_and_observe_fast
        self._prior = prior
        self._whitened = whitened
        self.nll_cold_jit = jax.jit(lambda th: nll_from(th, self.z_cold))
        self.nll_warm_jit = jax.jit(lambda th, zc: nll_from(th, zc))
        self.vg_warm_jit = jax.jit(jax.value_and_grad(lambda th, zc: nll_from(th, zc), argnums=0))
        self.nll_fast_jit = jax.jit(lambda th, zc: nll_from_fast(th, zc))
        self.vg_fast_jit = jax.jit(
            jax.value_and_grad(lambda th, zc: nll_from_fast(th, zc), argnums=0)
        )
        self.nll_vmap_fast_jit = jax.jit(lambda th, zi: nll_from_vmap_fast(th, zi))
        self.vg_vmap_fast_jit = jax.jit(
            jax.value_and_grad(lambda th, zi: nll_from_vmap_fast(th, zi), argnums=0)
        )
        self.solve_fast_jit = jax.jit(lambda th, zc: solve_and_observe_fast(th, zc))
        self.solve_jit = jax.jit(lambda th, zc: solve_and_observe(th, zc))
        self.resid_jac_warm_jit = jax.jit(
            lambda th, zc: jax.jacrev(
                lambda t: whitened(solve_and_observe(t, zc)[1], self.split(t)[3])
            )(th)
        )

    # -- convenience ----------------------------------------------------------
    def nll(self, theta: ArrayLike, carry: ArrayLike | None = None) -> float:
        th = jnp.asarray(theta, dtype=float)
        if carry is None:
            return float(self.nll_cold_jit(th))
        return float(self.nll_warm_jit(th, jnp.asarray(carry, dtype=float)))

    def state_at(
        self, theta: ArrayLike, carry: ArrayLike | None = None
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        th = jnp.asarray(theta, dtype=float)
        zc = self.z_cold if carry is None else jnp.asarray(carry, dtype=float)
        return cast(tuple[jax.Array, dict[str, jax.Array], jax.Array], self.solve_jit(th, zc))

    def value_grad(self, theta: ArrayLike, carry: ArrayLike) -> tuple[float, np.ndarray]:
        v, g = self.vg_warm_jit(jnp.asarray(theta, dtype=float), jnp.asarray(carry, dtype=float))
        return float(v), np.asarray(g, dtype=float)

    def predict(self, theta: ArrayLike, carry: ArrayLike | None = None) -> dict[str, np.ndarray]:
        Z, obs, norms = self.state_at(theta, carry)
        return {
            "j_co": np.asarray(obs["j_co"], dtype=float),
            "j_h2": np.asarray(obs["j_h2"], dtype=float),
            "fe_co": np.asarray(obs["fe_co"], dtype=float),
            "ph_s": np.asarray(obs["ph_s"], dtype=float),
            "u_true_she": np.asarray(obs["u_true_she"], dtype=float),
            "res_norms": np.asarray(norms, dtype=float),
        }

    def residual_jacobian(self, theta: ArrayLike, carry: ArrayLike) -> np.ndarray:
        return np.asarray(
            self.resid_jac_warm_jit(
                jnp.asarray(theta, dtype=float), jnp.asarray(carry, dtype=float)
            )
        )

    def prior_precision(self, theta: ArrayLike) -> np.ndarray:
        """Diagonal of the Gaussian-prior curvature in the current parameterisation."""
        base = np.array([1.0 / PRIOR_DG_SD**2, 1.0 / PRIOR_DG_SD**2, 1.0 / PRIOR_LN_XBL_SD**2])
        if self.free_beta:
            base = np.concatenate([base, [1.0 / 0.10**2, 1.0 / 0.10**2]])
        if self.extra_bg:
            # the background current is box-bounded at [0, 5] mA/cm^2 and only
            # carries a negligible curvature regulariser for the Laplace fallback
            base = np.concatenate([base, [1.0]])
        return base


def fenc_map_optimize(
    prob: FencCalibrationProblem,
    theta0: ArrayLike,
    carry: ArrayLike | None = None,
    maxiter: int = 80,
    fast: bool = False,
) -> tuple[Any, np.ndarray]:
    """L-BFGS-B on implicit-function-theorem gradients of the penalised NLL.

    ``fast=False`` (default) differentiates the full robust steady-state solve
    (:meth:`FencCalibrationProblem.vg_warm_jit`).  ``fast=True`` retains the
    short-Newton vmap path for timing experiments only: that surrogate detaches
    one reference state per potential and is valid only near that state, so its
    minima need not be stationary points of the reported NLL (measured on the
    Fe-N-C benchmark: 7.79 versus 4.83 at the same parameters).  Do not use
    ``fast=True`` for MAP estimation.

    The objective and the returned carry are re-evaluated at the optimised
    parameters with the robust solver, so the carry used by the Laplace
    covariance is consistent with ``opt.x``.  The result carries
    ``grad_inf_norm``, the infinity norm of the gradient at ``opt.x`` in the units of
    the parameters, and ``stationary``, whether it is within :data:`STATIONARITY_GATE`;
    a caller that reports an estimate should check it.  When the gradient cannot be
    evaluated, the norm is left NaN, ``stationary`` is False, and ``grad_error`` holds
    the text of the exception (``None`` otherwise).
    """
    th = np.asarray(theta0, dtype=float)
    try:
        Z, _obs, _norms = prob.state_at(th, carry)
    except Exception:
        Z, _obs, _norms = prob.state_at(th, None)  # cold restart at the start point
    carry_state = np.asarray(Z[0], dtype=float)

    def failed(x: ArrayLike) -> tuple[float, np.ndarray]:
        # equinox max-steps / non-finite state at the box edges
        return 1.0e30, np.zeros_like(np.asarray(x, dtype=float))

    if fast:
        z_states = jnp.asarray(Z, dtype=float)
        scale = np.ones(prob.dim)

        def objective(x: ArrayLike) -> tuple[float, np.ndarray]:
            try:
                v, g = prob.vg_vmap_fast_jit(jnp.asarray(x, dtype=float), z_states)
                return float(v), np.asarray(g, dtype=float)
            except Exception:
                return failed(x)

    else:
        carry_arg = jnp.asarray(carry_state)
        scale = _optimizer_scale(prob)

        def objective(x: ArrayLike) -> tuple[float, np.ndarray]:
            try:
                v, g = prob.vg_warm_jit(jnp.asarray(x, dtype=float), carry_arg)
                return float(v), np.asarray(g, dtype=float)
            except Exception:
                return failed(x)

    lo = np.asarray([b[0] for b in prob.bounds()], dtype=float)
    hi = np.asarray([b[1] for b in prob.bounds()], dtype=float)

    def scaled(u: ArrayLike) -> tuple[float, np.ndarray]:
        value, grad = objective(th + scale * np.asarray(u, dtype=float))
        return value, grad * scale

    opt = minimize(
        scaled,
        np.zeros(prob.dim),
        jac=True,
        method="L-BFGS-B",
        bounds=[
            ((low - t) / s, (high - t) / s)
            for low, high, t, s in zip(lo, hi, th, scale, strict=True)
        ],
        options={"maxiter": maxiter, "ftol": OPTIMIZER_FTOL, "gtol": OPTIMIZER_GTOL_SCALED},
    )
    opt.x = th + scale * np.asarray(opt.x, dtype=float)
    if getattr(opt, "jac", None) is not None:
        opt.jac = np.asarray(opt.jac, dtype=float) / scale
    try:
        Z_end, _obs, _norms = prob.state_at(opt.x, carry_state)
        carry_end = np.asarray(Z_end[0], dtype=float)
    except Exception:
        try:
            Z_end, _obs, _norms = prob.state_at(opt.x, None)  # cold restart
            carry_end = np.asarray(Z_end[0], dtype=float)
        except Exception:
            carry_end = carry_state
    try:
        opt.fun = prob.nll(opt.x, carry_end)
    except Exception:
        opt.fun = float("inf")
    opt.grad_inf_norm = float("nan")
    opt.stationary = False
    opt.grad_error = None
    try:
        _v, g_end = prob.vg_warm_jit(
            jnp.asarray(opt.x, dtype=float), jnp.asarray(carry_end, dtype=float)
        )
        opt.grad_inf_norm = float(np.max(np.abs(np.asarray(g_end, dtype=float))))
        opt.stationary = bool(opt.grad_inf_norm <= STATIONARITY_GATE)
    except Exception as exc:  # a failed evaluation is reported, not hidden
        opt.grad_error = f"{type(exc).__name__}: {exc}"
    # A relative objective stop can precede raw-coordinate stationarity.
    # Correct the gradient equation with centered differences of the IFT gradient.
    if (
        not fast
        and opt.success
        and not opt.stationary
        and np.isfinite(opt.grad_inf_norm)
        and maxiter > opt.nit
    ):
        for _ in range(min(4, maxiter - opt.nit)):
            x = np.asarray(opt.x)
            h = 1e-4 * scale
            if np.any(x - h <= lo) or np.any(x + h >= hi):
                break
            try:

                def vg(q: np.ndarray, seed: np.ndarray = carry_end) -> tuple[float, np.ndarray]:
                    v, g = prob.vg_warm_jit(jnp.asarray(q), jnp.asarray(seed))
                    return float(v), np.asarray(g, dtype=float)

                val, grad = vg(x)
                basis = np.diag(h)
                H = np.stack(
                    [
                        (vg(x + e)[1] - vg(x - e)[1]) / (2 * step)
                        for e, step in zip(basis, h, strict=True)
                    ],
                    axis=1,
                )
                H = 0.5 * (H + H.T)
                np.linalg.cholesky(H)
                delta = np.linalg.solve(H, -grad)
                q = x + delta
                if not np.all((lo < q) & (q < hi)) or np.max(np.abs(delta / scale)) > 0.5:
                    break
                Zq, _, nq = prob.state_at(q, carry_end)
                seed_q = np.asarray(Zq[0], dtype=float)
                vq, gq = prob.vg_warm_jit(jnp.asarray(q), jnp.asarray(seed_q))
                norm_q = float(np.max(np.abs(np.asarray(gq))))
                if not (
                    np.max(np.asarray(nq)) <= NORM_WALL
                    and norm_q < opt.grad_inf_norm
                    and float(vq) <= val + 1e-12 * max(1.0, abs(val))
                ):
                    break
                opt.x, opt.fun, opt.jac = q, float(vq), np.asarray(gq)
                opt.grad_inf_norm, carry_end = norm_q, seed_q
                opt.stationary = norm_q <= STATIONARITY_GATE
                opt.nit += 1
                opt.message = f"{opt.message} | Newton refinement"
                if opt.stationary:
                    break
            except (np.linalg.LinAlgError, RuntimeError, ArithmeticError, ValueError) as exc:
                opt.grad_error = f"refinement: {type(exc).__name__}: {exc}"
                break
    return opt, carry_end


def _optimizer_scale(prob: FencCalibrationProblem) -> np.ndarray:
    """Step sizes of the optimizer, one per parameter, about a posterior standard deviation."""
    s = list(OPTIMIZER_SCALES)
    if prob.free_beta:
        s += [OPTIMIZER_SCALE_BETA] * 2
    if prob.extra_bg:
        s += [OPTIMIZER_SCALE_BG]
    return np.asarray(s, dtype=float)


def fenc_laplace(
    prob: FencCalibrationProblem, theta: ArrayLike, carry: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Newton Laplace covariance: (J^T J + prior precision)^-1.

    Matches the unscaled joint negative log-posterior
    ``0.5 * sum(r_i^2) + prior(theta)`` minimized by :func:`fenc_map_optimize`.
    The whitened-residual Jacobian uses reverse-mode AD through the
    implicit-function-theorem VJP rule only, avoiding any second-order pass
    through the Newton `while_loop` (which JAX does not support in reverse
    mode).
    """
    J = prob.residual_jacobian(theta, carry)
    H = J.T @ J + np.diag(prob.prior_precision(theta))
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    return H, cov


def fenc_problem_from_spec(spec: dict) -> FencCalibrationProblem:
    """Rebuild a problem from :meth:`FencCalibrationProblem.spec` (worker processes)."""
    return FencCalibrationProblem(**spec)


def _pin_worker(cpu_slices: list[list[int]]) -> None:
    """Pool initializer: restrict this worker to its own slice of the parent's CPUs.

    The XLA CPU client starts one intra-op thread per visible CPU when it is first used,
    so overlapping workers would spin against each other.  The slice is chosen by the
    pool index of the worker, before anything imports JAX in this process.
    """
    try:
        index = int(mp.current_process().name.rsplit("-", 1)[1]) - 1
        os.sched_setaffinity(0, cpu_slices[index % len(cpu_slices)])
    except (AttributeError, ValueError, IndexError, OSError):
        pass  # not Linux, or a process without a pool index: leave the affinity alone


MIN_CPUS_PER_WORKER = 2


def _available_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        return list(range(os.cpu_count() or 1))


def fenc_worker_count(workers: int) -> int:
    """The number of workers :func:`fenc_run_parallel` starts for a request of ``workers``."""
    return min(int(workers), max(1, len(_available_cpus()) // MIN_CPUS_PER_WORKER))


def fenc_run_parallel(fn: Callable, tasks: list, workers: int) -> list:
    """``[fn(task) for task in tasks]``, distributed over spawned worker processes.

    ``workers > 1`` starts a spawn-context pool of that size; the CPUs available to the
    parent are divided among the workers and each is pinned to its share before it
    imports JAX.  A worker left with a single CPU runs this model at about a tenth of
    the speed (measured: the process idles in thread waits), and more than a few CPUs
    per worker do not make it faster, so every worker keeps at least
    ``MIN_CPUS_PER_WORKER`` CPUs and the pool is at most half as large as the CPU set
    (:func:`fenc_worker_count`).  ``fn`` must be a module-level function, and the tasks
    must be picklable; a problem travels as :meth:`FencCalibrationProblem.spec` and is
    rebuilt in the worker by :func:`fenc_problem_from_spec`.  The result keeps the order
    of ``tasks``.  As with anything that spawns processes, the calling program must
    guard its entry point (``if __name__ == "__main__":``).
    """
    workers = int(workers)
    if workers <= 1 or len(tasks) <= 1:
        return [fn(task) for task in tasks]
    cpus = _available_cpus()
    workers = min(workers, max(1, len(cpus) // MIN_CPUS_PER_WORKER))
    share = max(MIN_CPUS_PER_WORKER, len(cpus) // workers)
    slices = [cpus[i * share : (i + 1) * share] for i in range(workers)]
    with mp.get_context("spawn").Pool(workers, initializer=_pin_worker, initargs=(slices,)) as pool:
        return pool.map(fn, tasks, chunksize=1)


def _observables_block(
    prob: FencCalibrationProblem,
    thetas: Sequence[ArrayLike] | np.ndarray,
    carry: ArrayLike,
) -> dict[str, np.ndarray]:
    """Robust states and observables of a sequence of parameter vectors."""
    out: dict[str, list[np.ndarray]] = {
        k: [] for k in ("j_co", "fe_co", "ph_s", "u_true_she", "res_norms")
    }
    for theta in thetas:
        _Z, obs, norms = prob.state_at(theta, carry)
        out["j_co"].append(np.maximum(np.asarray(obs["j_co"], dtype=float), 1e-300))
        out["fe_co"].append(np.asarray(obs["fe_co"], dtype=float))
        out["ph_s"].append(np.asarray(obs["ph_s"], dtype=float))
        out["u_true_she"].append(np.asarray(obs["u_true_she"], dtype=float))
        out["res_norms"].append(np.asarray(norms, dtype=float))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _robust_draws_task(
    task: tuple[dict[str, Any], np.ndarray, np.ndarray],
) -> dict[str, np.ndarray]:
    """Worker: robust observables of a block of parameter draws."""
    spec, thetas, carry = task
    return _observables_block(fenc_problem_from_spec(spec), thetas, carry)


def _nll_task(task: tuple[dict[str, Any], np.ndarray, np.ndarray]) -> np.ndarray:
    """Worker: robust penalized likelihood of a block of parameter vectors."""
    spec, thetas, carry = task
    prob = fenc_problem_from_spec(spec)
    return np.asarray([float(prob.nll(theta, carry)) for theta in thetas], dtype=float)


def fenc_nll_values(
    prob: FencCalibrationProblem,
    thetas: ArrayLike,
    carry: ArrayLike,
    workers: int = 1,
) -> np.ndarray:
    """Robust penalized likelihood at each parameter vector, in the order given.

    Every vector is solved with the robust steady-state solver from ``carry``; with
    ``workers > 1`` the vectors are distributed over that many processes.
    """
    thetas = np.asarray(thetas, dtype=float).reshape(-1, prob.dim)
    carry = np.asarray(carry, dtype=float)
    tasks = [(prob.spec(), thetas[s : s + 1], carry) for s in range(len(thetas))]
    parts = fenc_run_parallel(_nll_task, tasks, workers)
    return np.concatenate([np.atleast_1d(p) for p in parts]) if parts else np.zeros(0)


def fenc_gradient_check_away(
    prob: FencCalibrationProblem,
    points: dict[str, ArrayLike],
    carry: ArrayLike,
    steps: Sequence[float] = (1.0e-3, 3.0e-4, 1.0e-4),
    workers: int = 1,
) -> dict[str, Any]:
    """Implicit gradient against central differences where the gradient is large.

    A relative deviation from a difference quotient divides by the gradient, so at the
    estimate, where the gradient vanishes, it says nothing.  At every point in
    ``points`` the implicit gradient of the penalized likelihood
    (:attr:`FencCalibrationProblem.vg_warm_jit`) is compared with central differences
    of the same function (:attr:`FencCalibrationProblem.nll`) at the relative steps
    ``steps``.  ``deviation_inf_norm`` is the infinity norm of the difference over the
    infinity norm of the implicit gradient; it should fall like the square of the step,
    the truncation error of the difference, and its value at the smallest step bounds
    the error of the implicit gradient there.  The perturbed evaluations are
    distributed over ``workers`` processes.
    """
    out: dict[str, Any] = {}
    for name, theta in points.items():
        theta = np.asarray(theta, dtype=float)
        g_ad = np.asarray(prob.vg_warm_jit(jnp.asarray(theta), jnp.asarray(carry))[1], dtype=float)
        vectors = []
        for h in steps:
            for i in range(prob.dim):
                e = np.zeros(prob.dim)
                e[i] = h * max(1.0, abs(theta[i]))
                vectors.extend([theta + e, theta - e])
        values = np.asarray(
            fenc_nll_values(prob, np.asarray(vectors), carry, workers=workers), dtype=float
        )
        rows = []
        for k, h in enumerate(steps):
            block = values[2 * prob.dim * k : 2 * prob.dim * (k + 1)].reshape(prob.dim, 2)
            steps_i = np.asarray(
                [h * max(1.0, abs(theta[i])) for i in range(prob.dim)], dtype=float
            )
            g_fd = (block[:, 0] - block[:, 1]) / (2.0 * steps_i)
            rows.append(
                {
                    "step": float(h),
                    "grad_central_fd": g_fd.tolist(),
                    "deviation_inf_norm": float(np.max(np.abs(g_fd - g_ad)) / np.max(np.abs(g_ad))),
                    "deviation_componentwise": (
                        np.abs(g_fd - g_ad) / np.maximum(np.abs(g_ad), 1e-12)
                    ).tolist(),
                }
            )
        out[name] = {
            "theta": theta.tolist(),
            "grad_ift_ad": g_ad.tolist(),
            "central_differences": rows,
        }
    return out


def fenc_predict_draws(
    prob: FencCalibrationProblem,
    draws: ArrayLike,
    z_states: Sequence[ArrayLike] | np.ndarray | jax.Array,
    chunk: int = 200,
    solver: str = "robust",
    workers: int = 1,
) -> dict[str, np.ndarray]:
    """Posterior predictive at all potentials for parameter draws.

    Returns ``j_co``, ``fe_co``, ``ph_s``, and ``u_true_she`` for every draw, and with
    ``solver="robust"`` also ``res_norms``, the residual norms of the solved states.

    ``solver="robust"`` (the default) solves every draw with the robust steady-state
    solver that the MAP uses, pseudo-transient warm-up included, started from the state
    of the first potential in ``z_states``.  With ``workers > 1`` the draws are
    distributed over that many spawned processes (:func:`fenc_run_parallel`).

    ``solver="fast"`` keeps the vectorised short-Newton path (12 iterations from the
    per-potential reference states ``z_states``, no warm-up) for timing comparisons
    only.  At a parameter offset of one posterior standard deviation from its reference
    states it returns states that are not converged (measured on the Fe-N-C benchmark:
    residual norms of order 1 and j_CO off by several per cent), so it must not evaluate
    a reported quantity.
    """
    draws = np.asarray(draws, dtype=float)
    if solver == "robust":
        carry = np.asarray(z_states[0], dtype=float)
        size = int(chunk)
        if workers > 1:
            size = max(1, -(-len(draws) // (4 * fenc_worker_count(workers))))
        tasks = [(prob.spec(), draws[s : s + size], carry) for s in range(0, len(draws), size)]
        parts = fenc_run_parallel(_robust_draws_task, tasks, workers)
        if not parts:
            n_pot = prob.n_pot
            return {
                k: np.zeros((0, n_pot))
                for k in ("j_co", "fe_co", "ph_s", "u_true_she", "res_norms")
            }
        return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    if solver != "fast":
        raise ValueError(f"solver must be 'robust' or 'fast', got {solver!r}")

    model = prob.model
    z_states = jnp.asarray(z_states, dtype=float)

    def one(theta: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        ea0, beta, dx, _bg = prob.split(theta)
        Z = model.solve_vmap_fast(ea0, beta, dx, z_states)
        obs = model.observables(Z, ea0, beta)
        return (
            jnp.maximum(obs["j_co"], 1e-300),
            obs["fe_co"],
            obs["ph_s"],
            obs["u_true_she"],
        )

    vmap_jit = jax.jit(jax.vmap(one))
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("j_co", "fe_co", "ph_s", "u_true_she")}
    for s in range(0, len(draws), chunk):
        batch = jnp.asarray(draws[s : s + chunk], dtype=float)
        j_co, fe, ph, ut = vmap_jit(batch)
        out["j_co"].append(np.asarray(j_co))
        out["fe_co"].append(np.asarray(fe))
        out["ph_s"].append(np.asarray(ph))
        out["u_true_she"].append(np.asarray(ut))
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def fenc_profile_point(
    prob: FencCalibrationProblem,
    theta: ArrayLike,
    index: int,
    free0: ArrayLike,
    carry: ArrayLike | None,
    maxiter: int = 30,
) -> dict[str, Any]:
    """Profile likelihood at one fixed value, on the robust path.

    ``theta`` is a full parameter vector whose entry ``index`` is held fixed; the other
    entries start at ``free0`` and are optimized by L-BFGS-B on the implicit gradients
    of the robust solver, exactly as the MAP is (:func:`fenc_map_optimize`).  The
    short-Newton path is not used: its optimum was measured to lie up to one posterior
    standard deviation away from this one on the Fe-N-C benchmark.

    Returns a dict with ``theta``, ``nll``, ``nit``, ``nfev``, ``max_residual_norm`` of
    the final state, ``grad_inf_norm`` of the free parameters at the optimum in their
    own units, ``stationary`` (within :data:`STATIONARITY_GATE`), ``grad_error`` (the
    text of the exception when the gradient could not be evaluated, else ``None``),
    and ``message``.
    """
    theta = np.asarray(theta, dtype=float)
    index = int(index)
    free = [i for i in range(prob.dim) if i != index]
    try:
        Z, _obs, _norms = prob.state_at(theta, carry)
    except Exception:
        Z, _obs, _norms = prob.state_at(theta, None)
    carry_state = jnp.asarray(np.asarray(Z[0], dtype=float))

    bounds = prob.bounds()
    lo = np.asarray([bounds[i][0] for i in free], dtype=float)
    hi = np.asarray([bounds[i][1] for i in free], dtype=float)
    start = np.clip(np.asarray(free0, dtype=float), lo, hi)
    scale = _optimizer_scale(prob)[free]

    def objective(u: ArrayLike) -> tuple[float, np.ndarray]:
        full = theta.copy()
        full[free] = start + scale * np.asarray(u, dtype=float)
        try:
            v, g = prob.vg_warm_jit(jnp.asarray(full, dtype=float), carry_state)
            return float(v), np.asarray(g, dtype=float)[free] * scale
        except Exception:  # equinox max-steps / non-finite state at the box edges
            return 1.0e30, np.zeros(len(free))

    res = minimize(
        objective,
        np.zeros(len(free)),
        jac=True,
        method="L-BFGS-B",
        bounds=[
            ((low - x) / s, (high - x) / s)
            for low, high, x, s in zip(lo, hi, start, scale, strict=True)
        ],
        options={
            "maxiter": int(maxiter),
            "maxfun": max(60, 2 * int(maxiter)),
            "ftol": OPTIMIZER_FTOL,
            "gtol": OPTIMIZER_GTOL_SCALED,
        },
    )

    def _eval_candidate(
        cand_full: np.ndarray, seed_carry: np.ndarray
    ) -> tuple[np.ndarray, float, float, float, str | None]:
        norms_c: np.ndarray = np.full(prob.n_pot, np.nan)
        carry_c = np.asarray(seed_carry, dtype=float)
        try:
            Zc, _obsc, norms_raw = prob.state_at(cand_full, carry_c)
            norms_c = np.asarray(norms_raw, dtype=float)
            if not np.all(np.isfinite(norms_c)) or float(np.max(norms_c)) > NORM_WALL:
                Zc2, _obsc2, norms_raw2 = prob.state_at(cand_full, None)
                norms_c2 = np.asarray(norms_raw2, dtype=float)
                if np.all(np.isfinite(norms_c2)) and (
                    not np.all(np.isfinite(norms_c))
                    or float(np.max(norms_c2)) < float(np.max(norms_c))
                ):
                    Zc, norms_c = Zc2, norms_c2
            carry_c = np.asarray(Zc[0], dtype=float)
        except Exception as exc:
            return (
                carry_c,
                float("inf"),
                float("inf"),
                float("nan"),
                f"state: {type(exc).__name__}: {exc}",
            )
        max_n = float(np.max(norms_c)) if np.all(np.isfinite(norms_c)) else float("inf")
        try:
            val_c = float(prob.nll(cand_full, carry_c))
        except Exception:
            val_c = float("inf")
        g_inf_c = float("nan")
        g_err_c: str | None = None
        try:
            _vc, g_vec = prob.vg_warm_jit(
                jnp.asarray(cand_full, dtype=float), jnp.asarray(carry_c, dtype=float)
            )
            g_arr = np.asarray(g_vec, dtype=float)[free]
            if np.all(np.isfinite(g_arr)):
                g_inf_c = float(np.max(np.abs(g_arr)))
        except Exception as exc:  # a failed evaluation is reported, not hidden
            g_err_c = f"{type(exc).__name__}: {exc}"
        return carry_c, max_n, val_c, g_inf_c, g_err_c

    full = theta.copy()
    full[free] = start + scale * np.asarray(res.x, dtype=float)
    total_nit = int(res.nit)
    total_nfev = int(res.nfev)
    final_msg = str(res.message)
    carry_end, max_norm, value, grad_inf, grad_error = _eval_candidate(
        full, np.asarray(carry_state, dtype=float)
    )

    # Refresh the continuation state and retry L-BFGS-B once if still non-stationary
    # or outside the residual wall (e.g., penalty slope kink near dg_co >= 0.70 eV).
    if not (np.isfinite(grad_inf) and grad_inf <= STATIONARITY_GATE) or not (
        np.isfinite(max_norm) and max_norm <= NORM_WALL
    ):
        retry_start = np.clip(full[free], lo, hi)
        retry_carry = jnp.asarray(carry_end, dtype=float)

        def objective_retry(u: ArrayLike) -> tuple[float, np.ndarray]:
            cand = theta.copy()
            cand[free] = retry_start + scale * np.asarray(u, dtype=float)
            try:
                v_r, g_r = prob.vg_warm_jit(jnp.asarray(cand, dtype=float), retry_carry)
                return float(v_r), np.asarray(g_r, dtype=float)[free] * scale
            except Exception:
                return 1.0e30, np.zeros(len(free))

        res_retry = minimize(
            objective_retry,
            np.zeros(len(free)),
            jac=True,
            method="L-BFGS-B",
            bounds=[
                ((low - x) / s, (high - x) / s)
                for low, high, x, s in zip(lo, hi, retry_start, scale, strict=True)
            ],
            options={
                "maxiter": min(int(maxiter), 20),
                "maxfun": 40,
                "ftol": OPTIMIZER_FTOL,
                "gtol": OPTIMIZER_GTOL_SCALED,
            },
        )
        total_nit += int(res_retry.nit)
        total_nfev += int(res_retry.nfev)
        cand_retry = theta.copy()
        cand_retry[free] = retry_start + scale * np.asarray(res_retry.x, dtype=float)
        c_r, mn_r, val_r, gi_r, ge_r = _eval_candidate(cand_retry, carry_end)
        better_retry = mn_r <= NORM_WALL and (
            val_r < value - 1.0e-10
            or (
                val_r <= value + 1.0e-8
                and np.isfinite(gi_r)
                and (not np.isfinite(grad_inf) or gi_r < grad_inf)
            )
            or max_norm > NORM_WALL
        )
        if better_retry:
            full, carry_end, max_norm, value, grad_inf, grad_error = (
                cand_retry,
                c_r,
                mn_r,
                val_r,
                gi_r,
                ge_r,
            )
            final_msg = f"{final_msg} | retry: {res_retry.message}"

    # Unpenalized Gauss-Newton TRF polish when L-BFGS-B stalls on the stiff ridge.
    if not prob.extra_bg and (
        not (np.isfinite(grad_inf) and grad_inf <= STATIONARITY_GATE)
        or not (np.isfinite(max_norm) and max_norm <= NORM_WALL)
    ):
        prior_means = np.array(
            [PRIOR_DG_MEAN, PRIOR_DG_MEAN, PRIOR_LN_XBL_MEAN]
            + ([BETA_FIXED, BETA_FIXED] if prob.free_beta else []),
            dtype=float,
        )
        prior_sds = np.array(
            [PRIOR_DG_SD, PRIOR_DG_SD, PRIOR_LN_XBL_SD] + ([0.10, 0.10] if prob.free_beta else []),
            dtype=float,
        )
        n_res_vec = 2 * prob.n_pot + len(prior_means)
        j_prior_full = np.diag(1.0 / prior_sds)
        j_prior_free = j_prior_full[:, free]
        trf_carry = [np.asarray(carry_end, dtype=float)]
        trf_cache: dict[str, Any] = {"x": None, "solved": None}

        def _trf_solve_state(
            x_free: np.ndarray,
        ) -> tuple[np.ndarray, dict[str, jax.Array], np.ndarray] | None:
            x_arr = np.asarray(x_free, dtype=float).copy()
            if trf_cache["x"] is not None and np.array_equal(x_arr, trf_cache["x"]):
                return cast(
                    tuple[np.ndarray, dict[str, jax.Array], np.ndarray] | None, trf_cache["solved"]
                )
            cand = theta.copy()
            cand[free] = np.clip(x_arr, lo, hi)
            solved: tuple[np.ndarray, dict[str, jax.Array], np.ndarray] | None = None
            try:
                Zt, obst, nmt = prob.state_at(cand, trf_carry[0])
                nmt_arr = np.asarray(nmt, dtype=float)
                if not np.all(np.isfinite(nmt_arr)) or float(np.max(nmt_arr)) > NORM_WALL:
                    Zt2, obst2, nmt2 = prob.state_at(cand, None)
                    nmt2_arr = np.asarray(nmt2, dtype=float)
                    if np.all(np.isfinite(nmt2_arr)) and float(np.max(nmt2_arr)) <= NORM_WALL:
                        Zt, obst, nmt_arr = Zt2, obst2, nmt2_arr
                    else:
                        trf_cache["x"] = x_arr
                        trf_cache["solved"] = None
                        return None
                c_ok = np.asarray(Zt[0], dtype=float)
                trf_carry[0] = c_ok
                solved = (cand, obst, c_ok)
            except Exception:
                solved = None
            trf_cache["x"] = x_arr
            trf_cache["solved"] = solved
            return solved

        def _trf_fun(x_free: np.ndarray) -> np.ndarray:
            solved = _trf_solve_state(x_free)
            if solved is None:
                return np.full(n_res_vec, 1.0e6, dtype=float)
            cand, obst, _ = solved
            r_data = np.asarray(prob._whitened(obst, jnp.asarray(0.0, dtype=float)), dtype=float)
            r_prior = (cand - prior_means) / prior_sds
            return np.concatenate([r_data, r_prior])

        def _trf_jac(x_free: np.ndarray) -> np.ndarray:
            solved = _trf_solve_state(x_free)
            if solved is None:
                return np.zeros((n_res_vec, len(free)), dtype=float)
            cand, _, c_ok = solved
            j_data = prob.residual_jacobian(cand, c_ok)[:, free]
            if not np.all(np.isfinite(j_data)):
                return np.zeros((n_res_vec, len(free)), dtype=float)
            return np.vstack([j_data, j_prior_free])

        try:
            trf_res = least_squares(
                _trf_fun,
                np.clip(full[free], lo, hi),
                jac=_trf_jac,
                bounds=(lo, hi),
                method="trf",
                x_scale="jac",
                ftol=1.0e-12,
                xtol=1.0e-12,
                gtol=1.0e-12,
                max_nfev=min(max(int(maxiter), 12), 15),
            )
            total_nit += int(getattr(trf_res, "nit", 0) or getattr(trf_res, "nfev", 0))
            total_nfev += int(trf_res.nfev)
            cand_trf = theta.copy()
            cand_trf[free] = np.clip(np.asarray(trf_res.x, dtype=float), lo, hi)
            c_t, mn_t, val_t, gi_t, ge_t = _eval_candidate(cand_trf, trf_carry[0])
            accept_trf = mn_t <= NORM_WALL and (
                val_t < value - 1.0e-10
                or (
                    val_t <= value + 1.0e-8
                    and np.isfinite(gi_t)
                    and (not np.isfinite(grad_inf) or gi_t < grad_inf)
                )
                or max_norm > NORM_WALL
            )
            if accept_trf:
                full, carry_end, max_norm, value, grad_inf, grad_error = (
                    cand_trf,
                    c_t,
                    mn_t,
                    val_t,
                    gi_t,
                    ge_t,
                )
                final_msg = f"{final_msg} | trf: {trf_res.message}"
        except Exception as exc:
            final_msg += f" | refinement failed: {type(exc).__name__}: {exc}"

    return {
        "theta": full,
        "nll": value,
        "nit": total_nit,
        "nfev": total_nfev,
        "max_residual_norm": max_norm,
        "grad_inf_norm": grad_inf,
        "grad_error": grad_error,
        "stationary": bool(np.isfinite(grad_inf) and grad_inf <= STATIONARITY_GATE),
        "message": final_msg,
    }


def _profile_point_task(
    task: tuple[dict[str, Any], np.ndarray, int, np.ndarray, np.ndarray, int],
) -> dict[str, Any]:
    """Worker: one profile grid point on a problem rebuilt from its spec."""
    spec, theta, index, free0, carry, maxiter = task
    out = fenc_profile_point(fenc_problem_from_spec(spec), theta, index, free0, carry, maxiter)
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}


def fenc_profile_grid(
    prob: FencCalibrationProblem,
    theta_map: ArrayLike,
    index: int,
    grid: ArrayLike,
    carry: ArrayLike,
    maxiter: int = 30,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Profile likelihood of parameter ``index`` over ``grid``, on the robust path.

    At every grid value the other parameters start at their maximum a posteriori values
    in ``theta_map`` and are re-optimized by :func:`fenc_profile_point`; with
    ``workers > 1`` the grid points are distributed over that many processes.  The
    entries keep the order of ``grid`` and hold ``value``, ``nll``, ``free`` (the
    optimized parameters), ``theta``, ``nit``, ``nfev``, ``max_residual_norm``,
    ``grad_inf_norm``, ``grad_error``, ``stationary``, and ``message``.
    """
    theta_map = np.asarray(theta_map, dtype=float)
    index = int(index)
    free = [i for i in range(prob.dim) if i != index]
    carry = np.asarray(carry, dtype=float)
    tasks = []
    for value in np.asarray(grid, dtype=float):
        theta = theta_map.copy()
        theta[index] = float(value)
        tasks.append((prob.spec(), theta, index, theta_map[free], carry, int(maxiter)))
    results = fenc_run_parallel(_profile_point_task, tasks, workers)
    points = []
    for value, r in zip(np.asarray(grid, dtype=float), results, strict=True):
        theta_r = np.asarray(r["theta"], dtype=float)
        points.append(
            {
                "value": float(value),
                "nll": float(r["nll"]),
                "free": [float(v) for v in theta_r[free]],
                "theta": [float(v) for v in theta_r],
                "nit": int(r["nit"]),
                "nfev": int(r["nfev"]),
                "max_residual_norm": float(r["max_residual_norm"]),
                "grad_inf_norm": float(r["grad_inf_norm"]),
                "grad_error": r.get("grad_error"),
                "stationary": bool(r["stationary"]),
                "message": r["message"],
            }
        )
    return points
