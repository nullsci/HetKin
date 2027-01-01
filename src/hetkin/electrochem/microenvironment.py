"""Electrolyte buffer kinetics and current/FE microenvironment inversion.

Provides:
* Pure-JAX aqueous carbonate/water acid--base buffer kinetics
  (:func:`carbonate_buffer_rules`, :func:`make_aqueous_carbonate_source`) obeying
  exact Wegscheider thermodynamic cycle closure across ``CO2``, ``HCO3-``,
  ``CO3^2-``, ``OH-``, and ``H+``.
* Experimental current-density and Faradaic-efficiency (FE) boundary-flux
  conversion (:class:`FaradaicFluxRule`,
  :func:`partial_currents_to_surface_fluxes`,
  :func:`faradaic_efficiencies_to_surface_fluxes`).
* Unified 1D microenvironment inversion (:func:`solve_microenvironment_from_currents`)
  for :class:`~hetkin.electrochem.boundary_layer.BoundaryLayer`,
  :class:`~hetkin.electrochem.poisson_nernst_planck.PoissonNernstPlanckModel`,
  and :class:`~hetkin.electrochem.gas_diffusion_electrode.GasDiffusionElectrodeModel`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core.units import FARADAY
from hetkin.electrochem.boundary_layer import (
    BoundaryLayer,
    BoundaryLayerSteadySolution,
    HomogeneousReactionRule,
    make_homogeneous_reaction_source,
)
from hetkin.electrochem.gas_diffusion_electrode import GasDiffusionElectrodeModel
from hetkin.electrochem.poisson_nernst_planck import (
    PNPSteadySolution,
    PoissonNernstPlanckModel,
    smooth_steric_gamma,
    smooth_steric_log_free_fraction,
    water_pkw,
)

_VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12

_DEFAULT_CARBONATE_ALIASES: dict[str, tuple[str, ...]] = {
    "CO2": ("CO2", "CO2(aq)", "CO2_aq"),
    "HCO3-": ("HCO3-", "HCO3(-)", "HCO3"),
    "CO3^2-": ("CO3^2-", "CO32-", "CO3--", "CO3(2-)", "CO3_2-"),
    "OH-": ("OH-", "OH(-)"),
    "H+": ("H+", "H(+)"),
}


def _resolve_species_map(
    species: Sequence[str],
    species_aliases: Mapping[str, str] | None = None,
) -> dict[str, str]:
    sp_set = set(species)
    resolved: dict[str, str] = {}
    if species_aliases:
        for canonical, user_name in species_aliases.items():
            if canonical not in _DEFAULT_CARBONATE_ALIASES:
                raise ValueError(
                    f"Unknown canonical carbonate species {canonical!r}; "
                    f"expected one of {tuple(_DEFAULT_CARBONATE_ALIASES)}"
                )
            if user_name not in sp_set:
                raise ValueError(
                    f"Alias {canonical!r} -> {user_name!r} not present in transport species {species}"
                )
            resolved[canonical] = user_name
    for canonical, candidates in _DEFAULT_CARBONATE_ALIASES.items():
        if canonical in resolved:
            continue
        for candidate in candidates:
            if candidate in sp_set:
                resolved[canonical] = candidate
                break
    return resolved


def _carbonate_pka_values(temperature_k: float) -> tuple[float, float, float]:
    """Thermodynamic pKa1, pKa2, pKw matching 6.35, 10.33, 14.00 cleanly at 298.15 K."""
    temp = float(temperature_k)
    if temp <= 0.0 or not math.isfinite(temp):
        raise ValueError(f"temperature_k must be positive and finite, got {temperature_k}")
    t_ref = 298.15
    pka1 = 6.35 + (3404.71 / temp + 0.032786 * temp - (3404.71 / t_ref + 0.032786 * t_ref))
    pka2 = 10.33 + (2902.39 / temp + 0.02379 * temp - (2902.39 / t_ref + 0.02379 * t_ref))
    pkw = water_pkw(temp)
    return pka1, pka2, pkw


def carbonate_buffer_rules(
    species: Sequence[str],
    *,
    temperature_k: float = 298.15,
    pka1: float | None = None,
    pka2: float | None = None,
    pkw: float | None = None,
    species_aliases: Mapping[str, str] | None = None,
    include_water_autoionization: bool = True,
    rate_scale: float = 1.0,
    forward_rate_constants: str = "package",
    forward_rate_overrides: Mapping[str, float] | None = None,
) -> tuple[HomogeneousReactionRule, ...]:
    """Return aqueous carbonate/water :class:`HomogeneousReactionRule` definitions.

    All rate constants use electrolyte concentration units of ``mol m^-3``
    (``1 M = 1000 mol m^-3``) and preserve exact Wegscheider equilibrium cycle
    closure across acid and alkaline pathways.  Reverse rates always follow as
    ``kr = kf / K_eq``, so no forward-rate choice can change an equilibrium
    constant.

    ``forward_rate_constants`` selects the forward-rate provenance:

    * ``"package"`` (default) -- pure-water carbonate kinetics from Gupta (2006)
      with the Eigen (1955/1958) water recombination rate measured for pure
      water: kf(CO2 hydration) = 3.7e-2 s^-1, kf(CO2 + OH-) = 5.93 (mol/m^3)^-1
      s^-1, water kf/kr = 1.4 / 1.4e8 (mol/m^3 units; kr = 1.4e11 M^-1 s^-1).
    * ``"reference_input"`` -- exactly reproduces the forward rates of the
      CatINT 2020 repository input (``catint/data.py`` active entries): same
      carbonate values, but the water pair uses the Singh (2015) constant
      2.4e-2 mol m^-3 s^-1 / 2.4e6 (mol m^-3)^-1 s^-1 (a first-order k_w^+
      value taken as volumetric; it omits the 55.5 M water concentration and is
      ~58x slower than the Eigen measurement).  Use this preset to compare
      against published CatINT curves.
    * ``"legacy_mixed"`` -- the historical HetKin default (Schulz-2006-style
      seawater carbonate pair 3.71e-2 s^-1 / 2.23 (mol/m^3)^-1 s^-1 combined
      with pure-water Gupta equilibria and the Eigen water rate); retained for
      provenance of the original 0.148-pH ablation record.

    ``forward_rate_overrides`` optionally replaces individual forward rate
    constants (keys: ``"co2_hydration"``, ``"hco3_acid"``,
    ``"water_dissociation"``, ``"co2_hydroxylation"``, ``"hco3_base"``) on top
    of the selected preset; the reverse rate follows as ``kr = kf / K_eq``.
    """
    if not math.isfinite(rate_scale) or rate_scale <= 0.0:
        raise ValueError("rate_scale must be positive and finite")
    if forward_rate_constants not in _FORWARD_RATE_PRESETS:
        raise ValueError(
            f"Unknown forward_rate_constants {forward_rate_constants!r}; "
            f"expected one of {tuple(sorted(_FORWARD_RATE_PRESETS))}"
        )
    preset = dict(_FORWARD_RATE_PRESETS[forward_rate_constants])
    override_map = dict(forward_rate_overrides) if forward_rate_overrides else {}
    known_keys = {
        "co2_hydration",
        "hco3_acid",
        "water_dissociation",
        "co2_hydroxylation",
        "hco3_base",
    }
    unknown = set(override_map) - known_keys
    if unknown:
        raise ValueError(
            f"Unknown forward_rate_overrides keys {tuple(sorted(unknown))}; "
            f"expected a subset of {tuple(sorted(known_keys))}"
        )
    for label, value in {**preset, **override_map}.items():
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"forward rate for {label!r} must be positive and finite")
    sp_map = _resolve_species_map(species, species_aliases)
    def_pka1, def_pka2, def_pkw = _carbonate_pka_values(temperature_k)
    p1 = def_pka1 if pka1 is None else float(pka1)
    p2 = def_pka2 if pka2 is None else float(pka2)
    pw = def_pkw if pkw is None else float(pkw)

    ka1_m3 = 1000.0 * (10.0 ** (-p1))
    ka2_m3 = 1000.0 * (10.0 ** (-p2))
    kw_m3 = 1.0e6 * (10.0 ** (-pw))
    k4_m3 = ka1_m3 / kw_m3
    k5_m3 = ka2_m3 / kw_m3

    scale = float(rate_scale)
    rules: list[HomogeneousReactionRule] = []
    if {"CO2", "HCO3-", "H+"}.issubset(sp_map):
        kf1 = override_map.get("co2_hydration", preset.get("co2_hydration", 3.7e-2 * scale))
        rules.append(
            HomogeneousReactionRule(
                reactants=((sp_map["CO2"], 1),),
                products=((sp_map["H+"], 1), (sp_map["HCO3-"], 1)),
                kf=kf1,
                kr=kf1 / ka1_m3,
            )
        )
    if {"HCO3-", "CO3^2-", "H+"}.issubset(sp_map):
        kf2 = override_map.get("hco3_acid", preset.get("hco3_acid", 59.44 * scale))
        rules.append(
            HomogeneousReactionRule(
                reactants=((sp_map["HCO3-"], 1),),
                products=((sp_map["H+"], 1), (sp_map["CO3^2-"], 1)),
                kf=kf2,
                kr=kf2 / ka2_m3,
            )
        )
    if include_water_autoionization and {"H+", "OH-"}.issubset(sp_map):
        kf3 = override_map.get(
            "water_dissociation", preset.get("water_dissociation", kw_m3 * 1.4e8 * scale)
        )
        # kr = kf / Kw follows, so K_eq stays exactly 10^-pkw for any preset
        # (package uses Eigen 1.4/1.4e8; reference_input uses the CatINT/Singh
        # pair 2.4e-2/2.4e6).
        rules.append(
            HomogeneousReactionRule(
                reactants=(),
                products=((sp_map["H+"], 1), (sp_map["OH-"], 1)),
                kf=kf3,
                kr=kf3 / kw_m3,
            )
        )
    if {"CO2", "OH-", "HCO3-"}.issubset(sp_map):
        kf4 = override_map.get("co2_hydroxylation", preset.get("co2_hydroxylation", 5.93 * scale))
        rules.append(
            HomogeneousReactionRule(
                reactants=((sp_map["CO2"], 1), (sp_map["OH-"], 1)),
                products=((sp_map["HCO3-"], 1),),
                kf=kf4,
                kr=kf4 / k4_m3,
            )
        )
    if {"HCO3-", "OH-", "CO3^2-"}.issubset(sp_map):
        kf5 = override_map.get("hco3_base", preset.get("hco3_base", 1.0e5 * scale))
        rules.append(
            HomogeneousReactionRule(
                reactants=((sp_map["HCO3-"], 1), (sp_map["OH-"], 1)),
                products=((sp_map["CO3^2-"], 1),),
                kf=kf5,
                kr=kf5 / k5_m3,
            )
        )
    if not rules:
        raise ValueError(
            "No complete carbonate/water reaction pathway could be formed from "
            f"species={tuple(species)!r}"
        )
    return tuple(rules)


_DAVIES_A_298 = 0.509  # Davies electrostatic A parameter for water at 298.15 K

# Forward-rate provenance presets for the carbonate/water network (mol/m^3
# system).  Values here REPLACE the in-function defaults for the named rule;
# anything absent falls back to the package default.  Provenance:
#   co2_hydration / co2_hydroxylation "package" 3.7e-2 s^-1 and 5.93 (mol/m^3)^-1
#   s^-1 -- Gupta (2006) pure-water values (the active entries of the CatINT
#   repository input catint/data.py); "reference_input" additionally switches
#   the water pair to the Singh (2015) constants used by that input (2.4e-2 /
#   2.4e6, a first-order k_w^+ taken as volumetric); "legacy_mixed" preserves
#   the historical HetKin defaults (Schulz-2006-style seawater pair 3.71e-2 /
#   2.23 with the Eigen water rate).  Equilibrium constants (kf/kr) are
#   identical across all presets.
_FORWARD_RATE_PRESETS: dict[str, dict[str, float]] = {
    "package": {},
    "reference_input": {"water_dissociation": 2.4e-2},
    "legacy_mixed": {"co2_hydration": 3.71e-2, "co2_hydroxylation": 2.23},
}


def make_aqueous_carbonate_source(
    species: Sequence[str],
    *,
    temperature_k: float = 298.15,
    pka1: float | None = None,
    pka2: float | None = None,
    pkw: float | None = None,
    species_aliases: Mapping[str, str] | None = None,
    include_water_autoionization: bool = True,
    rate_scale: float = 1.0,
    forward_rate_constants: str = "package",
    forward_rate_overrides: Mapping[str, float] | None = None,
    activity_coupled: bool = True,
    steric_volumes_m3_per_mol: Sequence[float] | None = None,
    charges: Sequence[float] | None = None,
    davies_ionic_strength_activity: bool = False,
    setschenow_co2_l_mol: float = 0.0,
    water_activity_convention: Literal["unity", "lattice"] = "unity",
) -> Callable[[jax.Array], jax.Array]:
    """Build a pure-JAX aqueous carbonate/water homogeneous buffer reaction source.

    By default (``activity_coupled=True``) the returned source evaluates the
    mass-action laws on steric activities ``a_i = gamma_steric * c_i`` so that
    homogeneous equilibria obey ``prod_i a_i^nu_i = K_eq`` consistently with the
    Bikerman steric chemical potential used in the Nernst--Planck flux
    (zero-flux detailed balance; ``gamma_steric^2 c_H+ c_OH- = K_w`` for water).
    The steric factor engages as soon as ``steric_volumes_m3_per_mol`` (or the
    model-side ``ion_diameters_m`` through
    ``PoissonNernstPlanckModel(activity_coupled_equilibria=True)``, which wraps
    any un-marked source itself) provides the lattice-gas volumes; without
    volumes the returned source is plain concentration mass action.

    Optional concentrated-electrolyte corrections (ablation study switches):

    * ``davies_ionic_strength_activity`` applies Davies electrostatic activity
      coefficients ``log10(gamma_d_i) = -A z_i^2 (sqrt(I)/(1+sqrt(I)) - 0.3 I)``
      to charged species; requires ``charges`` and ``steric_volumes_m3_per_mol``.
    * ``setschenow_co2_l_mol`` applies a Setschenow salting-out correction
      ``a_CO2 = gamma_steric * c_CO2 * 10^(-k_s I)`` (k_s in L/mol, I in mol/L).
    * ``water_activity_convention="lattice"`` treats the solvent as a lattice
      component with ``a_H2O = 1 - theta``, rescaling the water autoionization
      forward rate to ``k_f3 * a_H2O`` (CatINT uses the solute-excess
      ``a_H2O = 1`` convention, which is the default ``"unity"``).

    Sources built with an explicit steric coupling are marked with
    ``_hetkin_activity_coupled = True`` so
    :class:`~hetkin.electrochem.poisson_nernst_planck.PoissonNernstPlanckModel`
    never applies its own gamma factor twice.
    """
    rules = carbonate_buffer_rules(
        species,
        temperature_k=temperature_k,
        pka1=pka1,
        pka2=pka2,
        pkw=pkw,
        species_aliases=species_aliases,
        include_water_autoionization=include_water_autoionization,
        rate_scale=rate_scale,
        forward_rate_constants=forward_rate_constants,
        forward_rate_overrides=forward_rate_overrides,
    )
    volumes: Sequence[float] = (
        steric_volumes_m3_per_mol if steric_volumes_m3_per_mol is not None else ()
    )
    needs_gamma = bool(volumes) and any(float(v) > 0.0 for v in volumes)
    if davies_ionic_strength_activity and charges is None:
        raise ValueError("davies_ionic_strength_activity requires charges")
    if (water_activity_convention == "lattice" or setschenow_co2_l_mol != 0.0) and not needs_gamma:
        raise ValueError(
            "water_activity_convention='lattice' and setschenow_co2_l_mol require "
            "steric_volumes_m3_per_mol"
        )
    if not (activity_coupled and needs_gamma):
        return make_homogeneous_reaction_source(species, rules)

    sp_idx = {str(name): i for i, name in enumerate(species)}
    n_sp = len(species)
    v_arr = np.asarray([float(v) for v in volumes], dtype=float)
    z_arr = (
        np.asarray([float(z) for z in charges], dtype=float)
        if charges is not None
        else np.zeros((n_sp,), dtype=float)
    )
    davies_on = bool(davies_ionic_strength_activity)
    setschenow = float(setschenow_co2_l_mol)
    lattice_water = water_activity_convention == "lattice"
    co2_idx = sp_idx.get("CO2")
    water_rule_idx: int | None = None
    for r_idx, rule in enumerate(rules):
        if not rule.reactants and len(rule.products) == 2:  # H2O <=> H+ + OH-
            water_rule_idx = r_idx
            break
    if lattice_water and water_rule_idx is None:
        raise ValueError("water_activity_convention='lattice' requires water autoionization rule")

    base_source = make_homogeneous_reaction_source(species, rules)

    def _activity_coupled_source(conc: jax.Array) -> jax.Array:
        conc_arr = jnp.asarray(conc, dtype=float)
        theta = jnp.sum(conc_arr * jnp.asarray(v_arr, dtype=float)[None, :], axis=1)
        log_free = smooth_steric_log_free_fraction(theta)
        gamma_st = jnp.exp(-log_free)
        acts = conc_arr * gamma_st[:, None]
        if davies_on or setschenow != 0.0:
            ionic_M = 0.5 * jnp.sum(conc_arr * (z_arr[None, :] ** 2), axis=1) / 1000.0
            if davies_on:
                temp = float(temperature_k)
                dav_a = _DAVIES_A_298 * (298.15 / temp) ** 1.5
                sqrt_i = jnp.sqrt(ionic_M)
                log_gd = (
                    -dav_a
                    * (z_arr[None, :] ** 2)
                    * (sqrt_i[:, None] / (1.0 + sqrt_i[:, None]) - 0.3 * ionic_M[:, None])
                )
                acts = acts * jnp.power(10.0, log_gd)
            if setschenow != 0.0 and co2_idx is not None:
                salting = jnp.power(10.0, -setschenow * ionic_M)
                acts = acts.at[:, co2_idx].multiply(salting)
        if lattice_water:
            a_h2o = jnp.exp(log_free)
            rates = _lattice_water_rates(acts, a_h2o, water_rule_idx)
            return rates
        return base_source(acts)

    def _lattice_water_rates(acts: jax.Array, a_h2o: jax.Array, wr_idx: int | None) -> jax.Array:
        safe_a = jnp.maximum(acts, 0.0)
        rates_sum = jnp.zeros_like(acts)
        for r_idx, rule in enumerate(rules):
            kf = float(rule.kf)
            kr = float(rule.kr)
            fwd = jnp.ones((acts.shape[0],), dtype=float)
            rev = jnp.ones((acts.shape[0],), dtype=float)
            for sp_name, sto in rule.reactants:
                fwd = fwd * jnp.power(safe_a[:, sp_idx[sp_name]], max(float(sto), 1.0))
            for sp_name, sto in rule.products:
                rev = rev * jnp.power(safe_a[:, sp_idx[sp_name]], max(float(sto), 1.0))
            kf_col = jnp.full((acts.shape[0],), kf, dtype=float)
            if lattice_water and r_idx == wr_idx:
                # H2O <=> H+ + OH- with solvent activity a_H2O = 1 - theta:
                # net rate = kf * a_H2O * (...) - kr * a_H * a_OH
                kf_col = kf_col * a_h2o
            rate = kf_col * fwd - kr * rev
            for sp_name, sto in rule.reactants:
                rates_sum = rates_sum.at[:, sp_idx[sp_name]].add(-float(sto) * rate)
            for sp_name, sto in rule.products:
                rates_sum = rates_sum.at[:, sp_idx[sp_name]].add(float(sto) * rate)
        return rates_sum

    coupled = _activity_coupled_source
    coupled._hetkin_activity_coupled = True  # type: ignore[attr-defined]
    return coupled


@dataclass(frozen=True)
class FaradaicFluxRule:
    """Stoichiometric mapping from a half-reaction current density to boundary flux.

    Parameters
    ----------
    species_stoichiometry:
        Electrolyte boundary-layer species stoichiometric coefficients defined
        with positive values for species produced at the cathode and injected
        into the electrolyte (e.g. ``{"OH-": 2.0}``) and negative values for
        reactants consumed at the cathode (e.g. ``{"CO2": -1.0}``).
    electrons:
        Positive integer number of electrons transferred per reaction turnover.
    name:
        Optional human-readable label for the reaction product/pathway.
    """

    species_stoichiometry: Mapping[str, float]
    electrons: int
    name: str = ""

    def __post_init__(self) -> None:
        if int(self.electrons) <= 0:
            raise ValueError(f"electrons must be a positive integer, got {self.electrons}")
        if not self.species_stoichiometry:
            raise ValueError("species_stoichiometry must not be empty")
        for sp, coeff in self.species_stoichiometry.items():
            if not math.isfinite(float(coeff)):
                raise ValueError(f"Non-finite stoichiometry coefficient for {sp!r}: {coeff}")


@dataclass(frozen=True)
class MicroenvironmentResult:
    """Result of solving 1D electrolyte/GDE microenvironment from currents or FEs."""

    surface_fluxes_mol_m2_s: jax.Array
    partial_currents_a_cm2: dict[str, float]
    total_current_a_cm2: float
    species: tuple[str, ...]
    grid: jax.Array
    concentrations: jax.Array
    surface_concentrations: jax.Array
    surface_activities: jax.Array
    transport_solution: BoundaryLayerSteadySolution | PNPSteadySolution
    local_ph: float | None = None
    boundary_concentrations: jax.Array | None = None  # (n_species,) extrapolated to x=0+
    boundary_activities: jax.Array | None = None  # gamma(0+) * c(0+) single-ion activities
    boundary_local_ph: float | None = None  # pH on the exact x=0+ boundary
    boundary_steric_fraction: float | None = None  # packing fraction at x=0+
    potentials_v: jax.Array | None = None
    phi_ohp_v: float | None = None
    surface_charge_c_m2: float | None = None
    stern_electric_field_v_m: float | None = None
    steric_fraction_surface: float | None = None
    interfacial_pressures_bar: dict[str, float] | None = None
    gdl_positions_m: jax.Array | None = None
    gdl_pressures_bar: dict[str, jax.Array] | None = None
    gdl_fluxes_mol_m2_s: dict[str, float] | None = None


def _compute_local_ph(
    transport: BoundaryLayer | PoissonNernstPlanckModel,
    surface_activities: jax.Array,
    ph_species: str | None,
    ph_reference_mol_m3: float,
) -> float | None:
    chosen = ph_species
    if chosen is None:
        if isinstance(transport, PoissonNernstPlanckModel) and transport.ph_species is not None:
            chosen = transport.ph_species
        elif "OH-" in transport.species:
            chosen = "OH-"
        elif "H+" in transport.species:
            chosen = "H+"
    if chosen is None:
        return None
    if chosen not in {"OH-", "H+"}:
        raise ValueError(f"ph_species must be 'OH-' or 'H+', got {chosen!r}")
    idx = transport.species.index(chosen)
    molar = max(float(surface_activities[idx]) / float(ph_reference_mol_m3), 1.0e-14)
    if chosen == "OH-":
        return water_pkw(float(transport.temperature_k)) + math.log10(molar)
    return -math.log10(molar)


def partial_currents_to_surface_fluxes(
    transport_species: Sequence[str],
    rules: Mapping[str, FaradaicFluxRule],
    partial_currents_a_cm2: Mapping[str, float],
    *,
    current_sign_convention: Literal["magnitude", "cathodic_negative"] = "magnitude",
) -> jax.Array:
    """Convert per-pathway current densities (``A cm^-2``) to boundary fluxes ``(mol m^-2 s^-1)``."""
    if current_sign_convention not in {"magnitude", "cathodic_negative"}:
        raise ValueError("current_sign_convention must be 'magnitude' or 'cathodic_negative'")
    sp_to_idx = {str(name): idx for idx, name in enumerate(transport_species)}
    flux = np.zeros((len(transport_species),), dtype=float)
    for pathway, current_val in partial_currents_a_cm2.items():
        if pathway not in rules:
            raise ValueError(f"Unknown pathway {pathway!r}; expected one of {tuple(rules)}")
        rule = rules[pathway]
        j_val = float(current_val)
        if not math.isfinite(j_val):
            raise ValueError(f"Non-finite partial current for {pathway!r}: {current_val}")
        j_eff = abs(j_val) if current_sign_convention == "magnitude" else -j_val
        rate_mol_m2_s = (j_eff * 1.0e4) / (float(rule.electrons) * FARADAY)
        for sp_name, nu in rule.species_stoichiometry.items():
            if sp_name not in sp_to_idx:
                raise ValueError(
                    f"Pathway {pathway!r} references unknown species {sp_name!r}; "
                    f"transport species={tuple(transport_species)}"
                )
            flux[sp_to_idx[sp_name]] -= float(nu) * rate_mol_m2_s
    return jnp.asarray(flux, dtype=float)


def faradaic_efficiencies_to_surface_fluxes(
    transport_species: Sequence[str],
    rules: Mapping[str, FaradaicFluxRule],
    *,
    total_current_a_cm2: float,
    faradaic_efficiencies: Mapping[str, float],
    validate_fe_sum: bool = True,
    current_sign_convention: Literal["magnitude", "cathodic_negative"] = "magnitude",
) -> tuple[jax.Array, dict[str, float]]:
    """Convert total current density and Faradaic efficiencies to surface fluxes."""
    j_tot = float(total_current_a_cm2)
    if not math.isfinite(j_tot):
        raise ValueError(f"total_current_a_cm2 must be finite, got {total_current_a_cm2}")
    fe_sum = 0.0
    partial: dict[str, float] = {}
    for pathway, fe_val in faradaic_efficiencies.items():
        fe_f = float(fe_val)
        if not math.isfinite(fe_f) or fe_f < 0.0:
            raise ValueError(f"Faradaic efficiency for {pathway!r} must be >= 0, got {fe_val}")
        fe_sum += fe_f
        partial[pathway] = j_tot * fe_f
    if validate_fe_sum and fe_sum > 1.0 + 1.0e-6:
        raise ValueError(
            f"Sum of Faradaic efficiencies exceeds 1.0 (got {fe_sum:.6f}); "
            "pass validate_fe_sum=False to override"
        )
    flux = partial_currents_to_surface_fluxes(
        transport_species,
        rules,
        partial,
        current_sign_convention=current_sign_convention,
    )
    return flux, partial


def solve_microenvironment_from_currents(
    target: BoundaryLayer | PoissonNernstPlanckModel | GasDiffusionElectrodeModel,
    *,
    rules: Mapping[str, FaradaicFluxRule],
    partial_currents_a_cm2: Mapping[str, float] | None = None,
    total_current_a_cm2: float | None = None,
    faradaic_efficiencies: Mapping[str, float] | None = None,
    electrode_potential_v: float | None = None,
    current_sign_convention: Literal["magnitude", "cathodic_negative"] = "magnitude",
    validate_fe_sum: bool = True,
    ph_species: str | None = None,
    ph_reference_mol_m3: float = 1000.0,
    initial_concentrations: jax.Array | None = None,
    max_iterations: int = 120,
    tolerance: float = 1.0e-8,
) -> MicroenvironmentResult:
    """Solve steady 1D transport/EDL/GDE microenvironment from experimental currents or FEs."""
    if partial_currents_a_cm2 is not None and faradaic_efficiencies is not None:
        raise ValueError("Provide either partial_currents_a_cm2 or faradaic_efficiencies, not both")
    if partial_currents_a_cm2 is None and faradaic_efficiencies is None:
        raise ValueError("Specify either partial_currents_a_cm2 or faradaic_efficiencies")

    gde_target: GasDiffusionElectrodeModel | None
    if isinstance(target, GasDiffusionElectrodeModel):
        gde_target = target
        transport = gde_target.boundary_layer
    else:
        gde_target = None
        transport = target
    if not isinstance(transport, (BoundaryLayer, PoissonNernstPlanckModel)):
        raise TypeError(
            "target must be BoundaryLayer, PoissonNernstPlanckModel, or GasDiffusionElectrodeModel"
        )

    if partial_currents_a_cm2 is not None:
        partial = {str(k): float(v) for k, v in partial_currents_a_cm2.items()}
        flux_vec = partial_currents_to_surface_fluxes(
            transport.species,
            rules,
            partial,
            current_sign_convention=current_sign_convention,
        )
        total_j = float(sum(partial.values()))
    else:
        if total_current_a_cm2 is None:
            raise ValueError("total_current_a_cm2 is required with faradaic_efficiencies")
        assert faradaic_efficiencies is not None
        flux_vec, partial = faradaic_efficiencies_to_surface_fluxes(
            transport.species,
            rules,
            total_current_a_cm2=total_current_a_cm2,
            faradaic_efficiencies=faradaic_efficiencies,
            validate_fe_sum=validate_fe_sum,
            current_sign_convention=current_sign_convention,
        )
        total_j = float(total_current_a_cm2)

    sup_k_tuple: tuple[float, ...] | None = None
    sup_c_tuple: tuple[float, ...] | None = None
    if gde_target is not None:
        _, k_eff, c_eq_feed = gde_target.effective_supply_parameters(
            temperature_k=float(transport.temperature_k)
        )
        sup_k_tuple = tuple(float(k_eff.get(sp, 0.0)) for sp in transport.species)
        sup_c_tuple = tuple(float(c_eq_feed.get(sp, 0.0)) for sp in transport.species)

    sol: BoundaryLayerSteadySolution | PNPSteadySolution
    if isinstance(transport, PoissonNernstPlanckModel):
        effective_pnp = (
            replace(
                transport,
                surface_supply_conductances=sup_k_tuple,
                surface_supply_concentrations=sup_c_tuple,
            )
            if sup_k_tuple is not None and sup_c_tuple is not None
            else transport
        )
        pnp_sol = effective_pnp.solve_steady_state(
            surface_fluxes=flux_vec,
            electrode_potential_v=electrode_potential_v,
            initial_concentrations=initial_concentrations,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        sol = pnp_sol
        # Sample the interfacial state at the configured reaction plane (ihp/OHP).
        surf_concs = effective_pnp.reaction_plane_concentrations(pnp_sol.concentrations)
        rp_steric = float(effective_pnp.steric_fraction(surf_concs[None, :])[0])
        gamma0 = float(smooth_steric_gamma(jnp.asarray(rp_steric, dtype=float)))
        surf_act = gamma0 * surf_concs
        e_stern = float(pnp_sol.surface_charge_c_m2) / (
            _VACUUM_PERMITTIVITY_F_M
            * max(float(effective_pnp.stern_relative_permittivity), 1.0e-12)
        )
        local_ph = _compute_local_ph(
            effective_pnp,
            surf_act,
            ph_species=ph_species or effective_pnp.ph_species,
            ph_reference_mol_m3=ph_reference_mol_m3,
        )
        potentials_v: jax.Array | None = pnp_sol.potentials_v
        phi_ohp_v: float | None = float(pnp_sol.phi_ohp_v)
        sigma_val: float | None = float(pnp_sol.surface_charge_c_m2)
        e_stern_val: float | None = e_stern
        steric_surf: float | None = rp_steric
        if pnp_sol.boundary_concentrations is not None:
            bnd_concs = pnp_sol.boundary_concentrations
            bnd_steric = (
                float(pnp_sol.boundary_steric_fraction)
                if (pnp_sol.boundary_steric_fraction is not None)
                else float(effective_pnp.steric_fraction(bnd_concs[None, :])[0])
            )
            gamma_b = float(smooth_steric_gamma(jnp.asarray(bnd_steric, dtype=float)))
            bnd_act = gamma_b * bnd_concs
            bnd_ph = _compute_local_ph(
                effective_pnp,
                bnd_act,
                ph_species=ph_species or effective_pnp.ph_species,
                ph_reference_mol_m3=ph_reference_mol_m3,
            )
        else:
            bnd_concs = None
            bnd_act = None
            bnd_steric = None
            bnd_ph = None
    else:
        bl_sol = transport.solve_steady_state(
            surface_fluxes=flux_vec,
            initial_concentrations=initial_concentrations,
            tolerance=tolerance,
            max_iterations=max_iterations,
            surface_supply_conductances=sup_k_tuple,
            surface_supply_concentrations=sup_c_tuple,
        )
        sol = bl_sol
        surf_concs = bl_sol.concentrations[0]
        surf_act = surf_concs
        local_ph = _compute_local_ph(
            transport,
            surf_act,
            ph_species=ph_species,
            ph_reference_mol_m3=ph_reference_mol_m3,
        )
        potentials_v = None
        phi_ohp_v = None
        sigma_val = None
        e_stern_val = None
        steric_surf = None
        # Diffusive x=0+ extrapolation from the first cell center (no EDL state).
        face_flux = -flux_vec
        if sup_k_tuple is not None and sup_c_tuple is not None:
            face_flux = face_flux + jnp.asarray(sup_k_tuple, dtype=float) * (
                jnp.asarray(sup_c_tuple, dtype=float) - surf_concs
            )
        spacing = float(transport.thickness) / max(int(transport.n_points) - 1, 1)
        w0 = 0.5 * spacing
        diffs_arr = jnp.asarray(transport.diffusivities, dtype=float)
        bnd_concs = surf_concs + face_flux * w0 / diffs_arr if w0 > 0.0 else None
        bnd_act = bnd_concs
        bnd_steric = None
        bnd_ph = (
            _compute_local_ph(
                transport,
                cast(jax.Array, bnd_act),
                ph_species=ph_species,
                ph_reference_mol_m3=ph_reference_mol_m3,
            )
            if bnd_concs is not None
            else None
        )

    p_int: dict[str, float] | None = None
    gdl_pos: jax.Array | None = None
    gdl_press: dict[str, jax.Array] | None = None
    gdl_fluxes: dict[str, float] | None = None
    if gde_target is not None:
        gdl_fluxes, p_int = gde_target._evaluate_gdl_observables(
            surf_concs,
            temperature_k=float(transport.temperature_k),
        )
        gdl_pos, gdl_press = gde_target.gdl_pressure_profile(
            gdl_fluxes,
            temperature_k=float(transport.temperature_k),
        )

    return MicroenvironmentResult(
        surface_fluxes_mol_m2_s=flux_vec,
        partial_currents_a_cm2=partial,
        total_current_a_cm2=total_j,
        species=tuple(transport.species),
        grid=sol.grid,
        concentrations=sol.concentrations,
        surface_concentrations=surf_concs,
        surface_activities=surf_act,
        transport_solution=sol,
        local_ph=local_ph,
        boundary_concentrations=bnd_concs,
        boundary_activities=bnd_act,
        boundary_local_ph=bnd_ph,
        boundary_steric_fraction=bnd_steric,
        potentials_v=potentials_v,
        phi_ohp_v=phi_ohp_v,
        surface_charge_c_m2=sigma_val,
        stern_electric_field_v_m=e_stern_val,
        steric_fraction_surface=steric_surf,
        interfacial_pressures_bar=p_int,
        gdl_positions_m=gdl_pos,
        gdl_pressures_bar=gdl_press,
        gdl_fluxes_mol_m2_s=gdl_fluxes,
    )
