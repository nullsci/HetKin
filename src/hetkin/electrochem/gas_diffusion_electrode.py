"""Coupled 1D gas-diffusion electrode (GDE) transport and microkinetics.

Combines a multi-region porous :class:`~hetkin.transport.gas_diffusion_layer.GasDiffusionLayer`
(gas feed channel -> macroporous GDL / microporous layer) with Henry gas--liquid
dissolution equilibrium, optional catalyst--ionomer thin-film resistance,
a 1D Nernst--Planck electrolyte :class:`~hetkin.electrochem.boundary_layer.BoundaryLayer`
(with optional carbonate/acid-base homogeneous reactions), surface microkinetics,
and optional uncompensated ohmic :func:`~hetkin.electrochem.ir_drop.solve_ir_drop`
correction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core.units import GAS_CONSTANT_J
from hetkin.electrochem.boundary_layer import BoundaryLayer
from hetkin.electrochem.coupled_boundary_layer import (
    _DEFAULT_SITE_DENSITY_MOL_M2,
    CoupledBoundaryLayerModel,
    CoupledBoundaryLayerSolution,
    CoupledBoundaryLayerSteadySolution,
)
from hetkin.electrochem.ir_drop import solve_ir_drop
from hetkin.electrochem.poisson_nernst_planck import (
    CoupledEDLMicrokineticModel,
    CoupledEDLSolution,
    CoupledEDLSteadySolution,
    PoissonNernstPlanckModel,
)
from hetkin.transport.gas_diffusion_layer import GasDiffusionLayer

# Ideal gas constant expressed in bar * m^3 / (mol * K) for p_bar / (R_bar * T).
_GAS_CONSTANT_BAR_M3_PER_MOL_K = GAS_CONSTANT_J * 1.0e-5


@dataclass(frozen=True)
class GDESteadySolution:
    """Steady-state solution for a 1D gas-diffusion electrode."""

    steady_solution: CoupledBoundaryLayerSteadySolution | CoupledEDLSteadySolution
    interfacial_pressures_bar: dict[str, float]
    gdl_positions_m: jax.Array
    gdl_pressures_bar: dict[str, jax.Array]
    gdl_fluxes_mol_m2_s: dict[str, float]
    gdl_mass_transfer_coefficients_mol_m2_s_bar: dict[str, float]
    effective_supply_conductances_m_s: dict[str, float]
    interfacial_potential: float | None = None
    applied_potential: float | None = None

    @property
    def coverages(self) -> jax.Array:
        return self.steady_solution.coverages

    @property
    def concentrations(self) -> jax.Array:
        return self.steady_solution.concentrations

    @property
    def surface_concentrations(self) -> jax.Array:
        return self.steady_solution.surface_concentrations

    @property
    def local_ph(self) -> float | None:
        return self.steady_solution.local_ph

    @property
    def current_density(self) -> float | None:
        return self.steady_solution.current_density

    @property
    def converged(self) -> bool:
        return self.steady_solution.converged

    @property
    def residual_norm(self) -> float:
        return self.steady_solution.residual_norm

    @property
    def net_rates(self) -> jax.Array:
        return self.steady_solution.net_rates

    @property
    def potentials_v(self) -> jax.Array | None:
        return getattr(self.steady_solution, "potentials_v", None)

    @property
    def phi_ohp_v(self) -> float | None:
        return getattr(self.steady_solution, "phi_ohp_v", None)

    @property
    def surface_charge_c_m2(self) -> float | None:
        return getattr(self.steady_solution, "surface_charge_c_m2", None)

    @property
    def stern_electric_field_v_m(self) -> float | None:
        return getattr(self.steady_solution, "stern_electric_field_v_m", None)

    @property
    def steric_fraction_surface(self) -> float | None:
        return getattr(self.steady_solution, "steric_fraction_surface", None)

    @property
    def surface_activities(self) -> jax.Array | None:
        return getattr(self.steady_solution, "surface_activities", None)


@dataclass(frozen=True)
class GDEPolarizationResult:
    """Coupled GDE polarization curve across GDL, electrolyte BL, and iR drop.

    ``potentials`` stores the sweep coordinate requested by ``potential_basis``
    (``"applied"`` or ``"interfacial"``) so :func:`hetkin.plots.plot_coupled_polarization`
    works directly with this result.
    """

    potentials: jax.Array
    interfacial_potentials: jax.Array
    applied_potentials: jax.Array
    current_densities: jax.Array
    kinetic_current_densities: jax.Array
    limiting_current_densities: Mapping[str, float]
    rates_per_step: Mapping[str, jax.Array]
    coverages: Mapping[str, jax.Array]
    surface_concentrations: Mapping[str, jax.Array]
    concentrations: jax.Array
    grid: jax.Array
    converged: jax.Array
    temperature: float
    pH: float
    local_ph: jax.Array | None
    interfacial_pressures_bar: Mapping[str, jax.Array]
    gdl_fluxes_mol_m2_s: Mapping[str, jax.Array]
    ohmic_resistance_ohm_cm2: float
    potential_basis: Literal["applied", "interfacial"]
    electrolyte_potentials_v: jax.Array | None = None
    phi_ohp_v: jax.Array | None = None
    surface_charge_c_m2: jax.Array | None = None
    stern_electric_field_v_m: jax.Array | None = None
    steric_fraction_surface: jax.Array | None = None
    surface_activities: Mapping[str, jax.Array] | None = None


def _validate_positive_mapping(
    mapping: Mapping[str, float],
    *,
    name: str,
    allow_zero: bool = False,
    allow_inf: bool = False,
) -> None:
    for key, val in mapping.items():
        fval = float(val)
        if math.isnan(fval):
            raise ValueError(f"{name}[{key!r}] must not be NaN")
        if not allow_inf and not math.isfinite(fval):
            raise ValueError(f"{name}[{key!r}] must be finite")
        if allow_zero:
            if fval < 0.0:
                raise ValueError(f"{name}[{key!r}] must be non-negative")
        elif fval <= 0.0:
            raise ValueError(f"{name}[{key!r}] must be positive")


@dataclass(frozen=True)
class GasDiffusionElectrodeModel:
    """Self-consistent 1D gas-diffusion electrode model.

    Couples gas-phase multi-layer porous diffusion across ``gas_layer``
    (e.g., carbon fiber backing + microporous layer), Henry's-law dissolution
    and optional ionomer thin-film transport at ``x = 0``, electrochemical or
    thermal surface microkinetics, 1D Nernst--Planck ion transport with bulk
    homogeneous reactions inside ``boundary_layer``, and uncompensated cell
    resistance ``ohmic_resistance_ohm_cm2``.
    """

    gas_layer: GasDiffusionLayer
    boundary_layer: BoundaryLayer | PoissonNernstPlanckModel
    model: Any
    gas_diffusivities_m2_s: Mapping[str, float]
    henry_constants_mol_m3_bar: Mapping[str, float]
    feed_partial_pressures_bar: Mapping[str, float]
    ionomer_mass_transfer_coefficients_m_s: Mapping[str, float] | None = None
    species_mapping: Mapping[str, str] = field(default_factory=dict)
    site_density_mol_m2: float = _DEFAULT_SITE_DENSITY_MOL_M2
    activity_reference_mol_m3: float | Mapping[str, float] | None = None
    stoich_flux_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    ph_species: str | None = None
    couple_ph_to_kinetics: bool = False
    ph_reference_mol_m3: float = 1000.0
    ohmic_resistance_ohm_cm2: float = 0.0
    potential_drop_mode: Literal["stern", "full"] = "stern"
    field_dipole_coefficients: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.gas_layer.regions:
            raise ValueError("gas_layer must contain at least one TransportRegion")
        fed_keys = set(self.feed_partial_pressures_bar)
        if not fed_keys:
            raise ValueError("feed_partial_pressures_bar must contain at least one species")
        if fed_keys != set(self.gas_diffusivities_m2_s):
            raise ValueError("gas_diffusivities_m2_s keys must match feed_partial_pressures_bar")
        if fed_keys != set(self.henry_constants_mol_m3_bar):
            raise ValueError(
                "henry_constants_mol_m3_bar keys must match feed_partial_pressures_bar"
            )
        bl_set = set(self.boundary_layer.species)
        unknown_fed = sorted(fed_keys - bl_set)
        if unknown_fed:
            raise ValueError(
                f"GDL feed species {unknown_fed} not present in boundary_layer.species"
            )
        _validate_positive_mapping(
            self.feed_partial_pressures_bar,
            name="feed_partial_pressures_bar",
            allow_zero=True,
        )
        _validate_positive_mapping(
            self.gas_diffusivities_m2_s,
            name="gas_diffusivities_m2_s",
        )
        _validate_positive_mapping(
            self.henry_constants_mol_m3_bar,
            name="henry_constants_mol_m3_bar",
        )
        if self.ionomer_mass_transfer_coefficients_m_s is not None:
            unknown_film = set(self.ionomer_mass_transfer_coefficients_m_s) - fed_keys
            if unknown_film:
                raise ValueError(
                    "ionomer_mass_transfer_coefficients_m_s contains non-feed species: "
                    f"{sorted(unknown_film)}"
                )
            _validate_positive_mapping(
                self.ionomer_mass_transfer_coefficients_m_s,
                name="ionomer_mass_transfer_coefficients_m_s",
                allow_inf=True,
            )
        r_u = float(self.ohmic_resistance_ohm_cm2)
        if not math.isfinite(r_u) or r_u < 0.0:
            raise ValueError("ohmic_resistance_ohm_cm2 must be finite and non-negative")
        # Validate coupled boundary-layer topology immediately.
        _ = self.coupled_boundary_layer_model()

    def gdl_mass_transfer_coefficients(
        self, temperature_k: float | None = None
    ) -> dict[str, float]:
        """Return GDL gas conductance ``k_gdl`` in ``mol / (m^2 s bar)`` per fed species."""
        temp = float(self.boundary_layer.temperature_k if temperature_k is None else temperature_k)
        rt_bar = _GAS_CONSTANT_BAR_M3_PER_MOL_K * temp
        out: dict[str, float] = {}
        for sp, d_gas in self.gas_diffusivities_m2_s.items():
            res = sum(
                region.thickness_m * rt_bar / (region.diffusivity_multiplier * float(d_gas))
                for region in self.gas_layer.regions
            )
            out[sp] = 1.0 / res
        return out

    def effective_supply_parameters(
        self, temperature_k: float | None = None
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Return ``(k_gdl_mol_bar, k_eff_liq_m_s, c_eq_feed_mol_m3)`` per fed species."""
        k_gdl = self.gdl_mass_transfer_coefficients(temperature_k=temperature_k)
        k_eff: dict[str, float] = {}
        c_eq_feed: dict[str, float] = {}
        film_map = self.ionomer_mass_transfer_coefficients_m_s or {}
        for sp, k_g in k_gdl.items():
            henry = float(self.henry_constants_mol_m3_bar[sp])
            p_feed = float(self.feed_partial_pressures_bar[sp])
            res_liq = henry / k_g
            k_film = film_map.get(sp)
            if k_film is not None and math.isfinite(float(k_film)):
                res_liq += 1.0 / float(k_film)
            k_eff[sp] = 1.0 / res_liq
            c_eq_feed[sp] = henry * p_feed
        return k_gdl, k_eff, c_eq_feed

    def _resolved_activity_reference(self) -> float | dict[str, float]:
        if self.activity_reference_mol_m3 is None:
            refs: dict[str, float] = {
                sp: float(val) for sp, val in self.henry_constants_mol_m3_bar.items()
            }
            for sp in self.species_mapping:
                refs.setdefault(sp, 1000.0)
            return refs
        if isinstance(self.activity_reference_mol_m3, Mapping):
            return {k: float(v) for k, v in self.activity_reference_mol_m3.items()}
        return float(self.activity_reference_mol_m3)

    def coupled_boundary_layer_model(
        self, temperature_k: float | None = None
    ) -> CoupledBoundaryLayerModel | CoupledEDLMicrokineticModel:
        """Build the underlying coupled BL or EDL model with GDL surface Robin feed."""
        _, k_eff, c_eq_feed = self.effective_supply_parameters(temperature_k=temperature_k)
        sup_k = tuple(float(k_eff.get(sp, 0.0)) for sp in self.boundary_layer.species)
        sup_c = tuple(float(c_eq_feed.get(sp, 0.0)) for sp in self.boundary_layer.species)
        if isinstance(self.boundary_layer, PoissonNernstPlanckModel):
            return CoupledEDLMicrokineticModel(
                edl_transport=self.boundary_layer,
                model=self.model,
                species_mapping=self.species_mapping,
                site_density_mol_m2=self.site_density_mol_m2,
                activity_reference_mol_m3=self._resolved_activity_reference(),
                stoich_flux_weights=self.stoich_flux_weights,
                ph_species=self.ph_species,
                couple_ph_to_kinetics=self.couple_ph_to_kinetics,
                ph_reference_mol_m3=self.ph_reference_mol_m3,
                potential_drop_mode=self.potential_drop_mode,
                field_dipole_coefficients=self.field_dipole_coefficients,
                surface_supply_conductances=sup_k,
                surface_supply_concentrations=sup_c,
            )
        return CoupledBoundaryLayerModel(
            boundary_layer=self.boundary_layer,
            model=self.model,
            species_mapping=self.species_mapping,
            site_density_mol_m2=self.site_density_mol_m2,
            activity_reference_mol_m3=self._resolved_activity_reference(),
            stoich_flux_weights=self.stoich_flux_weights,
            ph_species=self.ph_species,
            couple_ph_to_kinetics=self.couple_ph_to_kinetics,
            ph_reference_mol_m3=self.ph_reference_mol_m3,
            surface_supply_conductances=sup_k,
            surface_supply_concentrations=sup_c,
        )

    def gdl_pressure_profile(
        self,
        fluxes_mol_m2_s: Mapping[str, float],
        *,
        temperature_k: float | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Reconstruct 1D piecewise-linear partial pressures across GDL regions to ``x=0``."""
        temp = float(self.boundary_layer.temperature_k if temperature_k is None else temperature_k)
        rt_bar = _GAS_CONSTANT_BAR_M3_PER_MOL_K * temp
        positions = [-sum(float(region.thickness_m) for region in self.gas_layer.regions)]
        for region in self.gas_layer.regions:
            positions.append(positions[-1] + float(region.thickness_m))
        positions[-1] = 0.0

        pressures: dict[str, jax.Array] = {}
        for sp, p_feed in self.feed_partial_pressures_bar.items():
            d_gas = float(self.gas_diffusivities_m2_s[sp])
            flux = float(fluxes_mol_m2_s.get(sp, 0.0))
            vals = [float(p_feed)]
            for region in self.gas_layer.regions:
                drop = flux * region.thickness_m * rt_bar / (region.diffusivity_multiplier * d_gas)
                vals.append(max(vals[-1] - drop, 0.0))
            pressures[sp] = jnp.asarray(vals, dtype=float)
        return jnp.asarray(positions, dtype=float), pressures

    def _evaluate_gdl_observables(
        self,
        surface_concs: jax.Array,
        *,
        temperature_k: float,
    ) -> tuple[dict[str, float], dict[str, float]]:
        k_gdl, k_eff, c_eq_feed = self.effective_supply_parameters(temperature_k=temperature_k)
        fluxes: dict[str, float] = {}
        p_int: dict[str, float] = {}
        bl_species = self.boundary_layer.species
        for sp, p_feed in self.feed_partial_pressures_bar.items():
            b_idx = bl_species.index(sp)
            c0 = float(surface_concs[b_idx])
            flux = float(k_eff[sp]) * (float(c_eq_feed[sp]) - c0)
            fluxes[sp] = flux
            p_int[sp] = max(float(p_feed) - flux / float(k_gdl[sp]), 0.0)
        return fluxes, p_int

    def integrate(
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
    ) -> CoupledBoundaryLayerSolution | CoupledEDLSolution:
        """Integrate coupled GDE + 1D electrolyte transient dynamics."""
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        coupled_bl = self.coupled_boundary_layer_model(temperature_k=resolved_t)
        return coupled_bl.integrate_coupled(
            final_time=final_time,
            num_points=num_points,
            potential=potential,
            pH=pH,
            temperature=resolved_t,
            initial_coverages=initial_coverages,
            initial_concentrations=initial_concentrations,
            n_electrons=n_electrons,
        )

    def solve_steady_state(
        self,
        *,
        potential: float | None = None,
        applied_potential: float | None = None,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array | None = None,
        ohmic_resistance_ohm_cm2: float | None = None,
        warmup_time_s: float | None = None,
        max_iterations: int = 100,
        tolerance: float = 1.0e-9,
    ) -> GDESteadySolution:
        """Solve 1D GDE steady state at fixed interfacial or applied potential."""
        if potential is not None and applied_potential is not None:
            raise ValueError(
                "Specify either potential (interfacial) or applied_potential, not both"
            )
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        r_u = float(
            self.ohmic_resistance_ohm_cm2
            if ohmic_resistance_ohm_cm2 is None
            else ohmic_resistance_ohm_cm2
        )
        if not math.isfinite(r_u) or r_u < 0.0:
            raise ValueError("ohmic_resistance_ohm_cm2 must be finite and non-negative")

        coupled_bl = self.coupled_boundary_layer_model(temperature_k=resolved_t)
        if applied_potential is not None and r_u > 0.0:
            if n_electrons is None:
                raise ValueError(
                    "n_electrons is required when solving applied_potential with non-zero iR drop"
                )

            def _current_a_m2(u_surf: float) -> float:
                trial = coupled_bl.solve_coupled_steady_state(
                    potential=u_surf,
                    pH=pH,
                    temperature=resolved_t,
                    initial_coverages=initial_coverages,
                    initial_concentrations=initial_concentrations,
                    n_electrons=n_electrons,
                    warmup_time_s=warmup_time_s,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                )
                assert trial.current_density is not None
                return float(trial.current_density) * 1.0e4

            ir_sol = solve_ir_drop(
                applied_potential_v=float(applied_potential),
                uncompensated_resistance_ohm_m2=r_u * 1.0e-4,
                total_current_density=_current_a_m2,
                initial_surface_potential_v=float(applied_potential),
            )
            u_surf: float | None = float(ir_sol.surface_potential_v)
        elif applied_potential is not None:
            u_surf = float(applied_potential)
        elif potential is not None:
            u_surf = float(potential)
        else:
            raw_u = getattr(self.model, "potential", None)
            u_surf = None if raw_u is None else float(raw_u)

        steady = coupled_bl.solve_coupled_steady_state(
            potential=u_surf,
            pH=pH,
            temperature=resolved_t,
            initial_coverages=initial_coverages,
            initial_concentrations=initial_concentrations,
            n_electrons=n_electrons,
            warmup_time_s=warmup_time_s,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        u_app = applied_potential
        if u_app is None and u_surf is not None:
            u_app = (
                u_surf if steady.current_density is None else u_surf + steady.current_density * r_u
            )

        k_gdl, k_eff, _ = self.effective_supply_parameters(temperature_k=resolved_t)
        fluxes, p_int = self._evaluate_gdl_observables(
            steady.surface_concentrations, temperature_k=resolved_t
        )
        gdl_pos, gdl_press = self.gdl_pressure_profile(fluxes, temperature_k=resolved_t)
        return GDESteadySolution(
            steady_solution=steady,
            interfacial_pressures_bar=p_int,
            gdl_positions_m=gdl_pos,
            gdl_pressures_bar=gdl_press,
            gdl_fluxes_mol_m2_s=fluxes,
            gdl_mass_transfer_coefficients_mol_m2_s_bar=k_gdl,
            effective_supply_conductances_m_s=k_eff,
            interfacial_potential=u_surf,
            applied_potential=None if u_app is None else float(u_app),
        )

    def polarization_sweep(
        self,
        potentials: Sequence[float] | jax.Array,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        ohmic_resistance_ohm_cm2: float | None = None,
        potential_basis: Literal["applied", "interfacial"] = "applied",
        max_iterations: int = 120,
        tolerance: float = 1.0e-9,
    ) -> GDEPolarizationResult:
        """Sweep potentials across coupled GDE, electrolyte BL, and ohmic resistance."""
        if potential_basis not in {"applied", "interfacial"}:
            raise ValueError(
                f"potential_basis must be 'applied' or 'interfacial', got {potential_basis!r}"
            )
        u_input = np.asarray(potentials, dtype=float)
        if u_input.ndim != 1 or u_input.size == 0:
            raise ValueError("potentials must be a non-empty 1D sequence")
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        r_u = float(
            self.ohmic_resistance_ohm_cm2
            if ohmic_resistance_ohm_cm2 is None
            else ohmic_resistance_ohm_cm2
        )
        if not math.isfinite(r_u) or r_u < 0.0:
            raise ValueError("ohmic_resistance_ohm_cm2 must be finite and non-negative")

        coupled_bl = self.coupled_boundary_layer_model(temperature_k=resolved_t)
        if potential_basis == "interfacial" or r_u == 0.0:
            u_int_np = u_input
        else:
            solved_surf: list[float] = []
            seed_theta = initial_coverages
            seed_conc = initial_concentrations
            guess_u = float(u_input[0])
            for u_app_val in u_input:
                u_target = float(u_app_val)

                def _current_a_m2(
                    u_surf: float,
                    th_seed: Any = seed_theta,
                    c_seed: Any = seed_conc,
                ) -> float:
                    sol = coupled_bl.solve_coupled_steady_state(
                        potential=u_surf,
                        pH=pH,
                        temperature=resolved_t,
                        initial_coverages=th_seed,
                        initial_concentrations=c_seed,
                        n_electrons=n_electrons,
                        max_iterations=max_iterations,
                        tolerance=tolerance,
                    )
                    assert sol.current_density is not None
                    return float(sol.current_density) * 1.0e4

                ir_res = solve_ir_drop(
                    applied_potential_v=u_target,
                    uncompensated_resistance_ohm_m2=r_u * 1.0e-4,
                    total_current_density=_current_a_m2,
                    initial_surface_potential_v=guess_u,
                )
                u_s = float(ir_res.surface_potential_v)
                solved_surf.append(u_s)
                accepted = coupled_bl.solve_coupled_steady_state(
                    potential=u_s,
                    pH=pH,
                    temperature=resolved_t,
                    initial_coverages=seed_theta,
                    initial_concentrations=seed_conc,
                    n_electrons=n_electrons,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                )
                if accepted.converged:
                    seed_theta = accepted.adsorbate_coverages
                    seed_conc = accepted.concentrations
                    guess_u = u_s
            u_int_np = np.asarray(solved_surf, dtype=float)

        pol = coupled_bl.coupled_polarization_sweep(
            jnp.asarray(u_int_np, dtype=float),
            n_electrons=n_electrons,
            pH=pH,
            temperature=resolved_t,
            initial_coverages=initial_coverages,
            initial_concentrations=initial_concentrations,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        u_int_arr = pol.potentials
        u_app_arr = u_int_arr + pol.current_densities * r_u
        display_u = u_app_arr if potential_basis == "applied" else u_int_arr

        k_gdl, k_eff, c_eq_feed = self.effective_supply_parameters(temperature_k=resolved_t)
        p_int_map: dict[str, jax.Array] = {}
        flux_map: dict[str, jax.Array] = {}
        for sp, p_feed in self.feed_partial_pressures_bar.items():
            c_surf_seq = jnp.asarray(pol.surface_concentrations[sp], dtype=float)
            flux_seq = float(k_eff[sp]) * (float(c_eq_feed[sp]) - c_surf_seq)
            flux_map[sp] = flux_seq
            p_int_map[sp] = jnp.maximum(float(p_feed) - flux_seq / float(k_gdl[sp]), 0.0)

        return GDEPolarizationResult(
            potentials=display_u,
            interfacial_potentials=u_int_arr,
            applied_potentials=u_app_arr,
            current_densities=pol.current_densities,
            kinetic_current_densities=pol.kinetic_current_densities,
            limiting_current_densities=pol.limiting_current_densities,
            rates_per_step=pol.rates_per_step,
            coverages=pol.coverages,
            surface_concentrations=pol.surface_concentrations,
            concentrations=pol.concentrations,
            grid=pol.grid,
            converged=pol.converged,
            temperature=pol.temperature,
            pH=pol.pH,
            local_ph=pol.local_ph,
            interfacial_pressures_bar=p_int_map,
            gdl_fluxes_mol_m2_s=flux_map,
            ohmic_resistance_ohm_cm2=r_u,
            potential_basis=potential_basis,
            electrolyte_potentials_v=getattr(pol, "electrolyte_potentials_v", None),
            phi_ohp_v=getattr(pol, "phi_ohp_v", None),
            surface_charge_c_m2=getattr(pol, "surface_charge_c_m2", None),
            stern_electric_field_v_m=getattr(pol, "stern_electric_field_v_m", None),
            steric_fraction_surface=getattr(pol, "steric_fraction_surface", None),
            surface_activities=getattr(pol, "surface_activities", None),
        )
