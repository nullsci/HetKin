"""Coupled 1D electrochemical boundary-layer transport and surface microkinetics.

Couples a 1D :class:`~hetkin.electrochem.boundary_layer.BoundaryLayer`
(Nernst--Planck diffusion--migration, optional homogeneous bulk reactions, and
Dirichlet or Robin Sherwood bulk boundary conditions) with a heterogeneous or
electrochemical :class:`~hetkin.meanfield.model.MicrokineticModel`.

Also provides :class:`BoundaryLayerComponent` and
:class:`CoupledBoundaryLayerComponent` implementing the canonical
:class:`~hetkin.core.components.PhysicsComponent` protocol for
:class:`~hetkin.compile.runtime_graph.CompiledRuntimeGraph` and ``run_coupled``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, cast

from diffrax import Kvaerno5, ODETerm, PIDController, SaveAt, diffeqsolve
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
from hetkin.electrochem.boundary_layer import (
    BoundaryLayer,
    _compute_boundary_layer_source_terms,
)
from hetkin.electrochem.poisson_nernst_planck import water_pkw

_DEFAULT_SITE_DENSITY_MOL_M2 = 1.0e15 * 1.0e4 / _AVOGADRO
_COUPLED_BL_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_COUPLED_BL_SS_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_COUPLED_SCAN_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)


@dataclass(frozen=True)
class CoupledBoundaryLayerSolution:
    """Transient trajectory of a coupled surface microkinetics + 1D boundary layer."""

    times: jax.Array
    coverages: jax.Array  # (n_time, n_surface_species)
    surface_species: tuple[str, ...]
    concentrations: jax.Array  # (n_time, n_points, n_bl_species)
    grid: jax.Array  # (n_points,)
    bl_species: tuple[str, ...]
    surface_concentrations: jax.Array  # (n_time, n_bl_species)
    surface_partial_pressures: jax.Array  # (n_time, n_gas)
    net_rates: jax.Array  # (n_time, n_rxn)
    reaction_labels: tuple[str, ...]
    current_densities: jax.Array | None = None
    local_ph: jax.Array | None = None


@dataclass(frozen=True)
class CoupledBoundaryLayerSteadySolution:
    """Steady-state solution of coupled surface microkinetics + 1D transport."""

    coverages: jax.Array  # (n_surface_species,)
    adsorbate_coverages: jax.Array  # (n_adsorbates,)
    surface_species: tuple[str, ...]
    concentrations: jax.Array  # (n_points, n_bl_species)
    grid: jax.Array
    bl_species: tuple[str, ...]
    surface_concentrations: jax.Array
    surface_partial_pressures: jax.Array
    surface_fluxes: jax.Array
    net_rates: jax.Array
    reaction_labels: tuple[str, ...]
    residual_norm: float
    converged: bool
    current_density: float | None = None
    local_ph: float | None = None


@dataclass(frozen=True)
class CoupledPolarizationResult:
    """Coupled polarization curve including transport limitation and local pH."""

    potentials: jax.Array
    current_densities: jax.Array
    kinetic_current_densities: jax.Array
    limiting_current_densities: Mapping[str, float]
    rates_per_step: Mapping[str, jax.Array]
    coverages: Mapping[str, jax.Array]
    surface_concentrations: Mapping[str, jax.Array]
    concentrations: jax.Array  # (n_pot, n_points, n_bl_species)
    grid: jax.Array
    converged: jax.Array
    temperature: float
    pH: float
    local_ph: jax.Array | None = None


def _get_jitted_coupled_bl_integrator(
    cache_key: tuple[Any, ...],
    *,
    rhs_fn: Callable[[Any, jax.Array, tuple[Any, ...]], jax.Array],
    num_times: int,
    tracked_objects: tuple[Any, ...] = (),
) -> Any:
    cached = _COUPLED_BL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    term = ODETerm(rhs_fn)
    solver = Kvaerno5()
    controller = PIDController(rtol=1.0e-7, atol=1.0e-9)

    @jax.jit
    def _solve(
        y0: jax.Array,
        t1: jax.Array,
        dt0: jax.Array,
        save_ts: jax.Array,
        args: tuple[Any, ...],
    ) -> jax.Array:
        sol = diffeqsolve(
            term,
            solver=solver,
            t0=0.0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            args=args,
            stepsize_controller=controller,
            max_steps=200_000,
            saveat=SaveAt(ts=save_ts),
        )
        return cast(jax.Array, sol.ys)

    _COUPLED_BL_CACHE.set(cache_key, _solve, tracked_objects=tracked_objects)
    del num_times
    return _solve


@dataclass(frozen=True)
class CoupledBoundaryLayerModel:
    """Couple surface microkinetics directly to a 1D electrolyte boundary layer.

    At every spatial and temporal integration step:

    * Interfacial species concentrations ``c_i(x=0)`` set the effective partial
      pressures / activities entering the microkinetic model via
      ``p_surf = c(0) / activity_reference_mol_m3``.
    * Net surface consumption fluxes ``J_i = -Gamma * sum_r w_{i,r} * r_r``
      drive the surface face boundary condition of the 1D Nernst--Planck
      domain (matching :meth:`BoundaryLayer.source_terms` positive-consumption
      sign convention).
    * When ``ph_species`` and ``couple_ph_to_kinetics`` are enabled on an
      :class:`~hetkin.electrochem.model.ElectrochemicalMicrokineticModel`,
      interfacial pH from ``c(0, ph_species)`` dynamically shifts electrochemical
      reaction barriers.
    """

    boundary_layer: BoundaryLayer
    model: Any
    species_mapping: Mapping[str, str] = field(default_factory=dict)
    site_density_mol_m2: float = _DEFAULT_SITE_DENSITY_MOL_M2
    activity_reference_mol_m3: float | Mapping[str, float] = 1000.0
    stoich_flux_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    ph_species: str | None = None
    couple_ph_to_kinetics: bool = False
    ph_reference_mol_m3: float = 1000.0
    surface_supply_conductances: tuple[float, ...] | None = None
    surface_supply_concentrations: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if float(self.site_density_mol_m2) <= 0.0:
            raise ValueError("site_density_mol_m2 must be positive")
        if float(self.ph_reference_mol_m3) <= 0.0:
            raise ValueError("ph_reference_mol_m3 must be positive")
        bl_set = set(self.boundary_layer.species)
        gas_set = set(self.model.gas_species)
        rxn_set = set(self.model.network.reaction_labels)
        for bl_sp, gas_sp in self.species_mapping.items():
            if bl_sp not in bl_set:
                raise ValueError(f"unknown boundary-layer species {bl_sp!r} in species_mapping")
            if gas_sp not in gas_set:
                raise ValueError(f"unknown model gas species {gas_sp!r} in species_mapping")
        for bl_sp, rxn_weights in self.stoich_flux_weights.items():
            if bl_sp not in bl_set:
                raise ValueError(f"unknown boundary-layer species {bl_sp!r} in stoich_flux_weights")
            for rxn_label in rxn_weights:
                if rxn_label not in rxn_set:
                    raise ValueError(
                        f"unknown reaction {rxn_label!r} in stoich_flux_weights for {bl_sp!r}"
                    )
        if self.ph_species is not None and self.ph_species not in bl_set:
            raise ValueError(f"ph_species {self.ph_species!r} is not in boundary_layer.species")
        if self.ph_species is not None and self.ph_species not in {"OH-", "H+"}:
            raise ValueError("ph_species must be 'OH-' or 'H+'")
        if (self.surface_supply_conductances is None) != (
            self.surface_supply_concentrations is None
        ):
            raise ValueError(
                "surface_supply_conductances and surface_supply_concentrations must be set together"
            )
        if (
            self.surface_supply_conductances is not None
            and self.surface_supply_concentrations is not None
        ):
            n_sp = self.boundary_layer.n_species
            if len(self.surface_supply_conductances) != n_sp:
                raise ValueError(
                    "surface_supply_conductances must match boundary_layer species length "
                    f"{n_sp}"
                )
            if len(self.surface_supply_concentrations) != n_sp:
                raise ValueError(
                    "surface_supply_concentrations must match boundary_layer species length "
                    f"{n_sp}"
                )
            if any(
                not math.isfinite(float(v)) or float(v) < 0.0
                for v in self.surface_supply_conductances
            ):
                raise ValueError("surface_supply_conductances must be finite and non-negative")
            if any(
                not math.isfinite(float(v)) or float(v) < 0.0
                for v in self.surface_supply_concentrations
            ):
                raise ValueError("surface_supply_concentrations must be finite and non-negative")

    def _surface_supply_arrays(self) -> tuple[jax.Array | None, jax.Array | None]:
        if self.surface_supply_conductances is None or self.surface_supply_concentrations is None:
            return None, None
        return (
            jnp.asarray(self.surface_supply_conductances, dtype=float),
            jnp.asarray(self.surface_supply_concentrations, dtype=float),
        )

    def _coupling_matrices(
        self,
    ) -> tuple[
        jax.Array,
        tuple[int, ...],
        tuple[int, ...],
        jax.Array,
    ]:
        """Return ``(prod_flux_from_rates, map_bl_idx, map_gas_idx, c_refs)``."""
        bl_species = self.boundary_layer.species
        gas_species = tuple(self.model.gas_species)
        rxn_labels = tuple(self.model.network.reaction_labels)
        sp_names = tuple(self.model.network.species_names)
        stoich_np = np.asarray(self.model.network.stoichiometric_matrix, dtype=float)
        rxn_to_idx = {label: idx for idx, label in enumerate(rxn_labels)}
        gamma = float(self.site_density_mol_m2)

        prod_flux = np.zeros((len(bl_species), len(rxn_labels)), dtype=float)
        for b_idx, b_name in enumerate(bl_species):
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
        for b_idx, b_name in enumerate(bl_species):
            if b_name not in self.species_mapping:
                continue
            g_name = self.species_mapping[b_name]
            ref_val = (
                float(self.activity_reference_mol_m3.get(b_name, 1000.0))
                if isinstance(self.activity_reference_mol_m3, Mapping)
                else float(self.activity_reference_mol_m3)
            )
            if ref_val <= 0.0:
                raise ValueError(f"activity reference for {b_name!r} must be positive")
            map_bl_idx.append(b_idx)
            map_gas_idx.append(gas_to_idx[g_name])
            map_refs.append(ref_val)

        return (
            jnp.asarray(prod_flux, dtype=float),
            tuple(map_bl_idx),
            tuple(map_gas_idx),
            jnp.asarray(map_refs, dtype=float),
        )

    def _bl_transport_arrays(
        self,
        temperature_k: float | jax.Array | None = None,
    ) -> tuple[float, jax.Array, jax.Array, float, jax.Array, jax.Array | None]:
        bl = self.boundary_layer
        resolved_t = bl.temperature_k if temperature_k is None else temperature_k
        diffs = jnp.asarray(bl.diffusivities, dtype=float)
        charges = jnp.asarray(bl.charges, dtype=float)
        mig = charges * diffs * FARADAY / (GAS_CONSTANT_J * resolved_t)
        bulk_c = jnp.asarray(bl.bulk_concentrations, dtype=float)
        bulk_km = (
            None
            if bl.bulk_mass_transfer_coefficients is None
            else jnp.asarray(bl.bulk_mass_transfer_coefficients, dtype=float)
        )
        return float(bl.dx), diffs, mig, float(bl._potential_gradient()), bulk_c, bulk_km

    def _local_ph_from_surface_conc(self, surface_conc: jax.Array) -> jax.Array | None:
        if self.ph_species is None:
            return None
        idx = self.boundary_layer.species.index(self.ph_species)
        molar = jnp.maximum(surface_conc[idx] / float(self.ph_reference_mol_m3), 1.0e-14)
        log10_m = jnp.log10(molar)
        if self.ph_species == "OH-":
            pkw = water_pkw(float(self.boundary_layer.temperature_k))
            return jnp.asarray(pkw, dtype=float) + log10_m
        return -log10_m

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
        bl_idx_arr = jnp.asarray(map_bl_idx, dtype=jnp.int32)
        gas_idx_arr = jnp.asarray(map_gas_idx, dtype=jnp.int32)
        mapped = jnp.maximum(surface_conc[bl_idx_arr], 0.0) / c_refs
        return base_pressures.at[gas_idx_arr].set(mapped)

    def _resolve_params_for_state(
        self,
        *,
        potential: jax.Array | float | None,
        pH: jax.Array | float | None,
        temperature: float | jax.Array,
        surface_conc: jax.Array,
        base_params: Any,
        param_treedef: Any | None = None,
    ) -> tuple[Any, jax.Array | None]:
        local_ph = self._local_ph_from_surface_conc(surface_conc)
        if self.couple_ph_to_kinetics and hasattr(self.model, "parameters_at_potential_ph"):
            resolved_ph = (
                local_ph
                if local_ph is not None
                else jnp.asarray(
                    float(getattr(self.model, "pH", 7.0) if pH is None else pH),
                    dtype=float,
                )
            )
            resolved_u = (
                jnp.asarray(float(getattr(self.model, "potential", 0.0)), dtype=float)
                if potential is None
                else jnp.asarray(potential, dtype=float)
            )
            params = self.model.parameters_at_potential_ph(
                potential=resolved_u,
                pH=resolved_ph,
                temperature=temperature,
            )
            return params, local_ph
        if param_treedef is not None:
            params = jax.tree_util.tree_unflatten(param_treedef, base_params)
        else:
            params = base_params
        return params, local_ph

    def _resolve_base_params(
        self,
        *,
        potential: float | None,
        pH: float | None,
        temperature: float,
    ) -> Any:
        if hasattr(self.model, "parameters_at_potential_ph"):
            resolved_u = getattr(self.model, "potential", 0.0) if potential is None else potential
            resolved_ph = getattr(self.model, "pH", 7.0) if pH is None else pH
            return self.model.build_runtime_parameters(
                temperature=temperature,
                potential=resolved_u,
                pH=resolved_ph,
            )
        if hasattr(self.model, "build_runtime_parameters"):
            return self.model.build_runtime_parameters(temperature=temperature)
        return self.model._resolve_kinetic_parameters(None, temperature)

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
    ) -> CoupledBoundaryLayerSolution:
        """Integrate coupled surface microkinetics + 1D boundary-layer PDEs."""
        if final_time <= 0.0:
            raise ValueError("final_time must be positive")
        if num_points < 2:
            raise ValueError("num_points must be at least 2")

        bl = self.boundary_layer
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        base_params = self._resolve_base_params(potential=potential, pH=pH, temperature=resolved_t)
        p_leaves, p_treedef = jax.tree_util.tree_flatten(base_params)
        p_tuple = tuple(p_leaves)

        theta0 = self.model._coerce_adsorbate_coverages(initial_coverages)
        conc0 = (
            bl.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        if conc0.shape != (bl.n_points, bl.n_species):
            raise ValueError(
                f"initial_concentrations must have shape {(bl.n_points, bl.n_species)}, "
                f"got {conc0.shape}"
            )

        n_ads = int(self.model.n_adsorbates)
        y0 = jnp.concatenate([theta0, jnp.reshape(conc0, (-1,))])
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        dx, diffs, mig, pot_grad, bulk_c, bulk_km = self._bl_transport_arrays(
            temperature_k=resolved_t
        )
        base_press = jnp.asarray(self.model.gas_partial_pressures, dtype=float)
        has_robin = bulk_km is not None
        bulk_km_arr = bulk_km if bulk_km is not None else jnp.zeros((bl.n_species,), dtype=float)
        sup_k, sup_c = self._surface_supply_arrays()
        has_surface_supply = sup_k is not None
        sup_k_arr = sup_k if sup_k is not None else jnp.zeros((bl.n_species,), dtype=float)
        sup_c_arr = sup_c if sup_c is not None else jnp.zeros((bl.n_species,), dtype=float)

        rxn_src = bl.reaction_source
        cache_key = (
            identity_token(self.model),
            bl.n_points,
            bl.n_species,
            int(num_points),
            has_robin,
            has_surface_supply,
            identity_token(rxn_src) if rxn_src is not None else None,
            map_bl_idx,
            map_gas_idx,
            self.ph_species,
            self.couple_ph_to_kinetics,
            p_treedef,
        )
        get_self = weak_object_accessor(self)
        get_rxn = weak_object_accessor(rxn_src) if rxn_src is not None else None
        rxn_callable = (lambda c: get_rxn()(c)) if get_rxn is not None else None
        bl_n_points = bl.n_points
        bl_n_species = bl.n_species

        def _rhs(_time: Any, y: jax.Array, args: tuple[Any, ...]) -> jax.Array:
            (
                p_leaves_in,
                u_in,
                ph_in,
                temp_in,
                bp_in,
                pf_mat,
                refs_in,
                dx_in,
                d_in,
                mig_in,
                pg_in,
                bc_in,
                bkm_in,
                sup_k_in,
                sup_c_in,
            ) = args
            live_self = get_self()
            th = y[:n_ads]
            conc = jnp.reshape(y[n_ads:], (bl_n_points, bl_n_species))
            p_surf = live_self._surface_pressures_from_conc(
                conc[0],
                base_pressures=bp_in,
                map_bl_idx=map_bl_idx,
                map_gas_idx=map_gas_idx,
                c_refs=refs_in,
            )
            eff_params, _ = live_self._resolve_params_for_state(
                potential=u_in,
                pH=ph_in,
                temperature=resolved_t,
                surface_conc=conc[0],
                base_params=p_leaves_in,
                param_treedef=p_treedef,
            )
            dth = live_self.model.surface_source_terms(
                th,
                parameters=eff_params,
                temperature=temp_in,
                gas_partial_pressures=p_surf,
            )
            rates = live_self.model.net_rates_array(
                th,
                parameters=eff_params,
                temperature=temp_in,
                gas_partial_pressures=p_surf,
            )
            surface_cons_flux = -(pf_mat @ rates)
            dc_dt = _compute_boundary_layer_source_terms(
                conc,
                dx=dx_in,
                diffusivities=d_in,
                migration_coeff=mig_in,
                potential_gradient=pg_in,
                surface_fluxes=surface_cons_flux,
                bulk_concentrations=bc_in if has_robin else None,
                bulk_mass_transfer_coefficients=bkm_in if has_robin else None,
                reaction_source=rxn_callable,
                surface_supply_conductances=sup_k_in if has_surface_supply else None,
                surface_supply_concentrations=sup_c_in if has_surface_supply else None,
            )
            return jnp.concatenate([dth, jnp.reshape(dc_dt, (-1,))])

        solve_fn = _get_jitted_coupled_bl_integrator(
            cache_key,
            rhs_fn=_rhs,
            num_times=int(num_points),
            tracked_objects=(self, self.model, bl, rxn_src),
        )
        times = jnp.linspace(0.0, float(final_time), int(num_points))
        u_val = float(getattr(self.model, "potential", 0.0) if potential is None else potential)
        ph_val = float(getattr(self.model, "pH", 7.0) if pH is None else pH)
        cfl_dt = dx**2 / (2.0 * max(bl.diffusivities))
        dt0 = min(float(final_time) / max(num_points - 1, 1), max(1.0e-6, 2.0 * cfl_dt))
        states = solve_fn(
            y0,
            jnp.asarray(final_time, dtype=float),
            jnp.asarray(dt0, dtype=float),
            times,
            (
                p_tuple,
                jnp.asarray(u_val, dtype=float),
                jnp.asarray(ph_val, dtype=float),
                jnp.asarray(resolved_t, dtype=float),
                base_press,
                prod_flux,
                c_refs,
                jnp.asarray(dx, dtype=float),
                diffs,
                mig,
                jnp.asarray(pot_grad, dtype=float),
                bulk_c,
                bulk_km_arr,
                sup_k_arr,
                sup_c_arr,
            ),
        )
        th_traj = states[:, :n_ads]
        conc_traj = jnp.maximum(
            jnp.reshape(states[:, n_ads:], (int(num_points), bl.n_points, bl.n_species)),
            0.0,
        )
        full_covs = jax.vmap(self.model.full_coverages)(th_traj)
        surf_concs = conc_traj[:, 0, :]

        def _eval_step(th_i: jax.Array, cs_i: jax.Array) -> tuple[jax.Array, jax.Array]:
            p_s = self._surface_pressures_from_conc(
                cs_i,
                base_pressures=base_press,
                map_bl_idx=map_bl_idx,
                map_gas_idx=map_gas_idx,
                c_refs=c_refs,
            )
            eff_p, _ = self._resolve_params_for_state(
                potential=u_val,
                pH=ph_val,
                temperature=resolved_t,
                surface_conc=cs_i,
                base_params=base_params,
            )
            r_i = self.model.net_rates_array(
                th_i,
                parameters=eff_p,
                temperature=resolved_t,
                gas_partial_pressures=p_s,
            )
            return r_i, p_s

        rates_traj, p_surf_traj = jax.vmap(_eval_step)(th_traj, surf_concs)
        currents = None
        if n_electrons is not None and hasattr(self.model, "_coerce_n_electrons_vector"):
            n_vec = self.model._coerce_n_electrons_vector(n_electrons)
            site_cm2 = float(self.site_density_mol_m2) * _AVOGADRO / 1.0e4
            currents = (
                -_ELEMENTARY_CHARGE_C * site_cm2 * jnp.sum(rates_traj * n_vec[None, :], axis=1)
            )
        local_ph_traj = None
        if self.ph_species is not None:
            local_ph_traj = jax.vmap(self._local_ph_from_surface_conc)(surf_concs)

        surf_indices = tuple(self.model.network.surface_indices)
        surf_names = tuple(self.model.network.species_names[i] for i in surf_indices)
        return CoupledBoundaryLayerSolution(
            times=times,
            coverages=full_covs[:, jnp.asarray(surf_indices)],
            surface_species=surf_names,
            concentrations=conc_traj,
            grid=bl.grid(),
            bl_species=tuple(bl.species),
            surface_concentrations=surf_concs,
            surface_partial_pressures=p_surf_traj,
            net_rates=rates_traj,
            reaction_labels=tuple(self.model.network.reaction_labels),
            current_densities=currents,
            local_ph=local_ph_traj,
        )

    def _coupled_steady_root(
        self,
        *,
        y0: jax.Array,
        u_arr: jax.Array,
        ph_arr: jax.Array,
        temp_arr: jax.Array,
        base_params: Any,
        max_iterations: int,
        tolerance: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Pure-JAX damped SER/PTC coupled steady-state solver on ``[theta, conc]``."""
        bl = self.boundary_layer
        n_ads = int(self.model.n_adsorbates)
        n_y = int(y0.shape[0])
        eye = jnp.eye(n_y, dtype=float)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        dx, diffs, mig, pot_grad, bulk_c, bulk_km = self._bl_transport_arrays(
            temperature_k=temp_arr
        )
        base_press = jnp.asarray(self.model.gas_partial_pressures, dtype=float)
        has_robin = bulk_km is not None
        sup_k, sup_c = self._surface_supply_arrays()
        rxn_src = bl.reaction_source
        tol_arr = jnp.asarray(float(tolerance), dtype=float)
        alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.004), dtype=float)
        # Use the passed temperature consistently (not ``self.model.temperature``)
        # so swept-temperature scans shift the kinetics exactly like a model built
        # at that temperature.
        resolved_t = temp_arr

        def residual_fn(y_vec: jax.Array) -> jax.Array:
            th = y_vec[:n_ads]
            conc = jnp.reshape(y_vec[n_ads:], (bl.n_points, bl.n_species))
            p_surf = self._surface_pressures_from_conc(
                conc[0],
                base_pressures=base_press,
                map_bl_idx=map_bl_idx,
                map_gas_idx=map_gas_idx,
                c_refs=c_refs,
            )
            eff_p, _ = self._resolve_params_for_state(
                potential=u_arr,
                pH=ph_arr,
                temperature=resolved_t,
                surface_conc=conc[0],
                base_params=base_params,
            )
            r_surf = self.model.surface_source_terms(
                th, parameters=eff_p, temperature=temp_arr, gas_partial_pressures=p_surf
            )
            rates = self.model.net_rates_array(
                th, parameters=eff_p, temperature=temp_arr, gas_partial_pressures=p_surf
            )
            flux = -(prod_flux @ rates)
            r_conc = _compute_boundary_layer_source_terms(
                conc,
                dx=dx,
                diffusivities=diffs,
                migration_coeff=mig,
                potential_gradient=pot_grad,
                surface_fluxes=flux,
                bulk_concentrations=bulk_c if has_robin else None,
                bulk_mass_transfer_coefficients=bulk_km,
                reaction_source=rxn_src,
                surface_supply_conductances=sup_k,
                surface_supply_concentrations=sup_c,
            )
            if not has_robin:
                r_conc = r_conc.at[-1].set(conc[-1] - bulk_c)
            return jnp.concatenate([r_surf, jnp.reshape(r_conc, (-1,))])

        def _project_state(y_vec: jax.Array) -> jax.Array:
            th = self.model._project_adsorbates(y_vec[:n_ads])
            conc = jnp.maximum(jnp.reshape(y_vec[n_ads:], (bl.n_points, bl.n_species)), 0.0)
            if not has_robin:
                conc = conc.at[-1].set(bulk_c)
            return jnp.concatenate([th, jnp.reshape(conc, (-1,))])

        y_init = _project_state(y0)
        f0 = residual_fn(y_init)
        norm0 = jnp.linalg.norm(f0)
        dt0 = jnp.asarray(1.0e8, dtype=float)
        conv0 = (norm0 <= tol_arr) & jnp.all(jnp.isfinite(f0))

        def cond_fn(carry: tuple[Any, ...]) -> jax.Array:
            it, _, _, _, _, conv = carry
            return cast(jax.Array, (it < max_iterations) & (~conv))

        def body_fn(carry: tuple[Any, ...]) -> tuple[Any, ...]:
            it, y_cur, f_cur, norm_cur, dt_cur, _ = carry
            jac = jax.jacfwd(residual_fn)(y_cur)
            step = jnp.linalg.solve(eye / dt_cur - jac, f_cur)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

            conc_cur = jnp.reshape(y_cur[n_ads:], (bl.n_points, bl.n_species))
            dc_step = jnp.reshape(step[n_ads:], (bl.n_points, bl.n_species))
            neg_mask = (dc_step < -1.0e-18) & (conc_cur > 1.0e-14)
            ratios = jnp.where(
                neg_mask,
                -0.92 * conc_cur / jnp.where(neg_mask, dc_step, -1.0),
                jnp.inf,
            )
            alpha_pos = jnp.clip(jnp.min(ratios), 1.0e-5, 0.98)
            cand_alphas = jnp.concatenate(
                [alphas, jnp.asarray([alpha_pos, 0.5 * alpha_pos], dtype=float)]
            )

            def _try_alpha(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                yc = _project_state(y_cur + alpha * step)
                fc = residual_fn(yc)
                nc = jnp.linalg.norm(fc)
                ok = jnp.isfinite(nc) & jnp.all(jnp.isfinite(yc))
                return jnp.where(ok, nc, jnp.inf), yc, fc

            ncs, ycs, fcs = jax.vmap(_try_alpha)(cand_alphas)
            best = jnp.argmin(ncs)
            c_n, c_y, c_f = ncs[best], ycs[best], fcs[best]
            improved = c_n < norm_cur
            ny = jnp.where(improved, c_y, y_cur)
            nf = jnp.where(improved, c_f, f_cur)
            nn = jnp.where(improved, c_n, norm_cur)
            ratio = norm_cur / jnp.maximum(nn, 1.0e-30)
            ndt = jnp.where(
                improved,
                jnp.clip(dt_cur * jnp.clip(ratio, 2.0, 20.0), 1.0e-8, 1.0e14),
                jnp.maximum(jnp.minimum(dt_cur * 0.1, 1.0 / jnp.maximum(norm_cur, 1.0)), 1.0e-14),
            )
            return it + 1, ny, nf, nn, ndt, (nn <= tol_arr) & jnp.all(jnp.isfinite(ny))

        _, y_sol, _, n_sol, _, conv_sol = jax.lax.while_loop(
            cond_fn,
            body_fn,
            (jnp.asarray(0, dtype=jnp.int32), y_init, f0, norm0, dt0, conv0),
        )
        return y_sol, conv_sol, n_sol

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
        max_iterations: int = 100,
        tolerance: float = 1.0e-9,
    ) -> CoupledBoundaryLayerSteadySolution:
        """Solve coupled surface + 1D boundary-layer steady state."""
        bl = self.boundary_layer
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        u_val = float(getattr(self.model, "potential", 0.0) if potential is None else potential)
        ph_val = float(getattr(self.model, "pH", 7.0) if pH is None else pH)

        if warmup_time_s is not None and warmup_time_s > 0.0:
            warm = self.integrate_coupled(
                final_time=float(warmup_time_s),
                num_points=2,
                potential=u_val,
                pH=ph_val,
                temperature=resolved_t,
                initial_coverages=initial_coverages,
                initial_concentrations=initial_concentrations,
            )
            th0 = warm.coverages[-1, : self.model.n_adsorbates]
            c0 = warm.concentrations[-1]
        else:
            th0 = self.model._coerce_adsorbate_coverages(initial_coverages)
            c0 = (
                bl.initial_concentrations()
                if initial_concentrations is None
                else jnp.asarray(initial_concentrations, dtype=float)
            )

        y0 = jnp.concatenate([th0, jnp.reshape(c0, (-1,))])
        base_params = self._resolve_base_params(potential=u_val, pH=ph_val, temperature=resolved_t)
        p_leaves, p_treedef = jax.tree_util.tree_flatten(base_params)
        has_robin = bl.bulk_mass_transfer_coefficients is not None
        rxn_src = bl.reaction_source
        prod_flux, map_bl_idx, map_gas_idx, _ = self._coupling_matrices()
        ss_key = (
            identity_token(self.model),
            bl.n_points,
            bl.n_species,
            has_robin,
            identity_token(rxn_src) if rxn_src is not None else None,
            map_bl_idx,
            map_gas_idx,
            self.ph_species,
            self.couple_ph_to_kinetics,
            self.surface_supply_conductances,
            self.surface_supply_concentrations,
            p_treedef,
            int(max_iterations),
            float(tolerance),
        )
        ss_fn = _COUPLED_BL_SS_CACHE.get(ss_key)
        if ss_fn is None:
            get_self_ss = weak_object_accessor(self)

            @jax.jit
            def _solve_ss_coupled(
                y_in: jax.Array,
                u_in: jax.Array,
                ph_in: jax.Array,
                t_in: jax.Array,
                bp_leaves: tuple[Any, ...],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                bp = jax.tree_util.tree_unflatten(p_treedef, bp_leaves)
                return cast(
                    tuple[jax.Array, jax.Array, jax.Array],
                    get_self_ss()._coupled_steady_root(
                        y0=y_in,
                        u_arr=u_in,
                        ph_arr=ph_in,
                        temp_arr=t_in,
                        base_params=bp,
                        max_iterations=int(max_iterations),
                        tolerance=float(tolerance),
                    ),
                )

            _COUPLED_BL_SS_CACHE.set(
                ss_key,
                _solve_ss_coupled,
                tracked_objects=(self, self.model, rxn_src),
            )
            ss_fn = _solve_ss_coupled

        u_jax = jnp.asarray(u_val, dtype=float)
        ph_jax = jnp.asarray(ph_val, dtype=float)
        t_jax = jnp.asarray(resolved_t, dtype=float)
        y_sol, conv_jax, norm_jax = ss_fn(y0, u_jax, ph_jax, t_jax, tuple(p_leaves))
        if not bool(conv_jax) and warmup_time_s is None:
            tau = bl.thickness**2 / max(min(bl.diffusivities), 1.0e-15)
            warm = self.integrate_coupled(
                final_time=max(float(tau) * 3.0, 1.0e-2),
                num_points=2,
                potential=u_val,
                pH=ph_val,
                temperature=resolved_t,
                initial_coverages=initial_coverages,
                initial_concentrations=initial_concentrations,
            )
            y0_w = jnp.concatenate(
                [
                    warm.coverages[-1, : self.model.n_adsorbates],
                    jnp.reshape(warm.concentrations[-1], (-1,)),
                ]
            )
            y_sol2, conv2, norm2 = ss_fn(y0_w, u_jax, ph_jax, t_jax, tuple(p_leaves))
            if bool(conv2) or float(norm2) < float(norm_jax):
                y_sol, conv_jax, norm_jax = y_sol2, conv2, norm2

        n_ads = int(self.model.n_adsorbates)
        th_ads = y_sol[:n_ads]
        conc_sol = jnp.reshape(y_sol[n_ads:], (bl.n_points, bl.n_species))
        full_cov = self.model.full_coverages(th_ads)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        p_surf = self._surface_pressures_from_conc(
            conc_sol[0],
            base_pressures=jnp.asarray(self.model.gas_partial_pressures, dtype=float),
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        eff_p, local_ph = self._resolve_params_for_state(
            potential=u_val,
            pH=ph_val,
            temperature=resolved_t,
            surface_conc=conc_sol[0],
            base_params=base_params,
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

        surf_indices = tuple(self.model.network.surface_indices)
        surf_names = tuple(self.model.network.species_names[i] for i in surf_indices)
        return CoupledBoundaryLayerSteadySolution(
            coverages=full_cov[jnp.asarray(surf_indices)],
            adsorbate_coverages=th_ads,
            surface_species=surf_names,
            concentrations=conc_sol,
            grid=bl.grid(),
            bl_species=tuple(bl.species),
            surface_concentrations=conc_sol[0],
            surface_partial_pressures=p_surf,
            surface_fluxes=fluxes,
            net_rates=rates,
            reaction_labels=tuple(self.model.network.reaction_labels),
            residual_norm=float(norm_jax),
            converged=bool(conv_jax),
            current_density=current,
            local_ph=None if local_ph is None else float(local_ph),
        )

    def limiting_current_densities(
        self,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
    ) -> dict[str, float]:
        """Compute theoretical diffusion(+Sherwood) limiting current density per mapped reactant."""
        bl = self.boundary_layer
        prod_flux, map_bl_idx, _map_gas_idx, _c_refs = self._coupling_matrices()
        n_vec = np.asarray(self.model._coerce_n_electrons_vector(n_electrons), dtype=float)
        prod_np = np.asarray(prod_flux, dtype=float)
        gamma = float(self.site_density_mol_m2)

        limits: dict[str, float] = {}
        for b_idx in map_bl_idx:
            b_name = bl.species[b_idx]
            diff = float(bl.diffusivities[b_idx])
            c_bulk = float(bl.bulk_concentrations[b_idx])
            resistance = bl.thickness / diff
            if bl.bulk_mass_transfer_coefficients is not None:
                km = float(bl.bulk_mass_transfer_coefficients[b_idx])
                resistance += 1.0 / km if km > 0.0 else float("inf")
            flux_lim = c_bulk / resistance  # mol/(m^2 s) consumption magnitude
            if (
                self.surface_supply_conductances is not None
                and self.surface_supply_concentrations is not None
            ):
                flux_lim += float(self.surface_supply_conductances[b_idx]) * float(
                    self.surface_supply_concentrations[b_idx]
                )
            # Estimate effective electrons transferred per consumed mole of b_name
            rxn_weights = np.abs(prod_np[b_idx, :])
            best_r = int(np.argmax(rxn_weights))
            nu_abs = abs(float(prod_np[b_idx, best_r])) / max(gamma, 1.0e-30)
            n_eff = abs(float(n_vec[best_r])) / nu_abs if nu_abs > 0.0 else 0.0
            # Magnitude in A/cm^2 matching model current sign
            sign = -1.0 if float(n_vec[best_r]) < 0.0 else 1.0
            limits[b_name] = -sign * 1.0e-4 * FARADAY * n_eff * flux_lim
        return limits

    def coupled_polarization_sweep(
        self,
        potentials: Sequence[float] | jax.Array,
        *,
        n_electrons: Mapping[str, int] | Sequence[int] | jax.Array,
        pH: float | None = None,
        temperature: float | None = None,
        initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_concentrations: jax.Array | None = None,
        max_iterations: int = 120,
        tolerance: float = 1.0e-9,
    ) -> CoupledPolarizationResult:
        """Scan applied potentials with self-consistent 1D transport coupling."""
        u_arr = np.asarray(potentials, dtype=float)
        resolved_t = float(self.model.temperature if temperature is None else temperature)
        resolved_ph = float(getattr(self.model, "pH", 7.0) if pH is None else pH)
        site_cm2 = float(self.site_density_mol_m2) * _AVOGADRO / 1.0e4

        # Decoupled kinetic reference (at fixed bulk concentrations -> p_bulk)
        bl = self.boundary_layer
        prod_flux, map_bl_idx, map_gas_idx, c_refs = self._coupling_matrices()
        p_bulk_gas = self._surface_pressures_from_conc(
            jnp.asarray(bl.bulk_concentrations, dtype=float),
            base_pressures=jnp.asarray(self.model.gas_partial_pressures, dtype=float),
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        if hasattr(self.model, "polarization_sweep"):
            kin_res = self.model.polarization_sweep(
                u_arr,
                n_electrons=n_electrons,
                site_density_per_cm2=site_cm2,
                pH=resolved_ph,
                temperature=resolved_t,
                gas_partial_pressures=p_bulk_gas,
            )
            j_kin = jnp.asarray(kin_res.current_densities, dtype=float)
        else:
            j_kin = jnp.zeros((u_arr.shape[0],), dtype=float)

        th0 = self.model._coerce_adsorbate_coverages(initial_coverages)
        c0 = (
            bl.initial_concentrations()
            if initial_concentrations is None
            else jnp.asarray(initial_concentrations, dtype=float)
        )
        # Solve first potential with robust Kvaerno5 warmup to anchor the scan branch
        first_ss = self.solve_coupled_steady_state(
            potential=float(u_arr[0]),
            pH=resolved_ph,
            temperature=resolved_t,
            initial_coverages=th0,
            initial_concentrations=c0,
            n_electrons=n_electrons,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        y_seed = jnp.concatenate(
            [first_ss.adsorbate_coverages, jnp.reshape(first_ss.concentrations, (-1,))]
        )

        # Build stacked base parameters across U for fixed-pH scans (or use dynamic local pH)
        u_jax = jnp.asarray(u_arr, dtype=float)
        if hasattr(self.model, "_batch_potential_parameters") and not self.couple_ph_to_kinetics:
            stacked_params = self.model._batch_potential_parameters(
                u_jax, temperature=resolved_t, pH=resolved_ph
            )
        else:
            base_p = self._resolve_base_params(
                potential=float(u_arr[0]), pH=resolved_ph, temperature=resolved_t
            )
            leaves = jax.tree.map(
                lambda leaf: (
                    None
                    if leaf is None
                    else jnp.broadcast_to(
                        jnp.asarray(leaf)[None, ...],
                        (u_arr.shape[0],) + jnp.asarray(leaf).shape,
                    )
                ),
                base_p,
            )
            stacked_params = leaves

        n_ads = int(self.model.n_adsorbates)
        temp_jax = jnp.asarray(resolved_t, dtype=float)
        ph_jax = jnp.asarray(resolved_ph, dtype=float)
        n_vec = self.model._coerce_n_electrons_vector(n_electrons)
        params_leaves, params_treedef = jax.tree_util.tree_flatten(stacked_params)
        scan_key = (
            identity_token(self),
            identity_token(self.model),
            identity_token(bl),
            params_treedef,
            bool(self.couple_ph_to_kinetics),
            bool(self.ph_species is not None),
            self.surface_supply_conductances,
            self.surface_supply_concentrations,
            int(max_iterations),
            float(tolerance),
        )
        scan_fn = _COUPLED_SCAN_CACHE.get(scan_key)
        if scan_fn is None:
            get_self_scan = weak_object_accessor(self)
            bl_n_points_s = bl.n_points
            bl_n_species_s = bl.n_species

            @jax.jit
            def _scan_potentials(
                y_init: jax.Array,
                us_seq: jax.Array,
                params_seq_leaves: tuple[Any, ...],
                ph_val: jax.Array,
                temp_val: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                params_seq = jax.tree_util.tree_unflatten(params_treedef, params_seq_leaves)
                live_self = get_self_scan()

                def _step(carry_y: jax.Array, xs: tuple[jax.Array, Any]) -> tuple[Any, Any]:
                    u_i, p_i = xs
                    y_sol, conv, _res = live_self._coupled_steady_root(
                        y0=carry_y,
                        u_arr=u_i,
                        ph_arr=ph_val,
                        temp_arr=temp_val,
                        base_params=p_i,
                        max_iterations=int(max_iterations),
                        tolerance=float(tolerance),
                    )
                    next_carry = jax.lax.cond(conv, lambda: y_sol, lambda: carry_y)
                    th_i = y_sol[:n_ads]
                    c_i = jnp.reshape(y_sol[n_ads:], (bl_n_points_s, bl_n_species_s))
                    p_s = live_self._surface_pressures_from_conc(
                        c_i[0],
                        base_pressures=jnp.asarray(
                            live_self.model.gas_partial_pressures, dtype=float
                        ),
                        map_bl_idx=map_bl_idx,
                        map_gas_idx=map_gas_idx,
                        c_refs=c_refs,
                    )
                    eff_p, _ = live_self._resolve_params_for_state(
                        potential=u_i,
                        pH=ph_val,
                        temperature=resolved_t,
                        surface_conc=c_i[0],
                        base_params=p_i,
                    )
                    rates_i = live_self.model.net_rates_array(
                        th_i, parameters=eff_p, temperature=temp_val, gas_partial_pressures=p_s
                    )
                    return next_carry, (th_i, c_i, rates_i, conv)

                _, outs = jax.lax.scan(_step, y_init, (us_seq, params_seq))
                return cast(tuple[jax.Array, jax.Array, jax.Array, jax.Array], outs)

            _COUPLED_SCAN_CACHE.set(
                scan_key,
                _scan_potentials,
                tracked_objects=(self, self.model, bl),
            )
            scan_fn = _scan_potentials

        thetas_seq, concs_seq, rates_seq, conv_seq = scan_fn(
            y_seed, u_jax, tuple(params_leaves), ph_jax, temp_jax
        )
        j_coupled = -_ELEMENTARY_CHARGE_C * site_cm2 * jnp.sum(rates_seq * n_vec[None, :], axis=1)
        full_covs = jax.vmap(self.model.full_coverages)(thetas_seq)
        surf_indices = tuple(self.model.network.surface_indices)
        cov_dict = {
            self.model.network.species_names[idx]: full_covs[:, idx] for idx in surf_indices
        }
        rxn_labels = tuple(self.model.network.reaction_labels)
        rates_dict = {label: rates_seq[:, idx] for idx, label in enumerate(rxn_labels)}
        surf_concs_dict = {sp: concs_seq[:, 0, idx] for idx, sp in enumerate(bl.species)}
        local_ph_seq = (
            jax.vmap(self._local_ph_from_surface_conc)(concs_seq[:, 0, :])
            if self.ph_species is not None
            else None
        )
        limits = self.limiting_current_densities(n_electrons=n_electrons)

        return CoupledPolarizationResult(
            potentials=u_jax,
            current_densities=j_coupled,
            kinetic_current_densities=j_kin,
            limiting_current_densities=limits,
            rates_per_step=rates_dict,
            coverages=cov_dict,
            surface_concentrations=surf_concs_dict,
            concentrations=concs_seq,
            grid=bl.grid(),
            converged=conv_seq,
            temperature=resolved_t,
            pH=resolved_ph,
            local_ph=local_ph_seq,
        )


@dataclass(frozen=True)
class BoundaryLayerComponent:
    """``PhysicsComponent`` adapter for a standalone 1D :class:`BoundaryLayer`."""

    boundary_layer: BoundaryLayer
    surface_fluxes: tuple[float, ...] | None = None
    flux_evaluator: (
        Callable[[jax.Array, jax.Array, RuntimeParameters, RuntimeControls], jax.Array] | None
    ) = None
    owner: str = "boundary_layer"
    state_name: str = "concentrations_mol_m3"
    state_input_scope: str = "local"
    local_slice_start: int = 0
    ph_species: str | None = None
    ph_reference_mol_m3: float = 1000.0
    pkw: float = 14.0

    def local_ph_from_state(self, state: jax.Array) -> jax.Array | None:
        """Compute interfacial pH from local concentration array or global state slice."""
        if self.ph_species is None:
            return None
        conc = jnp.reshape(state, (self.boundary_layer.n_points, self.boundary_layer.n_species))
        idx = self.boundary_layer.species.index(self.ph_species)
        molar = jnp.maximum(conc[0, idx] / float(self.ph_reference_mol_m3), 1.0e-14)
        log10_m = jnp.log10(molar)
        if self.ph_species == "OH-":
            return jnp.asarray(float(self.pkw), dtype=float) + log10_m
        return -log10_m

    def _local_concentrations(self, global_or_local_state: jax.Array) -> jax.Array:
        size = self.boundary_layer.n_points * self.boundary_layer.n_species
        local = (
            global_or_local_state
            if self.state_input_scope == "local"
            else global_or_local_state[self.local_slice_start : self.local_slice_start + size]
        )
        return jnp.reshape(local, (self.boundary_layer.n_points, self.boundary_layer.n_species))

    def state_spec(self) -> StateSpec:
        return StateSpec(
            name=self.state_name,
            shape=(self.boundary_layer.n_points, self.boundary_layer.n_species),
            unit="mol/m3",
            owner=self.owner,
            constraints={"minimum": 0.0},
        )

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array:
        del problem, context
        return self.boundary_layer.initial_concentrations()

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
            default = jnp.zeros((self.boundary_layer.n_species,), dtype=float)
        return jnp.asarray(parameters.get("surface_fluxes", default), dtype=float)

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        conc = self._local_concentrations(global_state)
        flux_input = conc if self.state_input_scope == "local" else global_state
        fluxes = self._resolve_fluxes(time, flux_input, parameters, controls)
        return self.boundary_layer.source_terms(conc, surface_fluxes=fluxes)

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
    ) -> Mapping[str, jax.Array]:
        del time, parameters
        conc = self._local_concentrations(global_state)
        obs: dict[str, jax.Array] = {}
        for idx, sp_name in enumerate(self.boundary_layer.species):
            obs[f"surface_{sp_name}_mol_m3"] = conc[0, idx]
            obs[f"bulk_{sp_name}_mol_m3"] = conc[-1, idx]
        local_ph = self.local_ph_from_state(conc)
        if local_ph is not None:
            obs["local_ph"] = local_ph
        return obs

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]:
        conc = self._local_concentrations(global_state)
        return {
            "min_concentration": jnp.min(conc),
            "finite": jnp.asarray(jnp.all(jnp.isfinite(conc)), dtype=float),
        }


@dataclass(frozen=True)
class CoupledBoundaryLayerComponent:
    """``PhysicsComponent`` exposing coupled microkinetics + 1D boundary-layer state."""

    coupled_model: CoupledBoundaryLayerModel
    n_electrons: Mapping[str, int] | Sequence[int] | jax.Array | None = None
    owner: str = "coupled_boundary_layer"
    state_name: str = "coupled_state"
    state_input_scope: str = "local"

    def state_spec(self) -> StateSpec:
        bl = self.coupled_model.boundary_layer
        size = int(self.coupled_model.model.n_adsorbates) + bl.n_points * bl.n_species
        return StateSpec(
            name=self.state_name,
            shape=(size,),
            unit="mixed",
            owner=self.owner,
            constraints={"minimum": 0.0},
        )

    def initialize(self, problem: object | None, context: RuntimeContext) -> jax.Array:
        del problem, context
        th0 = self.coupled_model.model._coerce_adsorbate_coverages(None)
        c0 = self.coupled_model.boundary_layer.initial_concentrations()
        return jnp.concatenate([th0, jnp.reshape(c0, (-1,))])

    def _split(self, local_state: jax.Array) -> tuple[jax.Array, jax.Array]:
        n_ads = int(self.coupled_model.model.n_adsorbates)
        bl = self.coupled_model.boundary_layer
        return local_state[:n_ads], jnp.reshape(local_state[n_ads:], (bl.n_points, bl.n_species))

    def rhs(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
        controls: RuntimeControls,
    ) -> jax.Array:
        cm = self.coupled_model
        th, conc = self._split(global_state)
        u_default = float(getattr(cm.model, "potential", 0.0))
        ph_default = float(getattr(cm.model, "pH", 7.0))
        potential = (
            controls.value("potential", time)
            if "potential" in controls.protocols
            else parameters.get("potential", u_default)
        )
        pH = (
            controls.value("pH", time)
            if "pH" in controls.protocols
            else parameters.get("pH", ph_default)
        )
        u_jax = jnp.asarray(potential, dtype=float)
        ph_jax = jnp.asarray(pH, dtype=float)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = cm._coupling_matrices()
        dx, diffs, mig, pot_grad, bulk_c, bulk_km = cm._bl_transport_arrays()
        p_surf = cm._surface_pressures_from_conc(
            conc[0],
            base_pressures=jnp.asarray(cm.model.gas_partial_pressures, dtype=float),
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        local_ph = cm._local_ph_from_surface_conc(conc[0])
        if hasattr(cm.model, "parameters_at_potential_ph"):
            resolved_ph = local_ph if cm.couple_ph_to_kinetics and local_ph is not None else ph_jax
            eff_p = cm.model.parameters_at_potential_ph(
                potential=u_jax,
                pH=resolved_ph,
                temperature=float(cm.model.temperature),
            )
        else:
            eff_p = cm.model._resolve_kinetic_parameters(None, float(cm.model.temperature))
        dth = cm.model.surface_source_terms(th, parameters=eff_p, gas_partial_pressures=p_surf)
        rates = cm.model.net_rates_array(th, parameters=eff_p, gas_partial_pressures=p_surf)
        flux = -(prod_flux @ rates)
        sup_k, sup_c = cm._surface_supply_arrays()
        dc = _compute_boundary_layer_source_terms(
            conc,
            dx=dx,
            diffusivities=diffs,
            migration_coeff=mig,
            potential_gradient=pot_grad,
            surface_fluxes=flux,
            bulk_concentrations=bulk_c if bulk_km is not None else None,
            bulk_mass_transfer_coefficients=bulk_km,
            reaction_source=cm.boundary_layer.reaction_source,
            surface_supply_conductances=sup_k,
            surface_supply_concentrations=sup_c,
        )
        return jnp.concatenate([dth, jnp.reshape(dc, (-1,))])

    def observables(
        self,
        time: jax.Array,
        global_state: jax.Array,
        parameters: RuntimeParameters,
    ) -> Mapping[str, jax.Array]:
        del time
        cm = self.coupled_model
        th, conc = self._split(global_state)
        prod_flux, map_bl_idx, map_gas_idx, c_refs = cm._coupling_matrices()
        del prod_flux
        p_surf = cm._surface_pressures_from_conc(
            conc[0],
            base_pressures=jnp.asarray(cm.model.gas_partial_pressures, dtype=float),
            map_bl_idx=map_bl_idx,
            map_gas_idx=map_gas_idx,
            c_refs=c_refs,
        )
        u_default = float(getattr(cm.model, "potential", 0.0))
        ph_default = float(getattr(cm.model, "pH", 7.0))
        potential = parameters.get("potential", u_default)
        pH = parameters.get("pH", ph_default)
        base_p = cm._resolve_base_params(
            potential=None, pH=None, temperature=float(cm.model.temperature)
        )
        eff_p, local_ph = cm._resolve_params_for_state(
            potential=jnp.asarray(potential, dtype=float),
            pH=jnp.asarray(pH, dtype=float),
            temperature=float(cm.model.temperature),
            surface_conc=conc[0],
            base_params=base_p,
        )
        rates = cm.model.net_rates_array(th, parameters=eff_p, gas_partial_pressures=p_surf)
        full = cm.model.full_coverages(th)
        obs: dict[str, jax.Array] = {}
        for s_idx in cm.model.network.surface_indices:
            obs[f"theta_{cm.model.network.species_names[s_idx]}"] = full[s_idx]
        for b_idx, b_name in enumerate(cm.boundary_layer.species):
            obs[f"surface_{b_name}_mol_m3"] = conc[0, b_idx]
        for r_idx, r_label in enumerate(cm.model.network.reaction_labels):
            obs[f"rate_{r_label}"] = rates[r_idx]
        if local_ph is not None:
            obs["local_ph"] = local_ph
        if self.n_electrons is not None and hasattr(cm.model, "_coerce_n_electrons_vector"):
            n_vec = cm.model._coerce_n_electrons_vector(self.n_electrons)
            site_cm2 = float(cm.site_density_mol_m2) * _AVOGADRO / 1.0e4
            obs["current_density_A_cm2"] = -_ELEMENTARY_CHARGE_C * site_cm2 * jnp.sum(rates * n_vec)
        return obs

    def invariants(self, global_state: jax.Array) -> Mapping[str, float | jax.Array]:
        th, conc = self._split(global_state)
        full = self.coupled_model.model.full_coverages(th)
        return {
            "min_concentration": jnp.min(conc),
            "site_balance_error": jnp.abs(jnp.sum(full) - 1.0),
            "finite": jnp.asarray(
                jnp.all(jnp.isfinite(conc)) & jnp.all(jnp.isfinite(th)), dtype=float
            ),
        }
