#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Batch, CSTR, and PFR reactor wrappers around the JAX mean-field core.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, cast

import diffrax
import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters
from hetkin.core.units import EV_TO_J_PER_MOL, GAS_CONSTANT_J

from .energy_balance import energy_source_term, gas_mixture_heat_capacity, heat_of_reaction
from .model import _DIFFRAX_ATOL, _DIFFRAX_RTOL, MicrokineticModel

if TYPE_CHECKING:
    from hetkin.thermo.models import ThermoModel

_EPS = 1.0e-12
_R_GAS_J_PER_MOL_K = GAS_CONSTANT_J
_EV_TO_J_PER_MOL = EV_TO_J_PER_MOL


@dataclass(slots=True)
class ReactorProfile:
    """Saved reactor trajectory/profile."""

    coordinate: jax.Array
    surface_coverages: jax.Array
    surface_species: tuple[str, ...]
    gas_species: tuple[str, ...]
    molar_amounts: jax.Array | None = None
    molar_flows: jax.Array | None = None


def _pack_gas_values(
    gas_species: Sequence[str],
    values: Mapping[str, float] | Sequence[float] | jax.Array,
) -> jax.Array:
    if isinstance(values, Mapping):
        return jnp.asarray([float(values.get(name, 0.0)) for name in gas_species], dtype=float)
    return jnp.asarray(values, dtype=float)


def _partial_pressures_from_amounts(
    amounts: jax.Array,
    total_pressure: float | jax.Array,
) -> jax.Array:
    clipped = jnp.maximum(amounts, 0.0)
    mole_fractions = clipped / jnp.maximum(jnp.sum(clipped), 1.0e-30)
    return mole_fractions * total_pressure


def _partial_pressures_from_amounts_constant_volume(
    amounts: jax.Array,
    *,
    temperature_k: float | jax.Array,
    volume_m3: float | jax.Array,
) -> jax.Array:
    clipped = jnp.maximum(amounts, 0.0)
    safe_vol = jnp.maximum(jnp.asarray(volume_m3, dtype=float), _EPS)
    return clipped * (_R_GAS_J_PER_MOL_K * temperature_k / safe_vol) / 1.0e5


def _partial_pressures_from_flow_and_pressure(
    flow: jax.Array,
    pressure_bar: float | jax.Array,
) -> jax.Array:
    """Species partial pressures from molar flows and the local total pressure.

    Mole fractions come from the continuity-resolved molar flows
    (``y_i = F_i / sum F``) and scale the local axial pressure ``P``:
    ``p_i = y_i * P``.  This is the pressure coupling used by the
    momentum-extended PFR (:meth:`PlugFlowReactor.solve_with_pressure_drop`).
    """

    clipped = jnp.maximum(flow, 0.0)
    mole_fractions = clipped / jnp.maximum(jnp.sum(clipped), 1.0e-30)
    return mole_fractions * pressure_bar


_COMMON_GAS_MOLAR_MASSES_KG_MOL: dict[str, float] = {
    "H2": 2.016e-3,
    "He": 4.003e-3,
    "CH4": 16.043e-3,
    "NH3": 17.031e-3,
    "H2O": 18.015e-3,
    "HF": 20.006e-3,
    "CO": 28.010e-3,
    "N2": 28.014e-3,
    "C2H4": 28.054e-3,
    "O2": 31.999e-3,
    "NO": 30.006e-3,
    "CO2": 44.010e-3,
    "NO2": 46.006e-3,
    "SO2": 64.066e-3,
    "H2S": 34.081e-3,
}


def _estimate_feed_molar_mass(feed: jax.Array, gas_species: Sequence[str]) -> float:
    """Molar-mass-weighted mean of the feed molar flows (kg/mol).

    Uses a small table of common gas molar masses; unknown species fall back
    to an air-like 29 g/mol so the Ergun density estimate never crashes.
    This is an approximation for the friction density only — the kinetics
    never see the molar mass.
    """

    masses = [_COMMON_GAS_MOLAR_MASSES_KG_MOL.get(str(name), 29.0e-3) for name in gas_species]
    weights = jnp.maximum(jnp.asarray(feed, dtype=float), 0.0)
    total = float(jnp.sum(weights))
    if total <= 0.0:
        return 29.0e-3
    mean = float(jnp.sum(weights * jnp.asarray(masses, dtype=float))) / total
    return max(mean, 1.0e-6)


def packed_bed_friction_term(
    *,
    pressure_bar: float | jax.Array,
    total_flow_mol_s: float | jax.Array,
    temperature_k: float,
    molar_mass_kg_mol: float,
    cross_section_area_m2: float,
    particle_diameter_m: float,
    void_fraction: float,
    viscosity_pa_s: float,
) -> jax.Array:
    """Ergun packed-bed friction ``dp/dz`` in Pa per metre of bed.

    ``dp/dz = 150 (1-eps)^2/eps^3 mu u / d_p^2
            + 1.75 (1-eps)/eps^3 rho u^2 / d_p``

    with the superficial velocity from ideal-gas continuity
    ``u = F_total R T / (P A)`` and the local density ``rho = P M / (R T)``.
    All terms are non-negative, so the pressure decreases monotonically along
    the bed.  Returns a scalar ``jax.Array`` (Pa/m).
    """

    area = max(float(cross_section_area_m2), _EPS)
    d_p = max(float(particle_diameter_m), _EPS)
    eps = min(max(float(void_fraction), _EPS), 1.0 - _EPS)
    viscosity = max(float(viscosity_pa_s), 0.0)
    p_pa = jnp.maximum(pressure_bar, _EPS) * 1.0e5
    temperature = max(float(temperature_k), _EPS)
    u = jnp.maximum(total_flow_mol_s, _EPS) * _R_GAS_J_PER_MOL_K * temperature / (p_pa * area)
    rho = p_pa * max(float(molar_mass_kg_mol), 1.0e-6) / (_R_GAS_J_PER_MOL_K * temperature)
    term_viscous = 150.0 * (1.0 - eps) ** 2 / eps**3 * viscosity * u / d_p**2
    term_inertial = 1.75 * (1.0 - eps) / eps**3 * rho * u**2 / d_p
    return term_viscous + term_inertial


def _resolve_coordinate(
    *,
    coordinate: Sequence[float] | jax.Array | None,
    stop: float,
    num_points: int,
) -> jax.Array:
    if coordinate is None:
        return jnp.linspace(0.0, float(stop), int(num_points))
    resolved = jnp.asarray(coordinate, dtype=float)
    if resolved.ndim != 1 or resolved.shape[0] < 2:
        raise ValueError("coordinate must be a one-dimensional array with at least two points")
    return resolved


class _BaseReactor:
    def __init__(
        self,
        model: MicrokineticModel,
        *,
        site_loading_mol: float = 1.0,
    ) -> None:
        """Base reactor wrapper.

        ``site_loading_mol`` is the total moles of surface sites in the reactor
        (catalyst mass × site density).  Mean-field ``gas_source_terms`` are
        expressed per surface site [1/s]; multiplying by ``site_loading_mol``
        converts to absolute molar rates [mol/s] so that gas accumulation
        (Batch), flow balance (CSTR) and axial production (PFR) are
        dimensionally consistent.  The default of 1.0 preserves the
        per-site-normalised behaviour for users who prefer dimensionless
        coverages and fractional gas balances.
        """

        self.model = model
        self.gas_species = model.gas_species
        self.site_loading_mol = float(site_loading_mol)

    def _surface_species(self) -> tuple[str, ...]:
        coverage_species = getattr(self.model, "coverage_species", None)
        if coverage_species is not None:
            return tuple(str(name) for name in coverage_species)

        surface_species = getattr(self.model, "surface_species", None)
        if surface_species is not None:
            return tuple(str(name) for name in surface_species)

        network = getattr(self.model, "network", None)
        if (
            network is not None
            and hasattr(network, "surface_indices")
            and hasattr(network, "species_names")
        ):
            return tuple(str(network.species_names[index]) for index in network.surface_indices)
        return tuple()

    def _cached_integrate(
        self,
        *,
        cache_key: tuple[Any, ...],
        coordinate: jax.Array,
        y0: jax.Array,
        build_rhs: Any,
        args: Any,
    ) -> jax.Array:
        """Integrate an ODE using a compiled Diffrax kernel cached on ``self.model``."""
        cache = getattr(self.model, "_reactor_jit_cache", None)
        if cache is None:
            cache = {}
            self.model._reactor_jit_cache = cache  # type: ignore[attr-defined]
        full_key = (cache_key, int(coordinate.shape[0]), int(y0.shape[0]))
        compiled = cache.get(full_key)
        if compiled is None:
            term = diffrax.ODETerm(build_rhs())
            solver = diffrax.Kvaerno5()
            controller = diffrax.PIDController(rtol=_DIFFRAX_RTOL, atol=_DIFFRAX_ATOL)

            @jax.jit
            def _solve(
                coord_in: jax.Array,
                y0_in: jax.Array,
                dt0_in: jax.Array,
                args_in: Any,
            ) -> jax.Array:
                solution = diffrax.diffeqsolve(
                    term,
                    solver=solver,
                    t0=coord_in[0],
                    t1=coord_in[-1],
                    dt0=dt0_in,
                    y0=y0_in,
                    args=args_in,
                    saveat=diffrax.SaveAt(ts=coord_in),
                    stepsize_controller=controller,
                    max_steps=262144,
                )
                return cast(jax.Array, solution.ys)

            compiled = _solve
            cache[full_key] = compiled

        coord_arr = jnp.asarray(coordinate, dtype=float)
        initial_step = max(float(coord_arr[1] - coord_arr[0]), 1.0e-8)
        return cast(
            jax.Array,
            compiled(
                coord_arr,
                jnp.asarray(y0, dtype=float),
                jnp.asarray(initial_step, dtype=float),
                args,
            ),
        )

    def _integrate(
        self,
        *,
        coordinate: jax.Array,
        y0: jax.Array,
        rhs: Callable[[Any, Any, Any], Any],
    ) -> jax.Array:
        initial_step = max(float(coordinate[1] - coordinate[0]), 1.0e-8)
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(rhs),
            solver=diffrax.Kvaerno5(),
            t0=float(coordinate[0]),
            t1=float(coordinate[-1]),
            dt0=initial_step,
            y0=y0,
            saveat=diffrax.SaveAt(ts=coordinate),
            stepsize_controller=diffrax.PIDController(
                # Same env-overridable tolerances as the transient lane
                # (HETKIN_MEANFIELD_DIFFRAX_RTOL/_ATOL); single source so
                # reactor profiles and transient solves cannot drift apart.
                rtol=_DIFFRAX_RTOL,
                atol=_DIFFRAX_ATOL,
            ),
            max_steps=262144,
        )
        return cast(jax.Array, solution.ys)


class BatchReactor(_BaseReactor):
    """Isothermal 0D batch reactor."""

    def run(
        self,
        *,
        initial_moles: Mapping[str, float] | Sequence[float] | jax.Array,
        final_time: float,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        volume_m3: float | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> ReactorProfile:
        coordinate = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(final_time),
            num_points=num_points,
        )
        gas0 = _pack_gas_values(self.gas_species, initial_moles)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        y0 = jnp.concatenate([theta0, gas0])
        n_ads = self.model.n_adsorbates

        loading = float(self.site_loading_mol)
        reactor_volume_m3 = None if volume_m3 is None else float(volume_m3)
        use_const_vol = reactor_volume_m3 is not None and reactor_volume_m3 > 0.0
        resolved_vol = 1.0 if not use_const_vol else float(reactor_volume_m3)  # type: ignore[arg-type]
        resolved_params = self.model._resolve_kinetic_parameters(parameters, self.model.temperature)
        param_leaves_list, param_treedef = jax.tree_util.tree_flatten(resolved_params)
        param_leaves = tuple(param_leaves_list)

        def _make_rhs() -> Callable[[Any, Any, Any], Any]:
            model = self.model

            def rhs(_time: Any, state: Any, args: Any) -> Any:
                p_leaves, load_in, p_bar_in, temp_in, vol_in = args
                params_in = jax.tree_util.tree_unflatten(param_treedef, p_leaves)
                theta_ads = state[:n_ads]
                gas_amounts = state[n_ads:]
                if use_const_vol:
                    partial_pressures = _partial_pressures_from_amounts_constant_volume(
                        gas_amounts,
                        temperature_k=temp_in,
                        volume_m3=vol_in,
                    )
                else:
                    partial_pressures = _partial_pressures_from_amounts(gas_amounts, p_bar_in)
                dtheta = model.surface_source_terms(
                    theta_ads,
                    parameters=params_in,
                    temperature=temp_in,
                    gas_partial_pressures=partial_pressures,
                )
                dgas = load_in * model.gas_source_terms(
                    theta_ads,
                    parameters=params_in,
                    temperature=temp_in,
                    gas_partial_pressures=partial_pressures,
                )
                return jnp.concatenate([dtheta, dgas])

            return rhs

        states = self._cached_integrate(
            cache_key=("batch_isothermal", use_const_vol, param_treedef),
            coordinate=coordinate,
            y0=y0,
            build_rhs=_make_rhs,
            args=(
                param_leaves,
                jnp.asarray(loading, dtype=float),
                jnp.asarray(self.model.pressure_bar, dtype=float),
                jnp.asarray(self.model.temperature, dtype=float),
                jnp.asarray(resolved_vol, dtype=float),
            ),
        )
        adsorbates = states[:, :n_ads]
        gas_amounts = states[:, n_ads:]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfile(
            coordinate=coordinate,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_amounts=gas_amounts,
        )

    def run_nonadiabatic(
        self,
        *,
        initial_moles: Mapping[str, float] | Sequence[float] | jax.Array,
        final_time: float,
        reaction_enthalpies: Mapping[str, float] | Sequence[float] | jax.Array,
        heat_capacity_j_per_mol_k: float,
        total_heat_capacity_j_per_k: float,
        heat_transfer_coefficient: float = 0.0,
        wall_temperature: float | None = None,
        radiation_emissivity: float | None = None,
        radiation_view_factor: float | None = None,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        volume_m3: float | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> ReactorProfileWithTemperature:
        """Run a non-isothermal batch reactor with energy balance.

        ODE state is ``[theta_ads, gas_moles, T]``.

        ``dT/dt = [Q_rxn + h*A*(T_wall - T)] / (m*Cp_mix)``

        Parameters
        ----------
        reaction_enthalpies:
            DeltaH_rxn per mechanism step in eV.
        heat_capacity_j_per_mol_k:
            Molar heat capacity of the gas mixture [J/(mol*K)].
        total_heat_capacity_j_per_k:
            Total thermal mass m*Cp [J/K] for the temperature ODE denominator.
        heat_transfer_coefficient:
            Overall h*A [W/K]; 0 = adiabatic.
        wall_temperature:
            Wall temperature [K]; required when h > 0.
        radiation_emissivity:
            Surface emissivity (0-1). None = no radiation.
        radiation_view_factor:
            View factor * area [m^2]. None = no radiation.
        """
        coordinate_arr = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(final_time),
            num_points=num_points,
        )
        gas0 = _pack_gas_values(self.gas_species, initial_moles)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        T0 = float(self.model.temperature)

        if isinstance(reaction_enthalpies, Mapping):
            labels = list(self.model.network.reaction_labels)
            dh_arr = jnp.asarray(
                [float(reaction_enthalpies.get(lab, 0.0)) for lab in labels], dtype=float
            )
        else:
            dh_arr = jnp.asarray(reaction_enthalpies, dtype=float)
        dh_j = dh_arr * _EV_TO_J_PER_MOL

        n_ads = self.model.n_adsorbates
        loading = self.site_loading_mol
        reactor_volume_m3 = None if volume_m3 is None else float(volume_m3)
        mCp = float(total_heat_capacity_j_per_k)
        h_coeff = float(heat_transfer_coefficient)
        T_wall = float(wall_temperature) if wall_temperature is not None else T0
        rad_eps = radiation_emissivity
        rad_fA = radiation_view_factor

        y0 = jnp.concatenate([theta0, gas0, jnp.asarray([T0], dtype=float)])

        def rhs(_time: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            gas_amounts = state[n_ads:-1]
            T = state[-1]
            if reactor_volume_m3 is not None and reactor_volume_m3 > 0.0:
                partial_pressures = _partial_pressures_from_amounts_constant_volume(
                    gas_amounts,
                    temperature_k=T,
                    volume_m3=reactor_volume_m3,
                )
            else:
                partial_pressures = _partial_pressures_from_amounts(
                    gas_amounts,
                    self.model.pressure_bar,
                )
            rates = self.model.net_rates_array(
                theta_ads,
                parameters=parameters,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dtheta = self.model.surface_source_terms(
                theta_ads,
                parameters=parameters,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dgas = loading * self.model.gas_source_terms(
                theta_ads,
                parameters=parameters,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            # ``net_rates_array`` returns per-site rates [1/s]; with ΔH in
            # J/mol the reaction heat −Σ r_j·ΔH_j is per-site power
            # [J/(s·site)] and must be multiplied by the total site loading
            # to obtain the absolute heat source [W] that is consistent with
            # dgas = loading·gas_source_terms (per-site → mol/s) and with the
            # already absolute wall/radiation terms.
            q_total = energy_source_term(
                loading * rates,
                dh_j,
                h_coeff,
                T_wall,
                T,
                radiation_emissivity=rad_eps,
                radiation_view_factor=rad_fA,
            )
            dT = q_total / jnp.maximum(mCp, _EPS)
            return jnp.concatenate([dtheta, dgas, jnp.asarray([dT], dtype=float)])

        states = self._integrate(coordinate=coordinate_arr, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        gas_amounts = states[:, n_ads:-1]
        temperatures = states[:, -1]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfileWithTemperature(
            coordinate=coordinate_arr,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_amounts=gas_amounts,
            temperatures=temperatures,
        )

    def run_tpd(
        self,
        *,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        T_start: float,
        T_end: float,
        ramp_rate_k_per_s: float,
        num_points: int = 200,
        parameters: ThermoKineticParameters | None = None,
    ) -> ReactorProfileWithTemperature:
        """Simulate a temperature-programmed desorption (TPD) experiment.

        The surface starts fully adsorbate-covered at ``T_start``.  Temperature
        ramps linearly as ``T(t) = T_start + ramp_rate * t`` until ``T_end``.
        The gas phase is assumed vacuum (partial pressures ≈ 0).

        Parameters
        ----------
        initial_surface_coverages:
            Adsorbate coverages at the start of the ramp.
        T_start, T_end:
            Start and end temperatures (K).
        ramp_rate_k_per_s:
            Linear ramp rate β (K s⁻¹).
        num_points:
            Number of time points to record.

        Returns
        -------
        :class:`ReactorProfileWithTemperature` with ``coordinate`` = time (s)
        and ``temperatures`` = T(t) (K).
        """
        beta = float(ramp_rate_k_per_s)
        if abs(beta) <= 0.0:
            raise ValueError("ramp_rate_k_per_s must be non-zero")
        t_end = (float(T_end) - float(T_start)) / beta
        if t_end < 0.0:
            raise ValueError(
                f"ramp_rate_k_per_s ({beta:g}) does not reach T_end={T_end:g} from T_start={T_start:g}"
            )
        coordinate = jnp.linspace(0.0, t_end, int(num_points))
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        n_ads = self.model.n_adsorbates
        T0 = float(T_start)
        y0 = jnp.concatenate([theta0, jnp.asarray([T0], dtype=float)])

        def rhs(time: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            T = state[-1]
            # Vacuum: zero partial pressures
            vac_pressures = jnp.zeros((len(self.gas_species),), dtype=float)
            dtheta = self.model.surface_source_terms(
                theta_ads,
                parameters=parameters,
                temperature=T,
                gas_partial_pressures=vac_pressures,
            )
            dT = jnp.asarray(beta, dtype=float)
            return jnp.concatenate([dtheta, jnp.asarray([dT], dtype=float)])

        states = self._integrate(coordinate=coordinate, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        temperatures = states[:, -1]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfileWithTemperature(
            coordinate=coordinate,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            temperatures=temperatures,
        )

    def run_temperature_program(
        self,
        *,
        mode: str,
        reactant_gas: str,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        T_start: float,
        T_end: float,
        ramp_rate_k_per_s: float,
        reactant_pressure_bar: float = 0.05,
        reactant_pressure_schedule: Sequence[float] | None = None,
        num_points: int = 200,
        parameters: ThermoKineticParameters | None = None,
    ) -> TemperatureProgramProfile:
        """Simulate a temperature-programmed reduction/oxidation (TPR/TPO).

        Temperature ramps linearly from ``T_start`` at
        ``ramp_rate_k_per_s`` while the reactor flows a reactive atmosphere
        (reducing for TPR, oxidizing for TPO): the reactant gas is held at
        ``reactant_pressure_bar`` (flowing-gas approximation; other gas
        partial pressures are zero) and the surface chemistry runs isobaric.

        The returned profile carries ``consumption_rates`` — the per-site
        reactant consumption rate [1/s] at every time point, whose maximum
        locates the classic reduction/oxidation peak.  With a single
        irreversible Eley-Rideal step the integrated consumption equals the
        initial reducible/oxidizable surface inventory (stoich-adjusted).

        Parameters
        ----------
        mode:
            ``"tpr"`` (reducing atmosphere) or ``"tpo"`` (oxidizing).
        reactant_gas:
            Gas species carrying the reactive atmosphere (e.g. ``"H2"`` for
            TPR, ``"O2"`` for TPO); must be a gas species of the model.
        initial_surface_coverages:
            Adsorbate coverages at the start of the ramp.
        T_start, T_end:
            Start and end temperatures (K).
        ramp_rate_k_per_s:
            Linear ramp rate β (K s⁻¹).
        reactant_pressure_bar:
            Fixed partial pressure of the reactive gas in the atmosphere.
        reactant_pressure_schedule:
            Optional time-resolved reactant partial pressures (``num_points``
            samples over the program), enabling a time-varying atmosphere.
        num_points:
            Number of time points to record.
        parameters:
            Optional explicit kinetic parameters.

        Returns
        -------
        :class:`TemperatureProgramProfile` with ``coordinate`` = time (s),
        ``temperatures`` = T(t) (K) and per-point ``consumption_rates``.
        """
        mode = str(mode).strip().lower()
        if mode not in {"tpr", "tpo"}:
            raise ValueError(f"mode must be 'tpr' or 'tpo' (got {mode!r})")
        if reactant_gas not in self.gas_species:
            raise ValueError(
                f"reactant_gas {reactant_gas!r} is not a gas species "
                f"(available: {list(self.gas_species)})"
            )
        t_end = (float(T_end) - float(T_start)) / max(float(ramp_rate_k_per_s), _EPS)
        coordinate = jnp.linspace(0.0, t_end, int(num_points))
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        n_ads = self.model.n_adsorbates
        n_gas = len(self.gas_species)
        reactant_index = int(self.gas_species.index(reactant_gas))
        beta = float(ramp_rate_k_per_s)
        base_pressure = float(reactant_pressure_bar)
        if reactant_pressure_schedule is not None:
            schedule = jnp.asarray(reactant_pressure_schedule, dtype=float)
            if schedule.ndim != 1 or len(schedule) != int(num_points):
                raise ValueError("reactant_pressure_schedule must have num_points entries")
        else:
            schedule = None
        y0 = jnp.concatenate([theta0, jnp.asarray([T_start], dtype=float)])

        def atmosphere_pressures(time: Any) -> jax.Array:
            if schedule is not None:
                pressure = jnp.interp(time, coordinate, schedule)
            else:
                pressure = jnp.asarray(base_pressure, dtype=float)
            return jnp.where(
                jnp.arange(n_gas) == reactant_index,
                pressure,
                jnp.zeros((n_gas,), dtype=float),
            )

        def rhs(time: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            T = state[-1]
            partial_pressures = atmosphere_pressures(time)
            dtheta = self.model.surface_source_terms(
                theta_ads,
                parameters=parameters,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dT = jnp.asarray(beta, dtype=float)
            return jnp.concatenate([dtheta, jnp.asarray([dT], dtype=float)])

        states = self._integrate(coordinate=coordinate, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        temperatures = states[:, -1]

        def consumption_at(state_t: jax.Array, time: Any) -> jax.Array:
            theta_t = state_t[:n_ads]
            T_t = state_t[-1]
            partial_pressures = atmosphere_pressures(time)
            rates = self.model.gas_source_terms(
                theta_t,
                parameters=parameters,
                temperature=T_t,
                gas_partial_pressures=partial_pressures,
            )
            return -rates[reactant_index]

        consumption_rates = jax.vmap(consumption_at)(states, coordinate)
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return TemperatureProgramProfile(
            coordinate=coordinate,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            temperatures=temperatures,
            mode=mode,
            reactant_gas=reactant_gas,
            consumption_rates=consumption_rates,
        )

    def run_tpr(
        self,
        *,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        T_start: float,
        T_end: float,
        ramp_rate_k_per_s: float,
        reducing_gas: str = "H2",
        reducing_pressure_bar: float = 0.05,
        reducing_pressure_schedule: Sequence[float] | None = None,
        num_points: int = 200,
        parameters: ThermoKineticParameters | None = None,
    ) -> TemperatureProgramProfile:
        """Temperature-programmed reduction (TPR) with a reducing atmosphere."""
        return self.run_temperature_program(
            mode="tpr",
            reactant_gas=reducing_gas,
            initial_surface_coverages=initial_surface_coverages,
            T_start=T_start,
            T_end=T_end,
            ramp_rate_k_per_s=ramp_rate_k_per_s,
            reactant_pressure_bar=reducing_pressure_bar,
            reactant_pressure_schedule=reducing_pressure_schedule,
            num_points=num_points,
            parameters=parameters,
        )

    def run_tpo(
        self,
        *,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array,
        T_start: float,
        T_end: float,
        ramp_rate_k_per_s: float,
        oxidizing_gas: str = "O2",
        oxidizing_pressure_bar: float = 0.05,
        oxidizing_pressure_schedule: Sequence[float] | None = None,
        num_points: int = 200,
        parameters: ThermoKineticParameters | None = None,
    ) -> TemperatureProgramProfile:
        """Temperature-programmed oxidation (TPO) with an oxidizing atmosphere."""
        return self.run_temperature_program(
            mode="tpo",
            reactant_gas=oxidizing_gas,
            initial_surface_coverages=initial_surface_coverages,
            T_start=T_start,
            T_end=T_end,
            ramp_rate_k_per_s=ramp_rate_k_per_s,
            reactant_pressure_bar=oxidizing_pressure_bar,
            reactant_pressure_schedule=oxidizing_pressure_schedule,
            num_points=num_points,
            parameters=parameters,
        )


class ContinuousStirredTankReactor(_BaseReactor):
    """Isothermal dynamic CSTR wrapper."""

    def solve(
        self,
        *,
        feed_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        residence_time: float,
        final_time: float,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> ReactorProfile:
        coordinate = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(final_time),
            num_points=num_points,
        )
        feed = _pack_gas_values(self.gas_species, feed_molar_flows)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        y0 = jnp.concatenate([theta0, feed])
        tau = float(residence_time)
        n_ads = self.model.n_adsorbates
        loading = float(self.site_loading_mol)
        resolved_params = self.model._resolve_kinetic_parameters(None, self.model.temperature)
        param_leaves_list, param_treedef = jax.tree_util.tree_flatten(resolved_params)
        param_leaves = tuple(param_leaves_list)

        def _make_rhs() -> Callable[[Any, Any, Any], Any]:
            model = self.model

            def rhs(_time: Any, state: Any, args: Any) -> Any:
                feed_in, tau_in, load_in, p_bar_in, p_leaves = args
                params_in = jax.tree_util.tree_unflatten(param_treedef, p_leaves)
                theta_ads = state[:n_ads]
                outlet = state[n_ads:]
                partial_pressures = _partial_pressures_from_amounts(outlet, p_bar_in)
                dtheta = model.surface_source_terms(
                    theta_ads,
                    parameters=params_in,
                    gas_partial_pressures=partial_pressures,
                )
                dflow = (feed_in - outlet) / jnp.maximum(tau_in, _EPS) + (
                    load_in
                    * model.gas_source_terms(
                        theta_ads,
                        parameters=params_in,
                        gas_partial_pressures=partial_pressures,
                    )
                )
                return jnp.concatenate([dtheta, dflow])

            return rhs

        states = self._cached_integrate(
            cache_key=("cstr_isothermal", param_treedef),
            coordinate=coordinate,
            y0=y0,
            build_rhs=_make_rhs,
            args=(
                feed,
                jnp.asarray(tau, dtype=float),
                jnp.asarray(loading, dtype=float),
                jnp.asarray(self.model.pressure_bar, dtype=float),
                param_leaves,
            ),
        )
        adsorbates = states[:, :n_ads]
        molar_flows = states[:, n_ads:]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfile(
            coordinate=coordinate,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_flows=molar_flows,
        )

    def solve_nonadiabatic(
        self,
        *,
        feed_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        residence_time: float,
        final_time: float,
        reaction_enthalpies: Mapping[str, float] | Sequence[float] | jax.Array,
        heat_capacity_j_per_mol_k: float,
        total_heat_capacity_j_per_k: float,
        inlet_temperature: float | None = None,
        heat_transfer_coefficient: float = 0.0,
        wall_temperature: float | None = None,
        radiation_emissivity: float | None = None,
        radiation_view_factor: float | None = None,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> ReactorProfileWithTemperature:
        """Solve a non-isothermal dynamic CSTR with energy balance.

        ODE state is ``[theta_ads, F_out, T]``.

        ``dT/dt = [Q_rxn + F_in*Cp*(T_in - T) + h*A*(T_wall - T)] / (m*Cp_mix)``

        Parameters
        ----------
        reaction_enthalpies:
            DeltaH_rxn per mechanism step in eV.
        heat_capacity_j_per_mol_k:
            Molar heat capacity of the gas mixture [J/(mol*K)].
        total_heat_capacity_j_per_k:
            Total thermal mass m*Cp [J/K].
        inlet_temperature:
            Feed temperature [K]. Defaults to model temperature.
        heat_transfer_coefficient:
            Overall h*A [W/K]; 0 = adiabatic.
        wall_temperature:
            Wall temperature [K]; required when h > 0.
        radiation_emissivity:
            Surface emissivity (0-1). None = no radiation.
        radiation_view_factor:
            View factor * area [m^2]. None = no radiation.
        """
        coordinate_arr = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(final_time),
            num_points=num_points,
        )
        feed = _pack_gas_values(self.gas_species, feed_molar_flows)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        T0 = float(self.model.temperature)
        T_in = float(inlet_temperature) if inlet_temperature is not None else T0

        if isinstance(reaction_enthalpies, Mapping):
            labels = list(self.model.network.reaction_labels)
            dh_arr = jnp.asarray(
                [float(reaction_enthalpies.get(lab, 0.0)) for lab in labels], dtype=float
            )
        else:
            dh_arr = jnp.asarray(reaction_enthalpies, dtype=float)
        dh_j = dh_arr * _EV_TO_J_PER_MOL

        tau = float(residence_time)
        n_ads = self.model.n_adsorbates
        loading = self.site_loading_mol
        mCp = float(total_heat_capacity_j_per_k)
        cp = float(heat_capacity_j_per_mol_k)
        h_coeff = float(heat_transfer_coefficient)
        T_wall = float(wall_temperature) if wall_temperature is not None else T0
        rad_eps = radiation_emissivity
        rad_fA = radiation_view_factor
        F_in_total = jnp.sum(feed)

        y0 = jnp.concatenate([theta0, feed, jnp.asarray([T0], dtype=float)])

        def rhs(_time: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            outlet = state[n_ads:-1]
            T = state[-1]
            partial_pressures = _partial_pressures_from_amounts(outlet, self.model.pressure_bar)
            rates = self.model.net_rates_array(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dtheta = self.model.surface_source_terms(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dflow = (feed - outlet) / max(tau, _EPS) + loading * self.model.gas_source_terms(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            # ``net_rates_array`` returns per-site rates [1/s]; the reaction
            # heat −Σ r_j·ΔH_j is per-site power [J/(s·site)] and must be
            # multiplied by the total site loading to obtain the absolute
            # heat source [W] that balances the absolute flow-enthalpy and
            # wall/radiation terms (dflow already scales gas_source_terms by
            # ``loading``).
            q_rxn_and_wall = energy_source_term(
                loading * rates,
                dh_j,
                h_coeff,
                T_wall,
                T,
                radiation_emissivity=rad_eps,
                radiation_view_factor=rad_fA,
            )
            # Flow enthalpy: F_in * Cp * (T_in - T)
            q_flow = F_in_total * cp * (T_in - T)
            dT = (q_rxn_and_wall + q_flow) / jnp.maximum(mCp, _EPS)
            return jnp.concatenate([dtheta, dflow, jnp.asarray([dT], dtype=float)])

        states = self._integrate(coordinate=coordinate_arr, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        molar_flows = states[:, n_ads:-1]
        temperatures = states[:, -1]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfileWithTemperature(
            coordinate=coordinate_arr,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_flows=molar_flows,
            temperatures=temperatures,
        )

    def solve_residence_balance(
        self,
        *,
        feed_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        residence_time: float | None = None,
        cstr_res: float | None = None,
        cstr_load: float | None = None,
        max_iterations: int = 200,
        tolerance: float = 1.0e-9,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> CstrGasBalance:
        """Solve the open-CSTR steady gas balance (CSTR_RES / CSTR_LOAD style).

        For an open, well-mixed CSTR at steady state the outlet molar flows
        satisfy the residence-time gas balance

        ``F_out = F_in + tau * loading * gas_source_terms(theta_ss, p(F_out))``

        with coverages at their steady state ``theta_ss`` for the current gas
        composition.  This method iterates the coupled fixed point:

        1. given ``F_out``, solve ``theta_ss`` at partial pressures ``p(F_out)``;
        2. update ``F_out`` with the residence-time balance above.

        ``cstr_res`` overrides ``residence_time`` and ``cstr_load`` overrides
        the reactor's site loading (matching the legacy CSTR_RES/CSTR_LOAD
        parameter style).  Damped updates (relaxation 0.5) keep the fixed
        point stable for large residence times.  If the balance does not
        converge within ``max_iterations`` the last iterate is returned with
        ``converged=False`` (no silent truncation).

        Returns
        -------
        :class:`CstrGasBalance` with outlet flows, converged coverages,
        per-species balance residuals and iteration bookkeeping.
        """
        tau = float(cstr_res) if cstr_res is not None else residence_time
        if tau is None or tau <= 0.0:
            raise ValueError("residence_time (or cstr_res) must be > 0")
        loading = float(cstr_load) if cstr_load is not None else self.site_loading_mol
        feed = _pack_gas_values(self.gas_species, feed_molar_flows)
        if jnp.any(feed < 0.0):
            raise ValueError("feed_molar_flows must be >= 0")
        F_out = jnp.asarray(feed, dtype=float)
        theta_ss = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        relax = 0.5

        converged = False
        iterations = 0
        residual = jnp.full_like(F_out, jnp.inf)
        for _ in range(int(max_iterations)):
            iterations += 1
            partial_pressures = _partial_pressures_from_amounts(F_out, self.model.pressure_bar)
            theta_ss = self.model.solve_steady_state_coverages(
                initial_guess=theta_ss,
                parameters=parameters,
                gas_partial_pressures=partial_pressures,
            )
            production = self.model.gas_source_terms(
                theta_ss,
                parameters=parameters,
                gas_partial_pressures=partial_pressures,
            )
            F_next = feed + tau * loading * production
            residual = jnp.abs(F_next - F_out)
            F_out = F_out + relax * (F_next - F_out)
            if float(jnp.max(residual)) <= float(tolerance):
                converged = True
                break

        # One final coverage solve at the converged composition.
        partial_pressures = _partial_pressures_from_amounts(F_out, self.model.pressure_bar)
        theta_ss = self.model.solve_steady_state_coverages(
            initial_guess=theta_ss,
            parameters=parameters,
            gas_partial_pressures=partial_pressures,
        )
        balance_residual = (
            feed
            + tau
            * loading
            * self.model.gas_source_terms(
                theta_ss,
                parameters=parameters,
                gas_partial_pressures=partial_pressures,
            )
            - F_out
        )
        return CstrGasBalance(
            inlet_flows=jnp.asarray(feed, dtype=float),
            outlet_flows=F_out,
            surface_coverages=self.model.full_coverages(theta_ss),
            residence_time=tau,
            site_loading_mol=loading,
            converged=converged,
            iterations=iterations,
            max_balance_residual=float(jnp.max(jnp.abs(balance_residual))),
            gas_species=self.gas_species,
        )

    def solve_with_mass_transfer(
        self,
        *,
        feed_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        residence_time: float,
        mass_transfer_conductances: float | Mapping[str, float] | Sequence[float] | jax.Array,
        final_time: float,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        initial_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        total_pressure_bar: float | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> Any:
        """Solve open CSTR transient balance coupled with external film mass transfer."""
        from hetkin.meanfield.mass_transfer import solve_cstr_with_mass_transfer

        return solve_cstr_with_mass_transfer(
            self,
            feed_molar_flows=feed_molar_flows,
            residence_time=residence_time,
            mass_transfer_conductances=mass_transfer_conductances,
            final_time=final_time,
            num_points=num_points,
            coordinate=coordinate,
            initial_surface_coverages=initial_surface_coverages,
            initial_molar_flows=initial_molar_flows,
            total_pressure_bar=total_pressure_bar,
            parameters=parameters,
        )


class PlugFlowReactor(_BaseReactor):
    """Space-time parameterized PFR wrapper."""

    def solve(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        space_time: float,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> ReactorProfile:
        coordinate = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(length),
            num_points=num_points,
        )
        # Integrate over the dimensionless axial coordinate x = z / L in [0, 1]
        # (the "dimensionless-length parameterisation"): with fixed space time
        # τ and site loading the conversion is independent of the physical
        # length L.  The ODEs are dθ/dx = τ·r_surf and dF/dx = loading·r_gas,
        # so τ enters only through the coverage relaxation along the axis.
        dimensionless_coordinate = jnp.asarray(coordinate, dtype=float) / max(float(length), _EPS)
        inlet = _pack_gas_values(self.gas_species, inlet_molar_flows)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        y0 = jnp.concatenate([theta0, inlet])
        tau = float(space_time)
        n_ads = self.model.n_adsorbates
        axial_rhs = getattr(self.model, "axial_rhs", None)

        loading = self.site_loading_mol

        if axial_rhs is not None:

            def rhs(_position: Any, state: Any, _args: Any) -> Any:
                theta_ads = state[:n_ads]
                flow = state[n_ads:]
                dtheta, dflow = axial_rhs(_position, theta_ads, flow, space_time=tau)
                return jnp.concatenate(
                    [jnp.asarray(dtheta, dtype=float), jnp.asarray(dflow, dtype=float)]
                )

            states = self._integrate(coordinate=dimensionless_coordinate, y0=y0, rhs=rhs)
        else:
            resolved_params = self.model._resolve_kinetic_parameters(None, self.model.temperature)
            param_leaves_list, param_treedef = jax.tree_util.tree_flatten(resolved_params)
            param_leaves = tuple(param_leaves_list)

            def _make_pfr_rhs() -> Callable[[Any, Any, Any], Any]:
                model = self.model

                def pfr_rhs(_position: Any, state: Any, args: Any) -> Any:
                    tau_in, load_in, p_bar_in, p_leaves = args
                    params_in = jax.tree_util.tree_unflatten(param_treedef, p_leaves)
                    theta_ads = state[:n_ads]
                    flow = state[n_ads:]
                    partial_pressures = _partial_pressures_from_amounts(flow, p_bar_in)
                    dtheta = tau_in * model.surface_source_terms(
                        theta_ads,
                        parameters=params_in,
                        gas_partial_pressures=partial_pressures,
                    )
                    dflow = load_in * model.gas_source_terms(
                        theta_ads,
                        parameters=params_in,
                        gas_partial_pressures=partial_pressures,
                    )
                    return jnp.concatenate([dtheta, dflow])

                return pfr_rhs

            states = self._cached_integrate(
                cache_key=("pfr_isothermal", param_treedef),
                coordinate=dimensionless_coordinate,
                y0=y0,
                build_rhs=_make_pfr_rhs,
                args=(
                    jnp.asarray(tau, dtype=float),
                    jnp.asarray(float(loading), dtype=float),
                    jnp.asarray(self.model.pressure_bar, dtype=float),
                    param_leaves,
                ),
            )
        adsorbates = states[:, :n_ads]
        molar_flows = states[:, n_ads:]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfile(
            coordinate=coordinate,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_flows=molar_flows,
        )

    def solve_nonadiabatic(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        space_time: float,
        reaction_enthalpies: Mapping[str, float] | Sequence[float] | jax.Array,
        heat_capacity_j_per_mol_k: float,
        molar_density_mol_per_m3: float,
        heat_transfer_coefficient: float = 0.0,
        heat_transfer_area_m2: float = 1.0,
        wall_temperature: float | None = None,
        radiation_emissivity: float | None = None,
        radiation_view_factor: float | None = None,
        thermo_models: dict[str, ThermoModel] | None = None,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> ReactorProfileWithTemperature:
        """Solve a non-isothermal PFR with an energy balance equation.

        Appends a temperature state ``T`` to the ODE on the dimensionless
        axial coordinate ``x = z / L``:

        ``dT/dx = [-sum_i F_scale r_i dH_i + h*A*(T_wall - T) + Q_rad]
        / (F_total * Cp_mix)``

        The wall term uses the heat-exchange area: ``h * A`` in W/K.

        Parameters
        ----------
        reaction_enthalpies:
            DeltaH_rxn per mechanism step in eV (dict keyed by reaction label, or array).
            Used as constant fallback; when *thermo_models* is provided DeltaH(T) is
            computed dynamically.
        heat_capacity_j_per_mol_k:
            Molar heat capacity of the gas mixture (J mol^-1 K^-1).
            Used as constant fallback when *thermo_models* is not provided.
        molar_density_mol_per_m3:
            Accepted for interface compatibility; not used by the solve.  The
            dimensionless-length energy balance divides the absolute heat
            source by the local molar flow ``F_total * Cp_mix``, so the inlet
            molar density (or the velocity) cancels out of ``dT/dx``.
        heat_transfer_coefficient:
            Overall convective heat transfer coefficient h (W m^-2 K^-1);
            0 = adiabatic.
        heat_transfer_area_m2:
            Heat-exchange area A (m^2) multiplying ``h``; must be positive
            and finite.  The default 1.0 keeps ``h * A`` numerically equal to
            the historical ``h`` treated as W/K.
        wall_temperature:
            Wall temperature (K); required when h > 0.
        radiation_emissivity:
            Surface emissivity (0-1). None = no radiation.
        radiation_view_factor:
            View factor * area [m^2]. None = no radiation.
        thermo_models:
            Per-species thermo models with ``cp_j_mol_k_jax`` and ``h_j_mol_jax``
            methods. When provided, Cp(T) and DeltaH(T) are evaluated dynamically.
        """
        coordinate_arr = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(length),
            num_points=num_points,
        )
        # Same dimensionless axial coordinate x = z / L in [0, 1] as the
        # isothermal PFR solve: conversion depends on space time τ and site
        # loading only, never on the physical length L.
        dimensionless_coordinate = jnp.asarray(coordinate_arr, dtype=float) / max(
            float(length), _EPS
        )
        inlet = _pack_gas_values(self.gas_species, inlet_molar_flows)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        T0 = float(self.model.temperature)

        if isinstance(reaction_enthalpies, Mapping):
            labels = list(self.model.network.reaction_labels)
            dh_arr = jnp.asarray(
                [float(reaction_enthalpies.get(lab, 0.0)) for lab in labels], dtype=float
            )
        else:
            dh_arr = jnp.asarray(reaction_enthalpies, dtype=float)
        dh_j = dh_arr * _EV_TO_J_PER_MOL

        tau = float(space_time)
        cp = float(heat_capacity_j_per_mol_k)
        # ``molar_density_mol_per_m3`` is accepted for interface
        # compatibility but intentionally unused: the dimensionless-length
        # energy balance below divides the absolute heat source by the local
        # molar flow ``F_total * Cp_mix``, so the inlet density/velocity
        # factor cancels out of dT/dx (see docstring).
        del molar_density_mol_per_m3
        h_coeff = float(heat_transfer_coefficient)
        heat_transfer_area = float(heat_transfer_area_m2)
        if not (heat_transfer_area > 0.0) or not math.isfinite(heat_transfer_area):
            raise ValueError("heat_transfer_area_m2 must be positive and finite")
        # ``heat_transfer_coefficient`` is declared in W m^-2 K^-1; the wall
        # term needs the area-scaled W/K value.
        h_area_w_per_k = h_coeff * heat_transfer_area
        T_wall = float(wall_temperature) if wall_temperature is not None else T0
        rad_eps = radiation_emissivity
        rad_fA = radiation_view_factor
        loading = self.site_loading_mol

        use_dynamic_thermo = thermo_models is not None and len(thermo_models) > 0
        gas_species_names = self.model.gas_species
        all_species_names = tuple(self.model.network.species_names)
        stoich_mat = self.model.network.stoichiometric_matrix

        n_ads = self.model.n_adsorbates
        y0 = jnp.concatenate([theta0, inlet, jnp.asarray([T0], dtype=float)])

        def rhs(_position: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            flow = state[n_ads:-1]
            T = state[-1]
            partial_pressures = _partial_pressures_from_amounts(flow, self.model.pressure_bar)
            rates = self.model.net_rates_array(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            # Same τ-scaled coverage/flow ODEs as the isothermal PFR solve:
            # dθ/dx = τ·r_surf, dF/dx = loading·r_gas.  ``loading`` converts
            # the per-site gas production [1/s] to absolute molar rates
            # [mol/s].
            dtheta = tau * self.model.surface_source_terms(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )
            dflow = loading * self.model.gas_source_terms(
                theta_ads,
                temperature=T,
                gas_partial_pressures=partial_pressures,
            )

            # Dynamic thermo: temperature-dependent DeltaH and Cp
            if use_dynamic_thermo:
                dh_j_dynamic = heat_of_reaction(
                    stoich_mat, thermo_models, all_species_names, T  # type: ignore[arg-type]
                )
                flow_clipped = jnp.maximum(flow, 0.0)
                mole_fracs = flow_clipped / jnp.maximum(jnp.sum(flow_clipped), 1.0e-30)
                cp_dynamic = gas_mixture_heat_capacity(
                    thermo_models, mole_fracs, gas_species_names, T  # type: ignore[arg-type]
                )
            else:
                dh_j_dynamic = dh_j
                cp_dynamic = jnp.asarray(cp, dtype=float)

            # ``net_rates_array`` returns per-site rates [1/s]; multiplying by
            # ``loading`` gives [mol/s], so Q [J/s] divided by total heat
            # capacity flow rate F_total * Cp [J/(s*K)] gives dT/dx [K].
            q_total = energy_source_term(
                loading * rates,
                dh_j_dynamic,
                h_area_w_per_k,
                T_wall,
                T,
                radiation_emissivity=rad_eps,
                radiation_view_factor=rad_fA,
            )
            f_total = jnp.maximum(jnp.sum(jnp.maximum(flow, 0.0)), 1.0e-30)
            dT = q_total / jnp.maximum(f_total * cp_dynamic, 1.0e-30)
            return jnp.concatenate([dtheta, dflow, jnp.asarray([dT], dtype=float)])

        states = self._integrate(coordinate=dimensionless_coordinate, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        molar_flows_out = states[:, n_ads:-1]
        temperatures = states[:, -1]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        return ReactorProfileWithTemperature(
            coordinate=coordinate_arr,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_flows=molar_flows_out,
            temperatures=temperatures,
        )

    def solve_with_pressure_drop(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        space_time: float,
        friction_coefficient: float = 0.0,
        inlet_pressure_bar: float | None = None,
        ergun_params: Mapping[str, float] | None = None,
        site_loading_mol: float | None = None,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> ReactorProfileWithPressure:
        """Solve an isothermal PFR with an axial momentum (friction) balance.

        The ODE state is ``[theta_ads, F_i, P]`` on the same dimensionless
        axial coordinate ``x = z/L`` as :meth:`solve`.  The continuity
        constraint couples the gas balance to the local pressure: species
        partial pressures follow ``p_i = y_i * P`` with mole fractions from
        the continuity-resolved flows, and the superficial velocity adjusts
        as ``u(x) prop F_total(x) * T / P(x)`` (ideal-gas continuity; the
        volumetric-flow profile is returned on the profile).

        Momentum (friction) closure — the axial pressure gradient in bar per
        unit dimensionless length:

        - lumped Darcy-style term: ``dP/dx = -friction_coefficient * P *
          F_total / F0_total`` (``friction_coefficient = 0`` restores the
          constant-pressure limit exactly);
        - optional Ergun term: when ``ergun_params`` carries
          ``molar_mass_kg_mol``, ``cross_section_area_m2``,
          ``particle_diameter_m``, ``void_fraction`` and ``viscosity_pa_s``,
          :func:`packed_bed_friction_term` adds the physical Ergun drop.

        Both terms are non-negative, so the pressure decreases monotonically
        along the bed whenever any friction is active.

        Parameters
        ----------
        inlet_molar_flows:
            Inlet molar flows; same meaning as :meth:`solve`.
        length:
            Reactor length; same meaning as :meth:`solve`.
        space_time:
            Space time; same meaning as :meth:`solve`.
        num_points:
            Discretization points; same meaning as :meth:`solve`.
        coordinate:
            Axial coordinate grid; same meaning as :meth:`solve`.
        initial_surface_coverages:
            Initial coverages; same meaning as :meth:`solve`.
        friction_coefficient:
            Dimensionless lumped friction per unit axial length; 0 = no
            pressure drop (exactly the constant-pressure PFR).
        inlet_pressure_bar:
            Pressure at the reactor inlet; defaults to the model pressure.
        ergun_params:
            Optional Ergun friction parameters (see above).

        Returns
        -------
        :class:`ReactorProfileWithPressure` with ``total_pressure`` and the
        continuity-consistent ``volumetric_flows_m3_s``.
        """
        coordinate_arr = _resolve_coordinate(
            coordinate=coordinate,
            stop=float(length),
            num_points=num_points,
        )
        dimensionless_coordinate = jnp.asarray(coordinate_arr, dtype=float) / max(
            float(length), _EPS
        )
        inlet = _pack_gas_values(self.gas_species, inlet_molar_flows)
        theta0 = self.model._coerce_adsorbate_coverages(initial_surface_coverages)
        P_in = (
            float(inlet_pressure_bar) if inlet_pressure_bar is not None else self.model.pressure_bar
        )
        if P_in <= 0.0:
            raise ValueError("inlet_pressure_bar must be > 0")
        y0 = jnp.concatenate([theta0, inlet, jnp.asarray([P_in], dtype=float)])
        tau = float(space_time)
        n_ads = self.model.n_adsorbates
        loading = float(site_loading_mol) if site_loading_mol is not None else self.site_loading_mol
        kappa = max(float(friction_coefficient), 0.0)
        F0_total = float(jnp.sum(inlet))

        ergun = None
        if ergun_params is not None:
            required_keys = (
                "molar_mass_kg_mol",
                "cross_section_area_m2",
                "particle_diameter_m",
                "void_fraction",
                "viscosity_pa_s",
            )
            missing_keys = [key for key in required_keys if key not in ergun_params]
            if missing_keys:
                raise ValueError(f"ergun_params missing required keys: {missing_keys}")
            ergun = {key: float(ergun_params[key]) for key in required_keys}

        def rhs(_position: Any, state: Any, _args: Any) -> Any:
            theta_ads = state[:n_ads]
            flow = state[n_ads:-1]
            P = state[-1]
            partial_pressures = _partial_pressures_from_flow_and_pressure(flow, P)
            dtheta = tau * self.model.surface_source_terms(
                theta_ads,
                gas_partial_pressures=partial_pressures,
            )
            dflow = loading * self.model.gas_source_terms(
                theta_ads,
                gas_partial_pressures=partial_pressures,
            )
            F_total = jnp.maximum(jnp.sum(jnp.maximum(flow, 0.0)), 1.0e-30)
            lumped_term = kappa * P * F_total / max(F0_total, _EPS)
            ergun_term: float | jax.Array = 0.0
            if ergun is not None:
                ergun_pa_per_m = packed_bed_friction_term(
                    pressure_bar=P,
                    total_flow_mol_s=F_total,
                    temperature_k=self.model.temperature,
                    **ergun,
                )
                ergun_term = float(length) * ergun_pa_per_m / 1.0e5
            dP = -(lumped_term + ergun_term)
            return jnp.concatenate([dtheta, dflow, jnp.asarray([dP], dtype=float)])

        states = self._integrate(coordinate=dimensionless_coordinate, y0=y0, rhs=rhs)
        adsorbates = states[:, :n_ads]
        molar_flows_out = states[:, n_ads:-1]
        pressures = states[:, -1]
        surface_coverages = jax.vmap(self.model.full_coverages)(adsorbates)
        volumetric_flows = (
            jnp.maximum(jnp.sum(jnp.maximum(molar_flows_out, 0.0), axis=1), 1.0e-30)
            * _R_GAS_J_PER_MOL_K
            * self.model.temperature
            / (jnp.maximum(pressures, _EPS) * 1.0e5)
        )
        return ReactorProfileWithPressure(
            coordinate=coordinate_arr,
            surface_coverages=surface_coverages,
            surface_species=self._surface_species(),
            gas_species=self.gas_species,
            molar_flows=molar_flows_out,
            total_pressure=pressures,
            volumetric_flows_m3_s=volumetric_flows,
            inlet_pressure_bar=P_in,
        )

    def solve_with_bed(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        cross_section_area_m2: float,
        bed_density_kg_m3: float,
        site_density_mol_per_kg: float,
        void_fraction: float = 0.4,
        friction_coefficient: float = 0.0,
        particle_diameter_m: float | None = None,
        viscosity_pa_s: float | None = None,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    ) -> BedReactorProfile:
        """Slab-PFR physicalized through packed-bed parameters.

        The catalyst mass follows the solid-density convention

        ``m_cat = bed_density_kg_m3 * (1 - void_fraction) * A * L``,

        the total site loading is ``site_density_mol_per_kg * m_cat``, and the
        space time derives from the loading and the total feed rate:

        ``tau = loading / F_in_total``.

        The coverage/flow ODEs are then the standard dimensionless-length PFR
        ODEs (optionally with the axial pressure-drop balance of
        :meth:`solve_with_pressure_drop`), so bed parameters enter through
        ``tau`` and the friction closure only.  Increasing the site density
        (or bed density) raises the loading, raises ``tau`` and therefore the
        conversion — the physically expected "more catalyst, more product"
        trend.

        Parameters
        ----------
        inlet_molar_flows:
            Inlet molar flows (mol/s).
        length:
            Bed length (m); axial profile coordinate.
        cross_section_area_m2:
            Bed cross-section area (m^2).
        bed_density_kg_m3:
            Solid (skeletal) catalyst density (kg/m^3).
        site_density_mol_per_kg:
            Surface site density per kg of catalyst (mol/kg).
        void_fraction:
            Bed void fraction epsilon in (0, 1).
        friction_coefficient, particle_diameter_m, viscosity_pa_s:
            Optional axial pressure-drop closure (lumped and/or Ergun), see
            :meth:`solve_with_pressure_drop`.

        Returns
        -------
        :class:`BedReactorProfile` with the derived bed parameters attached.
        """
        if length <= 0.0 or cross_section_area_m2 <= 0.0:
            raise ValueError("length and cross_section_area_m2 must be > 0")
        if bed_density_kg_m3 <= 0.0 or site_density_mol_per_kg <= 0.0:
            raise ValueError("bed_density_kg_m3 and site_density_mol_per_kg must be > 0")
        if not 0.0 < void_fraction < 1.0:
            raise ValueError("void_fraction must be in (0, 1)")
        inlet = _pack_gas_values(self.gas_species, inlet_molar_flows)
        F_in_total = float(jnp.sum(inlet))
        if F_in_total <= 0.0:
            raise ValueError("inlet_molar_flows must be non-empty")
        volume_bed_m3 = float(cross_section_area_m2) * float(length)
        catalyst_mass_kg = float(bed_density_kg_m3) * (1.0 - float(void_fraction)) * volume_bed_m3
        loading_mol = float(site_density_mol_per_kg) * catalyst_mass_kg
        space_time_s = loading_mol / F_in_total
        ergun_params = None
        if particle_diameter_m is not None or viscosity_pa_s is not None:
            if particle_diameter_m is None or viscosity_pa_s is None:
                raise ValueError(
                    "both particle_diameter_m and viscosity_pa_s are required for Ergun friction"
                )
            ergun_params = {
                "molar_mass_kg_mol": _estimate_feed_molar_mass(inlet, self.gas_species),
                "cross_section_area_m2": float(cross_section_area_m2),
                "particle_diameter_m": float(particle_diameter_m),
                "void_fraction": float(void_fraction),
                "viscosity_pa_s": float(viscosity_pa_s),
            }
        profile = self.solve_with_pressure_drop(
            inlet_molar_flows=inlet,
            length=float(length),
            space_time=space_time_s,
            friction_coefficient=float(friction_coefficient),
            ergun_params=ergun_params,
            site_loading_mol=loading_mol,
            num_points=num_points,
            coordinate=coordinate,
            initial_surface_coverages=initial_surface_coverages,
        )
        bed_parameters = {
            "bed_volume_m3": volume_bed_m3,
            "catalyst_mass_kg": catalyst_mass_kg,
            "site_loading_mol": loading_mol,
            "void_fraction": float(void_fraction),
            "bulk_density_kg_m3": float(bed_density_kg_m3),
            "space_time_s": space_time_s,
            "cross_section_area_m2": float(cross_section_area_m2),
        }
        return BedReactorProfile(
            coordinate=profile.coordinate,
            surface_coverages=profile.surface_coverages,
            surface_species=profile.surface_species,
            gas_species=profile.gas_species,
            molar_flows=profile.molar_flows,
            total_pressure=profile.total_pressure,
            volumetric_flows_m3_s=profile.volumetric_flows_m3_s,
            inlet_pressure_bar=profile.inlet_pressure_bar,
            bed_parameters=bed_parameters,
        )

    def solve_with_mass_transfer(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        space_time: float,
        mass_transfer_conductances: float | Mapping[str, float] | Sequence[float] | jax.Array,
        num_points: int = 64,
        coordinate: Sequence[float] | jax.Array | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        total_pressure_bar: float | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> Any:
        """Solve isothermal PFR coupled with external gas-solid film resistance."""
        from hetkin.meanfield.mass_transfer import solve_pfr_with_mass_transfer

        return solve_pfr_with_mass_transfer(
            self,
            inlet_molar_flows=inlet_molar_flows,
            length=length,
            space_time=space_time,
            mass_transfer_conductances=mass_transfer_conductances,
            num_points=num_points,
            coordinate=coordinate,
            initial_surface_coverages=initial_surface_coverages,
            total_pressure_bar=total_pressure_bar,
            parameters=parameters,
        )

    def solve_axial_dispersion(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        peclet_number: float | Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        superficial_velocity_m_s: float | None = None,
        axial_dispersion_m2_s: (
            float | Mapping[str, float] | Sequence[float] | jax.Array | None
        ) = None,
        num_cells: int = 32,
        total_pressure_bar: float | None = None,
        initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
        parameters: ThermoKineticParameters | None = None,
        max_iterations: int = 120,
        tolerance: float = 1.0e-9,
    ) -> Any:
        """Solve 1D axially dispersed tubular reactor with Danckwerts BCs."""
        from hetkin.meanfield.mass_transfer import solve_pfr_axial_dispersion

        return solve_pfr_axial_dispersion(
            self,
            inlet_molar_flows=inlet_molar_flows,
            length=length,
            peclet_number=peclet_number,
            superficial_velocity_m_s=superficial_velocity_m_s,
            axial_dispersion_m2_s=axial_dispersion_m2_s,
            num_cells=num_cells,
            total_pressure_bar=total_pressure_bar,
            initial_surface_coverages=initial_surface_coverages,
            parameters=parameters,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )

    def solve_with_washcoat(
        self,
        *,
        inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
        length: float,
        space_time: float,
        washcoat: Any,
        num_points: int = 25,
        total_pressure_bar: float | None = None,
        parameters: ThermoKineticParameters | None = None,
    ) -> Any:
        """Solve 1+1D multiscale PFR coupled with a 1D porous washcoat."""
        from hetkin.meanfield.mass_transfer import solve_pfr_with_washcoat

        return solve_pfr_with_washcoat(
            self,
            inlet_molar_flows=inlet_molar_flows,
            length=length,
            space_time=space_time,
            washcoat=washcoat,
            num_points=num_points,
            total_pressure_bar=total_pressure_bar,
            parameters=parameters,
        )


@dataclass(slots=True)
class ReactorProfileWithTemperature(ReactorProfile):
    """ReactorProfile extended with a temperature trajectory.

    The ``temperatures`` field holds the gas-phase temperature (K) at each
    axial position (PFR) or time point (TPD).
    """

    temperatures: jax.Array = None  # type: ignore[assignment]


@dataclass(slots=True)
class ReactorProfileWithPressure(ReactorProfile):
    """ReactorProfile extended with the axial pressure trajectory.

    ``total_pressure`` is the local total pressure (bar) at each axial
    position; ``volumetric_flows_m3_s`` is the ideal-gas volumetric flow
    ``V = F_total R T / P``, which is the continuity-consistent velocity
    diagnostic of the momentum-extended PFR: ``V * P / F_total = R T`` is
    constant along the isothermal bed by construction.
    """

    total_pressure: jax.Array = None  # type: ignore[assignment]
    volumetric_flows_m3_s: jax.Array = None  # type: ignore[assignment]
    inlet_pressure_bar: float = 0.0


@dataclass(slots=True)
class BedReactorProfile(ReactorProfileWithPressure):
    """Pressure profile plus the derived physical bed parameters.

    ``bed_parameters`` carries the resolved bed volume (m^3), catalyst mass
    (kg), total site loading (mol), void fraction, bulk density (kg/m^3),
    cross-section area (m^2) and the space time (s) used by the solve.
    """

    bed_parameters: dict[str, float] = None  # type: ignore[assignment]


@dataclass(slots=True)
class TemperatureProgramProfile(ReactorProfileWithTemperature):
    """TPR/TPO profile extended with the reactive-atmosphere diagnostics.

    ``consumption_rates`` is the per-site consumption rate [1/s] of the
    reactive gas (``reactant_gas``) at each recorded time point; its maximum
    locates the reduction (TPR) or oxidation (TPO) peak.
    """

    mode: str = "tpr"
    reactant_gas: str = ""
    consumption_rates: jax.Array = None  # type: ignore[assignment]


@dataclass(slots=True)
class CstrGasBalance:
    """Steady open-CSTR residence-time gas balance (CSTR_RES/CSTR_LOAD)."""

    inlet_flows: jax.Array
    outlet_flows: jax.Array
    surface_coverages: jax.Array
    residence_time: float
    site_loading_mol: float
    converged: bool
    iterations: int
    max_balance_residual: float
    gas_species: tuple[str, ...]
