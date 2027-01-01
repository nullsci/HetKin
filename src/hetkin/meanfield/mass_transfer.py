"""Heterogeneous 1D mass-transfer coupling for catalytic reactors and washcoats.

Implements three first-class transport closures coupled directly to
:class:`~hetkin.meanfield.model.MicrokineticModel`:

1. **External film mass transfer** (interfacial flux balance
   ``G_m * (p_bulk - p_surf) + loading * r_gas(theta, p_surf) = 0`` with
   Carberry number diagnostics for PFR and CSTR reactors).
2. **1D axial dispersion** (Scharfetter--Gummel exponential finite-volume
   discretization with Danckwerts inlet/outlet boundary conditions).
3. **1D porous catalyst washcoat / pellet reaction--diffusion** (slab,
   cylinder, and sphere conservative FVM with Dirichlet or Robin external film
   boundary condition and Thiele effectiveness factor), plus **1+1D multiscale
   PFR + washcoat** coupling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.units import GAS_CONSTANT_J
from hetkin.meanfield.reactors import (
    ReactorProfile,
    _pack_gas_values,
    _partial_pressures_from_amounts,
    _partial_pressures_from_flow_and_pressure,
)

_INTERFACIAL_SOLVER_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_SS_PTC_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_WASHCOAT_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)
_AXIAL_DISPERSION_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=128)

_GEOMETRY_EXPONENT: dict[str, int] = {
    "slab": 0,
    "cylinder": 1,
    "sphere": 2,
}


@dataclass(slots=True)
class MassTransferReactorProfile(ReactorProfile):
    """Reactor profile extended with bulk/surface pressures and Carberry numbers."""

    bulk_pressures_bar: jax.Array = None  # type: ignore[assignment]
    surface_pressures_bar: jax.Array = None  # type: ignore[assignment]
    carberry_numbers: jax.Array = None  # type: ignore[assignment]
    mass_transfer_conductances: jax.Array = None  # type: ignore[assignment]
    total_pressure_bar: float = 1.0


@dataclass(slots=True)
class AxialDispersionProfile(ReactorProfile):
    """1D axially dispersed tubular reactor profile with Danckwerts BCs."""

    peclet_numbers: jax.Array = None  # type: ignore[assignment]
    bulk_pressures_bar: jax.Array = None  # type: ignore[assignment]
    total_pressure_bar: float = 1.0
    residual_norm: float = 0.0
    converged: bool = False


@dataclass(frozen=True)
class WashcoatPelletProfile:
    """1D intra-particle reaction--diffusion solution inside a porous catalyst."""

    radius_m: jax.Array
    concentrations_mol_m3: jax.Array  # (n_r, n_gas)
    partial_pressures_bar: jax.Array  # (n_r, n_gas)
    coverages: jax.Array  # (n_r, n_surface)
    adsorbate_coverages: jax.Array  # (n_r, n_ads)
    surface_species: tuple[str, ...]
    gas_species: tuple[str, ...]
    effective_gas_rates_per_site_s: jax.Array  # (n_gas,) averaged over catalyst volume
    surface_gas_rates_per_site_s: jax.Array  # (n_gas,) intrinsic at surface/bulk
    effectiveness_factors: jax.Array  # (n_gas,) per gas species
    reaction_rates_per_site_s: jax.Array  # (n_r, n_rxn)
    reaction_labels: tuple[str, ...]
    geometry: str
    residual_norm: float
    converged: bool


@dataclass(slots=True)
class MultiscaleReactorProfile(ReactorProfile):
    """1+1D axial PFR coupled at each station with a 1D porous washcoat."""

    bulk_pressures_bar: jax.Array = None  # type: ignore[assignment]
    washcoat_surface_pressures_bar: jax.Array = None  # type: ignore[assignment]
    effectiveness_factors: jax.Array = None  # type: ignore[assignment]
    washcoat_radial_profiles_bar: jax.Array = None  # type: ignore[assignment]
    washcoat_radius_m: jax.Array = None  # type: ignore[assignment]
    total_pressure_bar: float = 1.0


def _pack_positive_gas_property(
    gas_species: Sequence[str],
    values: float | Mapping[str, float] | Sequence[float] | jax.Array,
    *,
    name: str,
    allow_zero: bool = False,
) -> jax.Array:
    if isinstance(values, (int, float)):
        scalar = float(values)
        if (not allow_zero and scalar <= 0.0) or (allow_zero and scalar < 0.0):
            raise ValueError(f"{name} must be positive")
        return jnp.full((len(gas_species),), scalar, dtype=float)
    if isinstance(values, Mapping):
        arr = jnp.asarray([float(values[sp]) for sp in gas_species], dtype=float)
    else:
        arr = jnp.asarray(values, dtype=float)
    if arr.shape != (len(gas_species),):
        raise ValueError(f"{name} must match gas_species length {len(gas_species)}")
    if (not allow_zero and bool(jnp.any(arr <= 0.0))) or (allow_zero and bool(jnp.any(arr < 0.0))):
        raise ValueError(f"{name} must contain positive entries")
    return arr


def conductances_from_kc_av(
    *,
    kc_m_s: float | Sequence[float] | jax.Array,
    specific_area_m_inv: float,
    reactor_volume_m3: float,
    temperature_k: float,
) -> jax.Array:
    """Convert volumetric film coefficient ``kc * av`` [1/s] to ``mol/(s*bar)``."""
    kc = jnp.asarray(kc_m_s, dtype=float)
    return (
        kc
        * float(specific_area_m_inv)
        * float(reactor_volume_m3)
        * 1.0e5
        / (GAS_CONSTANT_J * float(temperature_k))
    )


def _solve_ss_coverages_fast(
    model: Any,
    parameters: Any,
    temperature: float,
    gas_partial_pressures: jax.Array,
) -> jax.Array:
    """Fast jitted steady-state adsorbate coverages via ``_solve_steady_state_ptc``."""
    if not hasattr(model, "_solve_steady_state_ptc"):
        return cast(
            jax.Array,
            model.solve_steady_state_coverages(
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
            ),
        )
    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(parameters)
    cache_key = (identity_token(model), p_treedef)
    compiled = _SS_PTC_CACHE.get(cache_key)
    if compiled is None:
        n_ads = int(model.n_adsorbates)
        get_model_ptc = weak_object_accessor(model)

        @jax.jit
        def _run_ptc(
            p_leaves_in: tuple[Any, ...],
            t_in: jax.Array,
            g_in: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            params_in = jax.tree_util.tree_unflatten(p_treedef, p_leaves_in)
            # ``_solve_steady_state_ptc`` returns (theta, iterations,
            # converged, residual_norm); unpack in that order so ``conv``
            # below is the convergence flag, not the iteration count.
            th, _it, conv, _rn = get_model_ptc()._solve_steady_state_ptc(
                initial_guess=jnp.zeros((n_ads,), dtype=float),
                parameters=params_in,
                temperature=t_in,
                gas_partial_pressures=g_in,
            )
            return th, conv

        _SS_PTC_CACHE.set(cache_key, _run_ptc, tracked_objects=(model,))
        compiled = _run_ptc

    th_sol, conv = compiled(
        tuple(p_leaves_list),
        jnp.asarray(float(temperature), dtype=float),
        jnp.asarray(gas_partial_pressures, dtype=float),
    )
    if bool(conv):
        return cast(jax.Array, th_sol)
    return cast(
        jax.Array,
        model.solve_steady_state_coverages(
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        ),
    )


def _get_interfacial_pressure_solver(
    model: Any,
    p_treedef: Any,
    float_mask: tuple[bool, ...],
    n_gas: int,
    max_iters: int,
) -> Any:
    cache_key = (identity_token(model), p_treedef, float_mask, int(n_gas), int(max_iters))
    cached = _INTERFACIAL_SOLVER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    get_model_if = weak_object_accessor(model)

    eye_np = np.eye(int(n_gas), dtype=float)
    alphas_np = np.asarray((1.0, 0.5, 0.25, 0.1, 0.02), dtype=float)

    def _assemble_params(
        float_p: tuple[jax.Array, ...],
        nonfloat_p: tuple[Any, ...],
    ) -> Any:
        merged: list[Any] = []
        f_it = iter(float_p)
        nf_it = iter(nonfloat_p)
        for is_f in float_mask:
            merged.append(next(f_it) if is_f else next(nf_it))
        return jax.tree_util.tree_unflatten(p_treedef, merged)

    def _residual(
        p_s: jax.Array,
        th: jax.Array,
        pb: jax.Array,
        inv_da: jax.Array,
        float_p: tuple[jax.Array, ...],
        nonfloat_p: tuple[Any, ...],
        t_in: jax.Array,
    ) -> jax.Array:
        safe_p = jnp.maximum(p_s, 0.0)
        params_in = _assemble_params(float_p, nonfloat_p)
        r_gas = get_model_if().gas_source_terms(
            th,
            parameters=params_in,
            temperature=t_in,
            gas_partial_pressures=safe_p,
        )
        return cast(jax.Array, (pb - safe_p) + inv_da * r_gas)

    @jax.custom_jvp
    def _implicit_solve(
        th: jax.Array,
        pb: jax.Array,
        inv_da: jax.Array,
        float_p: tuple[jax.Array, ...],
        nonfloat_p: tuple[Any, ...],
        t_in: jax.Array,
    ) -> jax.Array:
        eye = jnp.asarray(eye_np, dtype=float)
        alphas = jnp.asarray(alphas_np, dtype=float)

        def res_p(p_s: jax.Array) -> jax.Array:
            return _residual(p_s, th, pb, inv_da, float_p, nonfloat_p, t_in)

        f0 = res_p(pb)
        norm0 = jnp.linalg.norm(f0)
        tol = jnp.maximum(1.0e-12, 1.0e-11 * jnp.maximum(jnp.max(pb), 1.0))

        def cond(carry: tuple[Any, ...]) -> jax.Array:
            it, _p, _f, norm = carry
            return cast(jax.Array, (it < max_iters) & (norm > tol))

        def body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
            it, p_cur, f_cur, norm_cur = carry
            jac = jax.jacfwd(res_p)(p_cur)
            step = jnp.linalg.solve(jac - 1.0e-12 * eye, -f_cur)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

            def _try(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                pc = jnp.maximum(p_cur + a * step, 0.0)
                fc = res_p(pc)
                nc = jnp.linalg.norm(fc)
                return jnp.where(jnp.isfinite(nc), nc, jnp.inf), pc, fc

            ncs, pcs, fcs = jax.vmap(_try)(alphas)
            best = jnp.argmin(ncs)
            improved = ncs[best] < norm_cur
            np_val = jnp.where(improved, pcs[best], p_cur)
            nf_val = jnp.where(improved, fcs[best], f_cur)
            nn_val = jnp.where(improved, ncs[best], norm_cur)
            return it + 1, np_val, nf_val, nn_val

        _, p_sol, _, _ = jax.lax.while_loop(
            cond, body, (jnp.asarray(0, dtype=jnp.int32), pb, f0, norm0)
        )
        return jnp.maximum(p_sol, 0.0)

    @_implicit_solve.defjvp
    def _implicit_solve_jvp(
        primals: tuple[Any, ...], tangents: tuple[Any, ...]
    ) -> tuple[jax.Array, jax.Array]:
        th, pb, inv_da, float_p, nonfloat_p, t_in = primals
        dth, dpb, dinv_da, dfloat_p, _dnonfloat_p, dt_in = tangents
        p_sol = _implicit_solve(th, pb, inv_da, float_p, nonfloat_p, t_in)

        def _zero_safe(primal: jax.Array, tangent: Any) -> jax.Array:
            if type(tangent).__name__ in {"Zero", "SymbolicZero"} or (
                hasattr(tangent, "dtype") and tangent.dtype == jax.float0
            ):
                return jnp.zeros_like(primal)
            return cast(jax.Array, tangent)

        zero_safe_fp = tuple(_zero_safe(p, dp) for p, dp in zip(float_p, dfloat_p, strict=True))
        _, r_dot_inputs = jax.jvp(
            lambda th_, pb_, id_, fp_, ti_: _residual(p_sol, th_, pb_, id_, fp_, nonfloat_p, ti_),
            (th, pb, inv_da, float_p, t_in),
            (
                _zero_safe(th, dth),
                _zero_safe(pb, dpb),
                _zero_safe(inv_da, dinv_da),
                zero_safe_fp,
                _zero_safe(t_in, dt_in),
            ),
        )
        jac_p = jax.jacfwd(lambda ps: _residual(ps, th, pb, inv_da, float_p, nonfloat_p, t_in))(
            p_sol
        )
        eye = jnp.asarray(eye_np, dtype=float)
        dp_sol = jnp.linalg.solve(jac_p - 1.0e-12 * eye, -r_dot_inputs)
        dp_sol = jnp.where((p_sol <= 0.0) & (dp_sol < 0.0), 0.0, dp_sol)
        dp_sol = jnp.where(jnp.isfinite(dp_sol), dp_sol, 0.0)
        return p_sol, dp_sol

    _INTERFACIAL_SOLVER_CACHE.set(cache_key, _implicit_solve, tracked_objects=(model,))
    return _implicit_solve


def _solve_interfacial_pressures_jax(
    model: Any,
    theta_ads: jax.Array,
    p_bulk: jax.Array,
    *,
    inv_damkohler_scale: jax.Array,
    parameters: Any,
    temperature: jax.Array,
    max_iters: int = 24,
) -> jax.Array:
    """Solve ``(p_bulk - p_surf) + (loading / G_m) * r_gas(theta, p_surf) = 0`` in JAX.

    Uses a cached module-level Implicit Function Theorem ``custom_jvp`` solver
    so implicit ODE integrators never differentiate the Newton ``while_loop``
    and no closed-over tracers can leak.
    """
    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(parameters)
    float_mask = tuple(
        bool(jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)) for leaf in p_leaves_list
    )
    float_p = tuple(
        jnp.asarray(leaf, dtype=float)
        for leaf, is_f in zip(p_leaves_list, float_mask, strict=True)
        if is_f
    )
    nonfloat_p = tuple(
        leaf for leaf, is_f in zip(p_leaves_list, float_mask, strict=True) if not is_f
    )
    solver_fn = _get_interfacial_pressure_solver(
        model,
        p_treedef,
        float_mask,
        int(p_bulk.shape[0]),
        int(max_iters),
    )
    return cast(
        jax.Array,
        solver_fn(
            theta_ads,
            p_bulk,
            jnp.asarray(inv_damkohler_scale, dtype=float),
            float_p,
            nonfloat_p,
            jnp.asarray(temperature, dtype=float),
        ),
    )


def solve_pfr_with_mass_transfer(
    reactor: Any,
    *,
    inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
    length: float,
    space_time: float,
    mass_transfer_conductances: float | Mapping[str, float] | Sequence[float] | jax.Array,
    num_points: int = 64,
    coordinate: Sequence[float] | jax.Array | None = None,
    initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    total_pressure_bar: float | None = None,
    parameters: Any = None,
) -> MassTransferReactorProfile:
    """Solve isothermal PFR coupled with external gas-solid film resistance.

    The reactor is integrated in the dimensionless axial coordinate
    ``x = z / L`` exactly like :meth:`PlugFlowReactor.solve`:
    ``dtheta/dx = space_time * surface_source_terms`` and
    ``dF/dx = site_loading * gas_source_terms`` evaluated at the film-resolved
    surface pressures.  With fixed space time and site loading the outlet
    conversion and coverages therefore do not depend on the physical length
    ``L``; the returned ``coordinate`` stays in metres of ``z``.
    The film balance at every station is
    ``(p_bulk - p_surf) + (loading / G_m) * r_gas(theta, p_surf) = 0``, so the
    Damkoehler scale ``loading / G_m`` is length-invariant.
    """
    if length <= 0.0 or space_time <= 0.0 or num_points < 2:
        raise ValueError("length, space_time must be positive and num_points >= 2")
    model = reactor.model
    gas_species = reactor.gas_species
    inlet = _pack_gas_values(gas_species, inlet_molar_flows)
    total_inlet = float(jnp.sum(inlet))
    if total_inlet <= 0.0:
        raise ValueError("inlet_molar_flows must have positive total molar flow")
    if coordinate is None:
        coord = jnp.linspace(0.0, float(length), int(num_points))
    else:
        coord = jnp.asarray(coordinate, dtype=float)

    gm_vec = _pack_positive_gas_property(
        gas_species, mass_transfer_conductances, name="mass_transfer_conductances"
    )
    loading = float(reactor.site_loading_mol)
    inv_da = loading / gm_vec
    resolved_p_bar = float(model.pressure_bar if total_pressure_bar is None else total_pressure_bar)
    temp_val = float(model.temperature)
    resolved_params = model._resolve_kinetic_parameters(parameters, temp_val)
    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(resolved_params)
    p_leaves = tuple(p_leaves_list)

    n_ads = int(model.n_adsorbates)
    inlet_p = _partial_pressures_from_flow_and_pressure(inlet, resolved_p_bar)
    theta0 = (
        model._coerce_adsorbate_coverages(initial_surface_coverages)
        if initial_surface_coverages is not None
        else _solve_ss_coverages_fast(model, resolved_params, temp_val, inlet_p)
    )
    y0 = jnp.concatenate([theta0, inlet])

    def _make_rhs() -> Any:
        def rhs(_x: Any, state: jax.Array, args: tuple[Any, ...]) -> jax.Array:
            p_in, load_in, tau_in, p_bar_in, t_in, inv_da_in = args
            params_in = jax.tree_util.tree_unflatten(p_treedef, p_in)
            th = state[:n_ads]
            flow = state[n_ads:]
            p_bulk = _partial_pressures_from_amounts(flow, p_bar_in)
            p_surf = _solve_interfacial_pressures_jax(
                model,
                th,
                p_bulk,
                inv_damkohler_scale=inv_da_in,
                parameters=params_in,
                temperature=t_in,
            )
            # Dimensionless axial coordinate x = z/L: dtheta/dx = tau * r_surf
            # and dF/dx = loading * r_gas, matching PlugFlowReactor.solve.
            dth = tau_in * model.surface_source_terms(
                th,
                parameters=params_in,
                temperature=t_in,
                gas_partial_pressures=p_surf,
            )
            dflow = load_in * model.gas_source_terms(
                th,
                parameters=params_in,
                temperature=t_in,
                gas_partial_pressures=p_surf,
            )
            return jnp.concatenate([dth, dflow])

        return rhs

    x_grid = jnp.asarray(coord, dtype=float) / float(length)
    states = reactor._cached_integrate(
        cache_key=("pfr_external_mt", p_treedef),
        coordinate=x_grid,
        y0=y0,
        build_rhs=_make_rhs,
        args=(
            p_leaves,
            jnp.asarray(loading, dtype=float),
            jnp.asarray(float(space_time), dtype=float),
            jnp.asarray(resolved_p_bar, dtype=float),
            jnp.asarray(temp_val, dtype=float),
            inv_da,
        ),
    )
    adsorbates = states[:, :n_ads]
    flows = states[:, n_ads:]
    coverages = jax.vmap(model.full_coverages)(adsorbates)
    p_bulk_traj = jax.vmap(lambda fl: _partial_pressures_from_amounts(fl, resolved_p_bar))(flows)
    p_surf_traj = jax.vmap(
        lambda th, pb: _solve_interfacial_pressures_jax(
            model,
            th,
            pb,
            inv_damkohler_scale=inv_da,
            parameters=resolved_params,
            temperature=jnp.asarray(temp_val, dtype=float),
        )
    )(adsorbates, p_bulk_traj)
    ca_traj = jnp.abs(p_bulk_traj - p_surf_traj) / jnp.maximum(p_bulk_traj, 1.0e-12)

    return MassTransferReactorProfile(
        coordinate=coord,
        surface_coverages=coverages,
        surface_species=reactor._surface_species(),
        gas_species=gas_species,
        molar_flows=flows,
        bulk_pressures_bar=p_bulk_traj,
        surface_pressures_bar=p_surf_traj,
        carberry_numbers=ca_traj,
        mass_transfer_conductances=gm_vec,
        total_pressure_bar=resolved_p_bar,
    )


def solve_cstr_with_mass_transfer(
    reactor: Any,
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
    parameters: Any = None,
) -> MassTransferReactorProfile:
    """Solve open CSTR transient balance coupled with external film mass transfer."""
    if residence_time <= 0.0 or final_time <= 0.0 or num_points < 2:
        raise ValueError("residence_time, final_time must be > 0 and num_points >= 2")
    model = reactor.model
    gas_species = reactor.gas_species
    feed = _pack_gas_values(gas_species, feed_molar_flows)
    flow0 = (
        feed if initial_molar_flows is None else _pack_gas_values(gas_species, initial_molar_flows)
    )
    coord = (
        jnp.linspace(0.0, float(final_time), int(num_points))
        if coordinate is None
        else jnp.asarray(coordinate, dtype=float)
    )
    gm_vec = _pack_positive_gas_property(
        gas_species, mass_transfer_conductances, name="mass_transfer_conductances"
    )
    loading = float(reactor.site_loading_mol)
    inv_da = loading / gm_vec
    resolved_p_bar = float(model.pressure_bar if total_pressure_bar is None else total_pressure_bar)
    temp_val = float(model.temperature)
    resolved_params = model._resolve_kinetic_parameters(parameters, temp_val)
    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(resolved_params)
    p_leaves = tuple(p_leaves_list)
    n_ads = int(model.n_adsorbates)
    theta0 = model._coerce_adsorbate_coverages(initial_surface_coverages)
    y0 = jnp.concatenate([theta0, flow0])

    def _make_rhs() -> Any:
        def rhs(_t: Any, state: jax.Array, args: tuple[Any, ...]) -> jax.Array:
            p_in, load_in, tau_in, feed_in, p_bar_in, t_in, inv_da_in = args
            params_in = jax.tree_util.tree_unflatten(p_treedef, p_in)
            th = state[:n_ads]
            flow = state[n_ads:]
            p_bulk = _partial_pressures_from_amounts(flow, p_bar_in)
            p_surf = _solve_interfacial_pressures_jax(
                model,
                th,
                p_bulk,
                inv_damkohler_scale=inv_da_in,
                parameters=params_in,
                temperature=t_in,
            )
            dth = model.surface_source_terms(
                th, parameters=params_in, temperature=t_in, gas_partial_pressures=p_surf
            )
            dflow = (
                feed_in
                - flow
                + load_in
                * model.gas_source_terms(
                    th, parameters=params_in, temperature=t_in, gas_partial_pressures=p_surf
                )
            ) / tau_in
            return jnp.concatenate([dth, dflow])

        return rhs

    states = reactor._cached_integrate(
        cache_key=("cstr_external_mt", p_treedef),
        coordinate=coord,
        y0=y0,
        build_rhs=_make_rhs,
        args=(
            p_leaves,
            jnp.asarray(loading, dtype=float),
            jnp.asarray(float(residence_time), dtype=float),
            feed,
            jnp.asarray(resolved_p_bar, dtype=float),
            jnp.asarray(temp_val, dtype=float),
            inv_da,
        ),
    )
    adsorbates = states[:, :n_ads]
    flows = states[:, n_ads:]
    coverages = jax.vmap(model.full_coverages)(adsorbates)
    p_bulk_traj = jax.vmap(lambda fl: _partial_pressures_from_amounts(fl, resolved_p_bar))(flows)
    p_surf_traj = jax.vmap(
        lambda th, pb: _solve_interfacial_pressures_jax(
            model,
            th,
            pb,
            inv_damkohler_scale=inv_da,
            parameters=resolved_params,
            temperature=jnp.asarray(temp_val, dtype=float),
        )
    )(adsorbates, p_bulk_traj)
    ca_traj = jnp.abs(p_bulk_traj - p_surf_traj) / jnp.maximum(p_bulk_traj, 1.0e-12)
    return MassTransferReactorProfile(
        coordinate=coord,
        surface_coverages=coverages,
        surface_species=reactor._surface_species(),
        gas_species=gas_species,
        molar_flows=flows,
        bulk_pressures_bar=p_bulk_traj,
        surface_pressures_bar=p_surf_traj,
        carberry_numbers=ca_traj,
        mass_transfer_conductances=gm_vec,
        total_pressure_bar=resolved_p_bar,
    )


def _bernoulli(x: jax.Array) -> jax.Array:
    """Stable Bernoulli function ``x / (exp(x) - 1)`` for all Pe in ``[0, inf)``."""
    small = jnp.abs(x) < 1.0e-4
    taylor = 1.0 - 0.5 * x + (x * x) / 12.0 - (x**4) / 720.0
    neg_large = x < -400.0
    pos_large = x > 400.0
    clipped_x = jnp.clip(x, -400.0, 400.0)
    safe_x = jnp.where(small, 1.0, clipped_x)
    mid = safe_x / jnp.expm1(safe_x)
    val = jnp.where(small, taylor, mid)
    val = jnp.where(neg_large, -x, val)
    return jnp.where(pos_large, 0.0, val)


def _sg_dispersion_rhs(
    flows: jax.Array,
    *,
    inlet_flows: jax.Array,
    peclet: jax.Array,
    dz_norm: float,
    reaction_gas_mol_s: jax.Array,
) -> jax.Array:
    """Conservative Scharfetter--Gummel axial dispersion residual with Danckwerts BCs.

    Positive ``flows`` state has shape ``(n_cells, n_gas)``. Returns dimensionless
    steady-state residual ``dF/dtau`` (zero at steady state) in ``mol/s``.
    """
    pe_dz = peclet * dz_norm
    b_minus = _bernoulli(-pe_dz)
    b_plus = _bernoulli(pe_dz)
    inv_pe_dz = 1.0 / jnp.maximum(pe_dz, 1.0e-30)

    # Interior face fluxes between cell j and cell j+1
    f_left = flows[:-1, :]
    f_right = flows[1:, :]
    # Exact small-Pe limit via expanded central flux ensures smooth Pe -> 0:
    # (1/pe_dz)*(B(-x)*F_L - B(x)*F_R) == 0.5*(F_L + F_R) + (F_L - F_R)/pe_dz
    small_pe = pe_dz < 1.0e-3
    sg_flux = inv_pe_dz[None, :] * (b_minus[None, :] * f_left - b_plus[None, :] * f_right)
    cent_flux = 0.5 * (f_left + f_right) + (f_left - f_right) / jnp.maximum(pe_dz, 1.0e-12)[None, :]
    interior_fluxes = jnp.where(small_pe[None, :], cent_flux, sg_flux)

    # Danckwerts BCs: inlet face total flux == inlet_flows; outlet zero-gradient -> F[-1]
    inlet_face = inlet_flows[None, :]
    outlet_face = flows[-1:, :]
    all_fluxes = jnp.concatenate([inlet_face, interior_fluxes, outlet_face], axis=0)
    return -(all_fluxes[1:] - all_fluxes[:-1]) / dz_norm + reaction_gas_mol_s


def _ser_newton_root_jax(
    residual_fn: Any,
    project_fn: Any,
    y0: jax.Array,
    *,
    max_iterations: int,
    tolerance: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Shared pure-JAX SER pseudo-transient Newton root finder."""
    y_init = project_fn(y0)
    eye = jnp.eye(int(y_init.shape[0]), dtype=float)
    alphas = jnp.asarray((1.0, 0.5, 0.25, 0.1, 0.02, 0.005), dtype=float)
    tol = jnp.asarray(float(tolerance), dtype=float)

    f0 = residual_fn(y_init)
    norm0 = jnp.linalg.norm(f0)
    dt0 = 1.0e-1 / jnp.maximum(norm0, 1.0)
    conv0 = (norm0 <= tol) & jnp.all(jnp.isfinite(f0))

    def cond(carry: tuple[Any, ...]) -> jax.Array:
        it, _, _, _, _, conv = carry
        return cast(jax.Array, (it < max_iterations) & (~conv))

    def body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        it, y_c, f_c, n_c, dt_c, _ = carry
        jac = jax.jacfwd(residual_fn)(y_c)
        # Note sign: f_c == residual_fn(y_c) == 0 -> d(y)/dt = f -> (I/dt - J) dy = f
        step = jnp.linalg.solve(eye / dt_c - jac, f_c)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)

        def _try(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            yc = project_fn(y_c + a * step)
            fc = residual_fn(yc)
            nc = jnp.linalg.norm(fc)
            ok = jnp.isfinite(nc) & jnp.all(jnp.isfinite(yc))
            return jnp.where(ok, nc, jnp.inf), yc, fc

        ncs, ycs, fcs = jax.vmap(_try)(alphas)
        best = jnp.argmin(ncs)
        improved = ncs[best] < n_c
        ny = jnp.where(improved, ycs[best], y_c)
        nf = jnp.where(improved, fcs[best], f_c)
        nn = jnp.where(improved, ncs[best], n_c)
        ratio = n_c / jnp.maximum(nn, 1.0e-30)
        ndt = jnp.where(
            improved,
            jnp.clip(dt_c * jnp.clip(ratio, 1.2, 10.0), 1.0e-14, 1.0e14),
            jnp.maximum(dt_c * 0.2, 1.0e-16),
        )
        return it + 1, ny, nf, nn, ndt, (nn <= tol) & jnp.all(jnp.isfinite(ny))

    _, yf, _ff, nf, _, cf = jax.lax.while_loop(
        cond, body, (jnp.asarray(0, dtype=jnp.int32), y_init, f0, norm0, dt0, conv0)
    )
    return yf, cf, nf


def solve_pfr_axial_dispersion(
    reactor: Any,
    *,
    inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
    length: float,
    peclet_number: float | Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    superficial_velocity_m_s: float | None = None,
    axial_dispersion_m2_s: float | Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    num_cells: int = 32,
    total_pressure_bar: float | None = None,
    initial_surface_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: Any = None,
    max_iterations: int = 120,
    tolerance: float = 1.0e-9,
) -> AxialDispersionProfile:
    """Solve 1D axially dispersed tubular reactor with Danckwerts BCs."""
    if length <= 0.0 or num_cells < 2:
        raise ValueError("length must be positive and num_cells >= 2")
    model = reactor.model
    gas_species = reactor.gas_species
    inlet = _pack_gas_values(gas_species, inlet_molar_flows)
    if float(jnp.sum(inlet)) <= 0.0:
        raise ValueError("inlet_molar_flows must have positive total molar flow")

    if peclet_number is not None:
        pe_vec = _pack_positive_gas_property(gas_species, peclet_number, name="peclet_number")
    elif superficial_velocity_m_s is not None and axial_dispersion_m2_s is not None:
        if superficial_velocity_m_s <= 0.0:
            raise ValueError("superficial_velocity_m_s must be positive")
        d_ax = _pack_positive_gas_property(
            gas_species, axial_dispersion_m2_s, name="axial_dispersion_m2_s"
        )
        pe_vec = float(superficial_velocity_m_s) * float(length) / d_ax
    else:
        raise ValueError(
            "provide either peclet_number or (superficial_velocity_m_s, axial_dispersion_m2_s)"
        )

    n_cells = int(num_cells)
    n_ads = int(model.n_adsorbates)
    n_gas = len(gas_species)
    dz_norm = 1.0 / n_cells
    loading = float(reactor.site_loading_mol)
    resolved_p_bar = float(model.pressure_bar if total_pressure_bar is None else total_pressure_bar)
    temp_val = float(model.temperature)
    resolved_params = model._resolve_kinetic_parameters(parameters, temp_val)
    p_in = _partial_pressures_from_flow_and_pressure(inlet, resolved_p_bar)
    theta0 = (
        model._coerce_adsorbate_coverages(initial_surface_coverages)
        if initial_surface_coverages is not None
        else model.solve_steady_state_coverages(
            parameters=resolved_params, gas_partial_pressures=p_in
        )
    )

    th_seed = jnp.tile(theta0[None, :], (n_cells, 1))
    f_seed = jnp.tile(inlet[None, :], (n_cells, 1))
    y0 = jnp.concatenate([jnp.reshape(th_seed, (-1,)), jnp.reshape(f_seed, (-1,))])

    def _split(y_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
        split_idx = n_cells * n_ads
        return (
            jnp.reshape(y_vec[:split_idx], (n_cells, n_ads)),
            jnp.reshape(y_vec[split_idx:], (n_cells, n_gas)),
        )

    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(resolved_params)
    p_leaves = tuple(p_leaves_list)
    disp_key = (
        identity_token(model),
        p_treedef,
        n_cells,
        n_ads,
        n_gas,
        int(max_iterations),
        float(tolerance),
    )
    solve_disp = _AXIAL_DISPERSION_CACHE.get(disp_key)
    if solve_disp is None:
        get_model_disp = weak_object_accessor(model)

        def _solve_disp_inner(
            y_in: jax.Array,
            inlet_in: jax.Array,
            pe_in: jax.Array,
            loading_in: jax.Array,
            p_bar_in: jax.Array,
            temp_in: jax.Array,
            p_leaves_in: tuple[Any, ...],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            params_in = jax.tree_util.tree_unflatten(p_treedef, p_leaves_in)
            live_model = get_model_disp()

            def _residual(y_vec: jax.Array) -> jax.Array:
                th_c, fl_c = _split(y_vec)
                p_c = jax.vmap(lambda fl: _partial_pressures_from_amounts(fl, p_bar_in))(fl_c)
                dth = jax.vmap(
                    lambda th, p: live_model.surface_source_terms(
                        th,
                        parameters=params_in,
                        temperature=temp_in,
                        gas_partial_pressures=p,
                    )
                )(th_c, p_c)
                r_gas = loading_in * jax.vmap(
                    lambda th, p: live_model.gas_source_terms(
                        th,
                        parameters=params_in,
                        temperature=temp_in,
                        gas_partial_pressures=p,
                    )
                )(th_c, p_c)
                dfl = _sg_dispersion_rhs(
                    fl_c,
                    inlet_flows=inlet_in,
                    peclet=pe_in,
                    dz_norm=dz_norm,
                    reaction_gas_mol_s=r_gas,
                )
                return jnp.concatenate([jnp.reshape(dth, (-1,)), jnp.reshape(dfl, (-1,))])

            def _project(y_vec: jax.Array) -> jax.Array:
                th_c, fl_c = _split(y_vec)
                th_p = jax.vmap(live_model._project_adsorbates)(th_c)
                fl_p = jnp.maximum(fl_c, 0.0)
                return jnp.concatenate([jnp.reshape(th_p, (-1,)), jnp.reshape(fl_p, (-1,))])

            return _ser_newton_root_jax(
                _residual,
                _project,
                y_in,
                max_iterations=int(max_iterations),
                tolerance=float(tolerance),
            )

        solve_disp = jax.jit(_solve_disp_inner)
        _AXIAL_DISPERSION_CACHE.set(disp_key, solve_disp, tracked_objects=(model,))

    y_sol, conv, norm = solve_disp(
        y0,
        inlet,
        pe_vec,
        jnp.asarray(loading, dtype=float),
        jnp.asarray(resolved_p_bar, dtype=float),
        jnp.asarray(temp_val, dtype=float),
        p_leaves,
    )
    th_sol, fl_sol = _split(y_sol)
    cov_sol = jax.vmap(model.full_coverages)(th_sol)
    p_bulk_sol = jax.vmap(lambda fl: _partial_pressures_from_amounts(fl, resolved_p_bar))(fl_sol)
    z_centers = (jnp.arange(n_cells, dtype=float) + 0.5) * (float(length) * dz_norm)
    return AxialDispersionProfile(
        coordinate=z_centers,
        surface_coverages=cov_sol,
        surface_species=reactor._surface_species(),
        gas_species=gas_species,
        molar_flows=fl_sol,
        peclet_numbers=pe_vec,
        bulk_pressures_bar=p_bulk_sol,
        total_pressure_bar=resolved_p_bar,
        residual_norm=float(norm),
        converged=bool(conv),
    )


@dataclass(frozen=True)
class PorousWashcoat1D:
    """1D porous catalyst washcoat / pellet reaction--diffusion model.

    Discretizes ``r in [0, radius_m]`` in planar (``"slab"``, ``m=0``),
    cylindrical (``"cylinder"``, ``m=1``), or spherical (``"sphere"``, ``m=2``)
    coordinates via conservative radial finite volumes, solving the local
    microkinetic coverages and intra-pore concentrations simultaneously.
    """

    model: Any
    radius_m: float
    effective_diffusivities_m2_s: float | Mapping[str, float] | Sequence[float] | jax.Array
    site_concentration_mol_m3: float
    geometry: Literal["slab", "cylinder", "sphere"] = "slab"
    n_cells: int = 24
    external_mass_transfer_m_s: float | Mapping[str, float] | Sequence[float] | jax.Array | None = (
        None
    )

    def __post_init__(self) -> None:
        if self.geometry not in _GEOMETRY_EXPONENT:
            raise ValueError(
                f"geometry must be one of {tuple(_GEOMETRY_EXPONENT)}, got {self.geometry!r}"
            )
        if float(self.radius_m) <= 0.0:
            raise ValueError("radius_m must be positive")
        if float(self.site_concentration_mol_m3) <= 0.0:
            raise ValueError("site_concentration_mol_m3 must be positive")
        if int(self.n_cells) < 2:
            raise ValueError("n_cells must be >= 2")

    @property
    def _geom_m(self) -> int:
        return _GEOMETRY_EXPONENT[self.geometry]

    def radial_grid(self) -> tuple[jax.Array, jax.Array, jax.Array, float]:
        """Return ``(r_centers, face_areas, cell_volumes, dr)``."""
        n = int(self.n_cells)
        m = self._geom_m
        r_max = float(self.radius_m)
        dr = r_max / n
        r_faces = jnp.linspace(0.0, r_max, n + 1)
        r_centers = 0.5 * (r_faces[:-1] + r_faces[1:])
        face_areas = jnp.power(r_faces, float(m))
        cell_volumes = (
            jnp.power(r_faces[1:], float(m + 1)) - jnp.power(r_faces[:-1], float(m + 1))
        ) / float(m + 1)
        return r_centers, face_areas, cell_volumes, dr

    def _diffusivity_vec(self) -> jax.Array:
        return _pack_positive_gas_property(
            self.model.gas_species,
            self.effective_diffusivities_m2_s,
            name="effective_diffusivities_m2_s",
        )

    def _external_kc_vec(self) -> jax.Array | None:
        if self.external_mass_transfer_m_s is None:
            return None
        return _pack_positive_gas_property(
            self.model.gas_species,
            self.external_mass_transfer_m_s,
            name="external_mass_transfer_m_s",
        )

    def _washcoat_rhs_terms(
        self,
        conc: jax.Array,
        *,
        bulk_conc: jax.Array,
        d_eff: jax.Array,
        kc_ext: jax.Array | None,
        face_areas: jax.Array,
        cell_volumes: jax.Array,
        dr: float,
        rxn_gas_mol_m3_s: jax.Array,
    ) -> jax.Array:
        """Conservative radial FVM ``dC/dt`` with zero center flux & outer BC."""
        flux_inner = -d_eff[None, :] * (conc[1:, :] - conc[:-1, :]) / dr
        flux_zero = jnp.zeros((1, int(conc.shape[1])), dtype=float)
        k_outer = (
            d_eff / (0.5 * dr) if kc_ext is None else 1.0 / (1.0 / kc_ext + (0.5 * dr) / d_eff)
        )
        flux_outer = (k_outer * (conc[-1, :] - bulk_conc))[None, :]
        all_flux = jnp.concatenate([flux_zero, flux_inner, flux_outer], axis=0)
        area_flux = face_areas[:, None] * all_flux
        div_flux = (area_flux[1:, :] - area_flux[:-1, :]) / cell_volumes[:, None]
        return -div_flux + rxn_gas_mol_m3_s

    def solve(
        self,
        *,
        bulk_pressures_bar: Mapping[str, float] | Sequence[float] | jax.Array,
        temperature: float | None = None,
        parameters: Any = None,
        initial_guess: jax.Array | None = None,
        max_iterations: int = 120,
        tolerance: float = 1.0e-9,
    ) -> WashcoatPelletProfile:
        """Solve 1D reaction--diffusion steady state and compute effectiveness factors."""
        model = self.model
        gas_species = tuple(model.gas_species)
        p_bulk = _pack_gas_values(gas_species, bulk_pressures_bar)
        resolved_t = float(model.temperature if temperature is None else temperature)
        resolved_params = model._resolve_kinetic_parameters(parameters, resolved_t)
        p_leaves_list, p_treedef = jax.tree_util.tree_flatten(resolved_params)
        p_leaves = tuple(p_leaves_list)

        rt_inv = 1.0e5 / (GAS_CONSTANT_J * resolved_t)
        bulk_conc = jnp.maximum(p_bulk, 0.0) * rt_inv
        d_eff = self._diffusivity_vec()
        kc_ext = self._external_kc_vec()
        r_centers, face_areas, cell_volumes, dr = self.radial_grid()
        n_cells = int(self.n_cells)
        n_ads = int(model.n_adsorbates)
        n_gas = len(gas_species)
        c_site = float(self.site_concentration_mol_m3)

        if initial_guess is not None:
            y0 = jnp.asarray(initial_guess, dtype=float)
            th_surf_ref = _solve_ss_coverages_fast(model, resolved_params, resolved_t, p_bulk)
        else:
            theta0 = _solve_ss_coverages_fast(model, resolved_params, resolved_t, p_bulk)
            th_surf_ref = theta0
            th_grid = jnp.tile(theta0[None, :], (n_cells, 1))
            c_grid = jnp.tile(bulk_conc[None, :], (n_cells, 1))
            y0 = jnp.concatenate([jnp.reshape(th_grid, (-1,)), jnp.reshape(c_grid, (-1,))])

        kc_in = kc_ext if kc_ext is not None else jnp.zeros((n_gas,), dtype=float)
        cache_key = (
            identity_token(model),
            n_cells,
            n_ads,
            n_gas,
            p_treedef,
            int(max_iterations),
            float(tolerance),
        )
        solver_fn = _WASHCOAT_CACHE.get(cache_key)
        if solver_fn is None:
            split_idx = n_cells * n_ads
            get_model_wc = weak_object_accessor(model)

            def _solve_inner(
                y_in: jax.Array,
                bulk_c_in: jax.Array,
                p_leaves_in: tuple[Any, ...],
                t_in: jax.Array,
                d_eff_in: jax.Array,
                kc_arg: jax.Array,
                areas_in: jax.Array,
                vols_in: jax.Array,
                dr_in: jax.Array,
                c_site_in: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                params_in = jax.tree_util.tree_unflatten(p_treedef, p_leaves_in)
                p_from_c = 1.0 / (1.0e5 / (GAS_CONSTANT_J * t_in))
                live_model = get_model_wc()

                def _res(yv: jax.Array) -> jax.Array:
                    th_g = jnp.reshape(yv[:split_idx], (n_cells, n_ads))
                    c_g = jnp.reshape(yv[split_idx:], (n_cells, n_gas))
                    p_g = jnp.maximum(c_g, 0.0) * p_from_c
                    dth = jax.vmap(
                        lambda th, p: live_model.surface_source_terms(
                            th,
                            parameters=params_in,
                            temperature=t_in,
                            gas_partial_pressures=p,
                        )
                    )(th_g, p_g)
                    r_gas = c_site_in * jax.vmap(
                        lambda th, p: live_model.gas_source_terms(
                            th,
                            parameters=params_in,
                            temperature=t_in,
                            gas_partial_pressures=p,
                        )
                    )(th_g, p_g)
                    flux_inner = -d_eff_in[None, :] * (c_g[1:, :] - c_g[:-1, :]) / dr_in
                    flux_zero = jnp.zeros((1, int(c_g.shape[1])), dtype=float)
                    k_outer = jnp.where(
                        kc_arg > 0.0,
                        1.0 / (1.0 / jnp.maximum(kc_arg, 1.0e-30) + (0.5 * dr_in) / d_eff_in),
                        d_eff_in / (0.5 * dr_in),
                    )
                    flux_outer = (k_outer * (c_g[-1, :] - bulk_c_in))[None, :]
                    all_flux = jnp.concatenate([flux_zero, flux_inner, flux_outer], axis=0)
                    area_flux = areas_in[:, None] * all_flux
                    div_flux = (area_flux[1:, :] - area_flux[:-1, :]) / vols_in[:, None]
                    dc = -div_flux + r_gas
                    return jnp.concatenate([jnp.reshape(dth, (-1,)), jnp.reshape(dc, (-1,))])

                def _proj(yv: jax.Array) -> jax.Array:
                    th_g = jnp.reshape(yv[:split_idx], (n_cells, n_ads))
                    c_g = jnp.reshape(yv[split_idx:], (n_cells, n_gas))
                    th_p = jax.vmap(live_model._project_adsorbates)(th_g)
                    c_p = jnp.maximum(c_g, 0.0)
                    return jnp.concatenate([jnp.reshape(th_p, (-1,)), jnp.reshape(c_p, (-1,))])

                return _ser_newton_root_jax(
                    _res,
                    _proj,
                    y_in,
                    max_iterations=int(max_iterations),
                    tolerance=float(tolerance),
                )

            solver_fn = jax.jit(_solve_inner)
            _WASHCOAT_CACHE.set(cache_key, solver_fn, tracked_objects=(model,))

        y_sol, conv_jax, norm_jax = solver_fn(
            y0,
            bulk_conc,
            p_leaves,
            jnp.asarray(resolved_t, dtype=float),
            d_eff,
            kc_in,
            face_areas,
            cell_volumes,
            jnp.asarray(dr, dtype=float),
            jnp.asarray(c_site, dtype=float),
        )
        split_idx = n_cells * n_ads
        th_sol = jnp.reshape(y_sol[:split_idx], (n_cells, n_ads))
        c_sol = jnp.reshape(y_sol[split_idx:], (n_cells, n_gas))
        p_sol = c_sol / rt_inv
        cov_sol = jax.vmap(model.full_coverages)(th_sol)
        r_gas_grid = jax.vmap(
            lambda th, p: model.gas_source_terms(
                th, parameters=resolved_params, temperature=resolved_t, gas_partial_pressures=p
            )
        )(th_sol, p_sol)
        rxn_grid = jax.vmap(
            lambda th, p: model.net_rates_array(
                th, parameters=resolved_params, temperature=resolved_t, gas_partial_pressures=p
            )
        )(th_sol, p_sol)
        v_tot = jnp.sum(cell_volumes)
        eff_gas_rates = jnp.sum(cell_volumes[:, None] * r_gas_grid, axis=0) / v_tot

        # Surface reference at bulk pressure (Dirichlet) or outer surface pressure (Robin)
        surf_gas_rates = model.gas_source_terms(
            th_surf_ref,
            parameters=resolved_params,
            temperature=resolved_t,
            gas_partial_pressures=p_bulk,
        )
        etas = jnp.where(
            jnp.abs(surf_gas_rates) > 1.0e-18,
            eff_gas_rates / surf_gas_rates,
            1.0,
        )
        surf_indices = tuple(model.network.surface_indices)
        surf_names = tuple(model.network.species_names[idx] for idx in surf_indices)
        return WashcoatPelletProfile(
            radius_m=r_centers,
            concentrations_mol_m3=c_sol,
            partial_pressures_bar=p_sol,
            coverages=cov_sol[:, jnp.asarray(surf_indices)],
            adsorbate_coverages=th_sol,
            surface_species=surf_names,
            gas_species=gas_species,
            effective_gas_rates_per_site_s=eff_gas_rates,
            surface_gas_rates_per_site_s=surf_gas_rates,
            effectiveness_factors=etas,
            reaction_rates_per_site_s=rxn_grid,
            reaction_labels=tuple(model.network.reaction_labels),
            geometry=self.geometry,
            residual_norm=float(norm_jax),
            converged=bool(conv_jax),
        )


def solve_pfr_with_washcoat(
    reactor: Any,
    *,
    inlet_molar_flows: Mapping[str, float] | Sequence[float] | jax.Array,
    length: float,
    space_time: float,
    washcoat: PorousWashcoat1D,
    num_points: int = 25,
    total_pressure_bar: float | None = None,
    parameters: Any = None,
) -> MultiscaleReactorProfile:
    """1+1D multiscale PFR integrating axial flows via 1D pellet effectiveness."""
    if length <= 0.0 or space_time <= 0.0 or num_points < 2:
        raise ValueError("length, space_time must be positive and num_points >= 2")
    model = reactor.model
    gas_species = reactor.gas_species
    inlet = _pack_gas_values(gas_species, inlet_molar_flows)
    if float(jnp.sum(inlet)) <= 0.0:
        raise ValueError("inlet_molar_flows must have positive total molar flow")
    del space_time
    coord = jnp.linspace(0.0, float(length), int(num_points))
    dz = float(length) / float(int(num_points) - 1)
    loading = float(reactor.site_loading_mol)
    rate_scale = loading / float(length)
    resolved_p_bar = float(model.pressure_bar if total_pressure_bar is None else total_pressure_bar)
    temp_val = float(model.temperature)
    resolved_params = model._resolve_kinetic_parameters(parameters, temp_val)

    flows_list: list[jax.Array] = [inlet]
    p_bulk_list: list[jax.Array] = []
    p_wash_surf_list: list[jax.Array] = []
    eta_list: list[jax.Array] = []
    radial_list: list[jax.Array] = []
    cov_list: list[jax.Array] = []
    r_grid = washcoat.radial_grid()[0]

    prev_pellet_guess: jax.Array | None = None
    f_cur = inlet
    for step_idx in range(int(num_points)):
        p_bulk = _partial_pressures_from_flow_and_pressure(f_cur, resolved_p_bar)
        pellet = washcoat.solve(
            bulk_pressures_bar=p_bulk,
            temperature=temp_val,
            parameters=resolved_params,
            initial_guess=prev_pellet_guess,
        )
        prev_pellet_guess = jnp.concatenate(
            [
                jnp.reshape(pellet.adsorbate_coverages, (-1,)),
                jnp.reshape(pellet.concentrations_mol_m3, (-1,)),
            ]
        )
        p_bulk_list.append(p_bulk)
        p_wash_surf_list.append(pellet.partial_pressures_bar[-1])
        eta_list.append(pellet.effectiveness_factors)
        radial_list.append(pellet.partial_pressures_bar)
        cov_list.append(model.full_coverages(pellet.adsorbate_coverages[-1]))
        if step_idx < int(num_points) - 1:
            # Implicit trapezoidal predictor-corrector step along dz
            f_pred = jnp.maximum(
                f_cur + dz * rate_scale * pellet.effective_gas_rates_per_site_s, 0.0
            )
            p_pred = _partial_pressures_from_flow_and_pressure(f_pred, resolved_p_bar)
            pellet_next = washcoat.solve(
                bulk_pressures_bar=p_pred,
                temperature=temp_val,
                parameters=resolved_params,
                initial_guess=prev_pellet_guess,
            )
            avg_rate = 0.5 * (
                pellet.effective_gas_rates_per_site_s + pellet_next.effective_gas_rates_per_site_s
            )
            f_cur = jnp.maximum(f_cur + dz * rate_scale * avg_rate, 0.0)
            flows_list.append(f_cur)

    surf_names = tuple(model.network.species_names[i] for i in model.network.surface_indices)
    return MultiscaleReactorProfile(
        coordinate=coord,
        surface_coverages=jnp.stack(cov_list, axis=0),
        surface_species=surf_names,
        gas_species=gas_species,
        molar_flows=jnp.stack(flows_list, axis=0),
        bulk_pressures_bar=jnp.stack(p_bulk_list, axis=0),
        washcoat_surface_pressures_bar=jnp.stack(p_wash_surf_list, axis=0),
        effectiveness_factors=jnp.stack(eta_list, axis=0),
        washcoat_radial_profiles_bar=jnp.stack(radial_list, axis=0),
        washcoat_radius_m=r_grid,
        total_pressure_bar=resolved_p_bar,
    )
