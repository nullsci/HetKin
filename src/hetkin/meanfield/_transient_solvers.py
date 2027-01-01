#!/usr/bin/env python3
"""Transient Diffrax integration, stability analysis, and observable diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import diffrax
import jax
import jax.numpy as jnp

from hetkin.core import Reaction, SteadyStateResult, ThermoKineticParameters

from ._spectrum import stability_spectrum
from ._types import (
    _DIFFRAX_ATOL,
    _DIFFRAX_MAX_STEPS,
    _DIFFRAX_RTOL,
    TemperatureLike,
    TransientSolution,
    _build_diffrax_solver,
    _finite_array,
    _finite_float_or_none,
)

if TYPE_CHECKING:
    from .model import MicrokineticModel


def stability_diagnostics(
    model: MicrokineticModel,
    theta_ads: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> dict[str, float | int | bool]:
    """Return dynamic stability and Jacobian conditioning diagnostics."""

    theta_ads = jnp.asarray(theta_ads)
    if model.n_adsorbates == 0:
        return {
            "dynamically_stable": True,
            "leading_jacobian_eigenvalue": float("-inf"),
            "jacobian_condition_number": 1.0,
            "jacobian_rank": 0,
        }
    jacobian = jax.jacfwd(
        lambda state: model.surface_source_terms(
            state,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
    )(theta_ads)
    singular_values = jnp.linalg.svd(jacobian, compute_uv=False)
    leading = stability_spectrum(jacobian).alpha
    largest = float(jnp.max(singular_values))
    smallest = float(jnp.min(singular_values))
    condition = largest / smallest if smallest > 1.0e-14 * max(largest, 1.0) else float("inf")
    return {
        "dynamically_stable": leading < 0.0,
        "leading_jacobian_eigenvalue": leading,
        "jacobian_condition_number": condition,
        "jacobian_rank": int(jnp.linalg.matrix_rank(jacobian, tol=1.0e-12)),
    }


def integrate_transient(
    model: MicrokineticModel,
    *,
    final_time: float,
    num_points: int,
    initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    temperature: TemperatureLike | None = None,
    max_steps: int | None = None,
    throw: bool = True,
) -> TransientSolution:
    """Integrate the transient mean-field ODE with diffrax.

    ``max_steps`` overrides the module-level step cap
    (``HETKIN_MEANFIELD_DIFFRAX_MAX_STEPS``) for callers that need a
    bounded integration budget, e.g. the pseudo-transient seed, which
    only relaxes an initial guess and must not run the full stiff
    transient budget.
    """

    y0 = model._project_adsorbates(model._coerce_adsorbate_coverages(initial_coverages))
    ts = jnp.linspace(0.0, float(final_time), int(num_points))
    resolved_temperature = model.temperature if temperature is None else temperature
    resolved_parameters = model._resolve_kinetic_parameters(parameters, resolved_temperature)
    gas_pressures = model._coerce_gas_partial_pressures(gas_partial_pressures)

    # The diffeqsolve call + post-processing are wrapped in one jit per
    # (num_points, max_steps, params_treedef): diffrax accepts traced JAX
    # scalars for t1 and dt0, so varying final_time and the adaptive dt0
    # retry ladder share the same compiled kernel cleanly.
    resolved_max_steps = (
        max(int(max_steps), int(num_points))
        if max_steps is not None
        else max(int(_DIFFRAX_MAX_STEPS), int(num_points))
    )
    p_leaves_list, p_treedef = jax.tree_util.tree_flatten(resolved_parameters)
    dt0_default = max(float(final_time) / max(int(num_points), 2), 1.0e-4)
    ladder_cache = getattr(model, "_transient_dt0_ladder_cache", None)
    if ladder_cache is None:
        ladder_cache = model._transient_dt0_ladder_cache = {}
    kernel_key = (int(num_points), resolved_max_steps, p_treedef, bool(throw))
    kernel = ladder_cache.get(kernel_key)
    if kernel is None:

        def _solve(
            y0_val: jax.Array,
            ts_val: jax.Array,
            t1_val: jax.Array,
            dt0_val: jax.Array,
            p_leaves_in: tuple[Any, ...],
            temp: jax.Array,
            gpp: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            params = jax.tree_util.tree_unflatten(p_treedef, p_leaves_in)

            def rhs(_time: Any, theta_ads: Any, _args: Any) -> Any:
                return model.surface_source_terms(
                    theta_ads,
                    parameters=params,
                    temperature=temp,
                    gas_partial_pressures=gpp,
                )

            solution = diffrax.diffeqsolve(
                diffrax.ODETerm(rhs),
                solver=_build_diffrax_solver(),
                t0=0.0,
                t1=t1_val,
                dt0=dt0_val,
                y0=y0_val,
                saveat=diffrax.SaveAt(ts=ts_val),
                stepsize_controller=diffrax.PIDController(rtol=_DIFFRAX_RTOL, atol=_DIFFRAX_ATOL),
                max_steps=resolved_max_steps,
                throw=throw,
            )
            adsorbates_out = jax.vmap(model._project_adsorbates)(solution.ys)
            coverages_out = jax.vmap(model.full_coverages)(adsorbates_out)
            rates_out = jax.vmap(
                lambda theta: model.net_rates_array(
                    theta,
                    parameters=params,
                    temperature=temp,
                    gas_partial_pressures=gpp,
                )
            )(adsorbates_out)
            ok_flag = jnp.asarray(solution.result == diffrax.RESULTS.successful)
            return adsorbates_out, coverages_out, rates_out, ok_flag

        kernel = jax.jit(_solve)
        ladder_cache[kernel_key] = kernel

    # Stiff step-budget retry ladder: extremely stiff systems (surface
    # rates spanning 1e19 s^-1) can exhaust max_steps while the adaptive
    # controller descends from the default initial step.  Each failed
    # attempt retries with a genuinely smaller initial step
    # ``min(dt0_default, floor)`` (1e4-times smaller floor per rung, never
    # below 1e-16); all rungs share the compiled kernel above.
    solved_tuple: tuple[jax.Array, jax.Array, jax.Array] | None = None
    last_error: Exception | None = None
    t1_arr = jnp.asarray(float(final_time), dtype=float)
    temp_arr = jnp.asarray(resolved_temperature, dtype=float)
    p_leaves = tuple(p_leaves_list)
    for dt0_floor in (dt0_default, 1.0e-8, 1.0e-12, 1.0e-16):
        try:
            dt0_arr = jnp.asarray(min(dt0_default, dt0_floor), dtype=float)
            candidate = kernel(
                y0,
                ts,
                t1_arr,
                dt0_arr,
                p_leaves,
                temp_arr,
                gas_pressures,
            )
            if not isinstance(candidate[0], jax.core.Tracer):
                candidate = jax.block_until_ready(candidate)
                if len(candidate) > 3 and not bool(candidate[3]):
                    raise RuntimeError("diffrax transient integration did not succeed")
            solved_tuple = candidate[:3]
            break
        except (RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            last_error = exc
    if solved_tuple is None:
        assert last_error is not None
        raise last_error
    adsorbates, species_coverages, net_rates = solved_tuple
    return TransientSolution(
        times=ts,
        adsorbate_coverages=adsorbates,
        species_coverages=species_coverages,
        net_rates=net_rates,
        adsorbate_species=tuple(
            model.network.species_names[idx] for idx in model.adsorbate_indices
        ),
        species_names=tuple(model.network.species_names),
        reaction_labels=tuple(model.network.reaction_labels),
    )


def initial_coverages(model: MicrokineticModel) -> dict[str, float]:
    theta = model.full_coverages(model._coerce_adsorbate_coverages(None))
    return {
        model.network.species_names[idx]: float(theta[idx]) for idx in model.network.surface_indices
    }


def solve_steady_state(
    model: MicrokineticModel,
    *,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "auto",
    pressure_mode: str | None = None,
) -> SteadyStateResult:
    """Solve one steady-state problem through the public API surface.

    This is the stable bridge that execution and higher-level callers
    should use when they need both an explicit initial guess and basic
    convergence diagnostics without depending on solver internals.
    """

    theta_ads, iterations, converged, _, _method = (
        model._solve_steady_state_coverages_with_iterations(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            max_iterations=max_iterations,
            tolerance=tolerance,
            solver_method=solver_method,
            pressure_mode=pressure_mode,
        )
    )
    surface_coverages = model.full_coverages(theta_ads)
    net_rates = model.net_rates_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    residual = model.surface_source_terms(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    forward_constants = model.forward_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
    )
    reverse_constants = model.reverse_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
    )
    residual_norm_value = jnp.linalg.norm(residual)
    finite_solution = (
        _finite_array(theta_ads)
        and _finite_array(surface_coverages)
        and _finite_array(net_rates)
        and _finite_array(residual)
        and _finite_array(forward_constants)
        and _finite_array(reverse_constants)
        and _finite_array(jnp.asarray([residual_norm_value], dtype=float))
    )
    if not finite_solution:
        return SteadyStateResult(
            converged=False,
            coverages={},
            net_rates={},
            iterations=int(iterations),
            residual_norm=None,
        )
    residual_norm = float(residual_norm_value)
    stability = model.stability_diagnostics(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    return SteadyStateResult(
        converged=bool(converged),
        coverages={
            model.network.species_names[idx]: float(surface_coverages[idx])
            for idx in model.network.surface_indices
        },
        net_rates={
            label: float(value)
            for label, value in zip(model.network.reaction_labels, net_rates, strict=False)
        },
        iterations=int(iterations),
        residual_norm=residual_norm,
        dynamically_stable=bool(stability["dynamically_stable"]),
        leading_jacobian_eigenvalue=float(stability["leading_jacobian_eigenvalue"]),
        jacobian_condition_number=float(stability["jacobian_condition_number"]),
        jacobian_rank=int(stability["jacobian_rank"]),
    )


def effective_activation_energy(model: MicrokineticModel, reaction: Reaction) -> float:
    return max(float(reaction.activation_energy), 0.0)


def forward_rate_constants(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
) -> dict[str, float]:
    theta_ads = model._coerce_adsorbate_coverages(coverages)
    values = model.forward_rate_constants_array(theta_ads)
    return {
        label: float(value)
        for label, value in zip(model.network.reaction_labels, values, strict=False)
    }


def net_reaction_rates(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array,
) -> dict[str, float]:
    theta_ads = model._coerce_adsorbate_coverages(coverages)
    values = model.net_rates_array(theta_ads)
    return {
        label: float(value)
        for label, value in zip(model.network.reaction_labels, values, strict=False)
    }


def turnover_frequencies(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array,
    *,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> dict[str, float]:
    """TOF per gas species: sum of net stoichiometric contributions over all steps."""
    theta_ads = model._coerce_adsorbate_coverages(coverages)
    net_rates = model.net_rates_array(
        theta_ads,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    tof = {}
    for idx, name in zip(model.network.gas_indices, model.gas_species, strict=False):
        row = model.network.stoichiometric_matrix[idx, :]
        tof[name] = float(jnp.dot(row, net_rates))
    return tof


def product_selectivity(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array,
    *,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> dict[str, float]:
    """Selectivity S_k = TOF_k_production / Σ_j max(TOF_j, 0)."""
    tof = model.turnover_frequencies(
        coverages,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    total_production = sum(max(v, 0.0) for v in tof.values())
    if total_production <= 0.0:
        return {k: 0.0 for k in tof}
    return {k: max(v, 0.0) / total_production for k, v in tof.items()}


def directional_rates(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> dict[str, tuple[float, float]]:
    """Returns (r_forward, r_reverse) per elementary step."""
    theta_ads = model._coerce_adsorbate_coverages(coverages)
    partial_pressures = model._coerce_gas_partial_pressures(gas_partial_pressures)
    activities = model.activity_vector(theta_ads, gas_partial_pressures=partial_pressures)
    log_activities = jnp.log(activities)
    reactant_activity = jnp.exp(model.network.reactant_matrix.T @ log_activities)
    product_activity = jnp.exp(model.network.product_matrix.T @ log_activities)
    forward = model.forward_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
    )
    reverse = model.reverse_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
    )
    r_fwd = forward * reactant_activity
    r_rev = reverse * product_activity
    return {
        label: (float(rf), float(rr))
        for label, rf, rr in zip(model.network.reaction_labels, r_fwd, r_rev, strict=False)
    }


def rate_constant_diagnostics(
    model: MicrokineticModel,
    coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
) -> dict[str, object]:
    """Return JSON-friendly forward, reverse, and equilibrium rate diagnostics."""

    T = model.temperature if temperature is None else temperature
    theta_ads = model._coerce_adsorbate_coverages(coverages)
    forward = model.forward_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=T,
    )
    reverse = model.reverse_rate_constants_array(
        theta_ads,
        parameters=parameters,
        temperature=T,
    )
    reversible_mask = jnp.asarray(model.network.reversible_mask)
    reverse = jnp.asarray(reverse)
    forward = jnp.asarray(forward)
    safe_equilibrium = jnp.where(
        (reversible_mask > 0.0) & (reverse > 0.0),
        forward / reverse,
        jnp.nan,
    )
    rates: dict[str, dict[str, float | None]] = {}
    non_finite: list[str] = []
    for label, kf_value, kr_value, kc_value, reversible in zip(
        model.network.reaction_labels,
        forward,
        reverse,
        safe_equilibrium,
        reversible_mask.tolist(),
        strict=False,
    ):
        kf = _finite_float_or_none(kf_value)
        kr = _finite_float_or_none(kr_value) if float(reversible) > 0.0 else None
        kc = _finite_float_or_none(kc_value) if float(reversible) > 0.0 else None
        rates[label] = {"kf": kf, "kr": kr, "kc": kc}
        if kf is None or (float(reversible) > 0.0 and (kr is None or kc is None)):
            non_finite.append(label)

    return {
        "temperature_k": float(T),
        "rate_constant_source": "compiled_meanfield_runtime",
        "reaction_labels": list(model.network.reaction_labels),
        "rates": rates,
        "finite": not non_finite,
        "non_finite_reactions": non_finite,
    }
