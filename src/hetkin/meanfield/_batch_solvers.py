#!/usr/bin/env python3
"""Batched condition-sweep, continuation, and ODE relaxation solvers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import logging
import time
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.core._cache import BoundedIdentityCache

from ._log_ratio_solver import (
    HOMOTOPY_STAGE_ITERATIONS,
    MAIN_MAX_ITERATIONS,
    LogRatioCoreOutput,
    make_log_ratio_core,
)
from ._steady_solvers import (
    _is_better_state,
    _log_ratio_active_fn,
    _log_ratio_candidate_set,
    _log_ratio_rate_terms_fn,
    _log_ratio_site_groups,
    _scaled_residual_rho,
)
from ._types import (
    _ODE_FALLBACK_FINAL_TIMES,
    _ODE_FALLBACK_MAX_STEPS,
    _ODE_FALLBACK_TIME_BUDGET_S,
    SteadyStateConditionBatch,
    TemperatureLike,
)

if TYPE_CHECKING:
    from .model import MicrokineticModel

logger = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True)
class LogRatioBatchResult:
    """Batched log-ratio steady-state results (see
    :func:`solve_steady_state_batch_log_ratio`).

    Rows follow the input condition order; ``theta_ads`` /
    ``vacant_coverages`` / ``log_ratios`` columns follow the model's
    adsorbate ordering.  Every row is solved inside one ``jax.vmap`` of the
    deterministic log-ratio core -- no host-side fallback, no wall clock --
    so batch results are bitwise identical to per-point serial solves of
    the same rows.
    """

    theta_ads: jax.Array
    vacant_coverages: jax.Array
    log_ratios: jax.Array
    active_mask: jax.Array
    rho: jax.Array
    strict_rho: jax.Array
    converged: jax.Array
    iterations: jax.Array
    equilibrated_condition_number: jax.Array
    n_homotopy_stages: jax.Array
    n_conditions: int
    n_failed: int = 0
    net_rates: jax.Array | None = None
    net_reaction_labels: tuple[str, ...] = ()
    solver_method: str = "log_ptc_newton"


def solve_steady_state_batch_log_ratio(
    model: MicrokineticModel,
    *,
    temperatures: Sequence[TemperatureLike] | jax.Array,
    gas_partial_pressures: Sequence[Mapping[str, float] | jax.Array] | jax.Array,
    parameters: ThermoKineticParameters | Sequence[ThermoKineticParameters] | None = None,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    tolerance: float = 1.0e-10,
    max_iterations: int = 64,
    return_net_rates: bool = False,
) -> LogRatioBatchResult:
    """Solve a batch of conditions with one ``jax.vmap`` of the log-ratio core.

    The public batched entry point of the post-review solver: every row runs
    the deterministic log-ratio PTC-Newton kernel (plus homotopy on failure)
    inside a single compiled ``vmap`` -- no host-side row recovery, no wall
    clock, so the batch is bitwise identical to serial per-row solves and
    runs unchanged under a GPU backend.

    Parameters may be a single (shared) :class:`ThermoKineticParameters` or
    a per-batch stack: either a list of parameter objects (stacked) or a
    pytree whose leaves carry a leading batch dimension.  ``initial_guess``
    may be ``None`` (the four structured cold starts race per row), a single
    guess (same warm start for every row) or a ``(B, n_ads)`` array of
    per-row warm starts.

    Returns a :class:`LogRatioBatchResult`; ``converged`` is the analytic
    flux-scaled acceptance test (``rho <= 1``) evaluated on the analytic
    coordinates of each row, and ``n_failed`` counts rows above it.
    """

    temperature_values, pressure_values, n_conditions, theta0, is_batched_guess = (
        _coerce_condition_batch_inputs(model, temperatures, gas_partial_pressures, initial_guess)
    )
    del theta0  # the structured candidates replace the legacy single guess
    stacked_parameters, per_condition_parameters = _stack_condition_batch_parameters(
        model, parameters, n_conditions
    )

    closed = bool(model._closed_site_conservation)
    group_ids, n_groups = _log_ratio_site_groups(model)
    rate_terms = _log_ratio_rate_terms_fn(model)
    active_fn = _log_ratio_active_fn(model)
    core = make_log_ratio_core(
        rate_terms_fn=rate_terms,
        active_fn=active_fn,
        group_ids=jnp.asarray(group_ids),
        n_groups=n_groups,
        row_term_counts=2.0
        * jnp.sum(
            jnp.abs(
                jnp.asarray(model.network.stoichiometric_matrix)[
                    jnp.asarray(model.adsorbate_indices), :
                ]
            )
            > 0.0,
            axis=1,
        ),
        tolerance=tolerance,
        closed=closed,
        main_iterations=max(int(max_iterations), MAIN_MAX_ITERATIONS),
        stage_iterations=HOMOTOPY_STAGE_ITERATIONS,
    )

    has_guess = initial_guess is not None
    guess_rows: jax.Array | None = None
    if has_guess:
        if is_batched_guess:
            guess_rows = jnp.asarray(initial_guess, dtype=float)
        else:
            guess_rows = jnp.broadcast_to(
                jnp.asarray(model._coerce_adsorbate_coverages(initial_guess), dtype=float),
                (n_conditions, model.n_adsorbates),
            )

    def solve_row(
        temp_i: jax.Array,
        gas_i: jax.Array,
        params_i: ThermoKineticParameters,
        guess_i: jax.Array,
    ) -> LogRatioCoreOutput:
        resolved = (
            model._effective_parameters(params_i, temp_i) if model.thermo_models else params_i
        )
        if has_guess:
            candidates = _log_ratio_candidate_set(
                model,
                resolved,
                temp_i,
                gas_i,
                initial_guess=guess_i,
                closed=closed,
                n_groups=n_groups,
                group_ids=group_ids,
            )
        else:
            candidates = _log_ratio_candidate_set(
                model,
                resolved,
                temp_i,
                gas_i,
                closed=closed,
                n_groups=n_groups,
                group_ids=group_ids,
            )
        return core(candidates, temp_i, gas_i, resolved)

    kernel_cache = getattr(model, "_log_ratio_batch_jit_cache", None)
    if kernel_cache is None:
        kernel_cache = model._log_ratio_batch_jit_cache = BoundedIdentityCache(maxsize=64)
    cache_key = (
        int(n_conditions),
        float(tolerance),
        max(int(max_iterations), MAIN_MAX_ITERATIONS),
        per_condition_parameters,
        bool(model.thermo_models),
        has_guess,
    )
    in_axes = (0, 0, 0 if per_condition_parameters else None, 0)
    # Reuse the compiled kernel for repeated calls of the same shape: building a
    # fresh jax.jit object per call re-traces and re-compiles the while-loop
    # program (seconds to a minute), which would dominate a warm batch.
    mapped = kernel_cache.get(cache_key)
    if mapped is None:
        mapped = jax.jit(jax.vmap(solve_row, in_axes=in_axes))
        kernel_cache.set(cache_key, mapped, tracked_objects=(model,))
    if guess_rows is None:
        # vmap still needs an array for the (unused) guess axis.
        guess_rows = jnp.zeros((n_conditions, model.n_adsorbates), dtype=float)
    outputs: LogRatioCoreOutput = mapped(
        temperature_values, pressure_values, stacked_parameters, guess_rows
    )

    theta_batch = jnp.asarray(outputs.theta_ads, dtype=float)
    vacant_batch = jnp.asarray(outputs.theta_vac, dtype=float)
    converged_arr = jnp.asarray(outputs.converged, dtype=bool)
    row_ok = converged_arr & jnp.all(jnp.isfinite(theta_batch), axis=1)
    n_failed = int(jnp.sum(~row_ok))

    net_rates = None
    if return_net_rates:

        def _rates_row(
            temp_i: jax.Array,
            gas_i: jax.Array,
            theta_i: jax.Array,
            vac_i: jax.Array,
            params_i: ThermoKineticParameters,
        ) -> jax.Array:
            resolved = (
                model._effective_parameters(params_i, temp_i) if model.thermo_models else params_i
            )
            return model.net_rates_array(
                theta_i,
                parameters=resolved,
                temperature=temp_i,
                gas_partial_pressures=gas_i,
                theta_vacant=vac_i,
            )

        rates_axes = (0, 0, 0, 0, 0 if per_condition_parameters else None)
        rates_key = ("rates", cache_key)
        rates_mapped = kernel_cache.get(rates_key)
        if rates_mapped is None:
            rates_mapped = jax.jit(jax.vmap(_rates_row, in_axes=rates_axes))
            kernel_cache.set(rates_key, rates_mapped, tracked_objects=(model,))
        net_rates = rates_mapped(
            temperature_values, pressure_values, theta_batch, vacant_batch, stacked_parameters
        )

    return LogRatioBatchResult(
        theta_ads=theta_batch,
        vacant_coverages=vacant_batch,
        log_ratios=jnp.asarray(outputs.z, dtype=float),
        active_mask=jnp.asarray(outputs.active_mask, dtype=bool),
        rho=jnp.asarray(outputs.rho, dtype=float),
        strict_rho=jnp.asarray(outputs.strict_rho, dtype=float),
        converged=converged_arr,
        iterations=jnp.asarray(outputs.iterations),
        equilibrated_condition_number=jnp.asarray(
            outputs.equilibrated_condition_number, dtype=float
        ),
        n_homotopy_stages=jnp.asarray(outputs.n_homotopy_stages),
        n_conditions=n_conditions,
        n_failed=n_failed,
        net_rates=net_rates,
        net_reaction_labels=tuple(model.network.reaction_labels),
        solver_method="log_ptc_newton",
    )


def _coerce_condition_batch_inputs(
    model: MicrokineticModel,
    temperatures: Sequence[TemperatureLike] | jax.Array,
    gas_partial_pressures: Sequence[Mapping[str, float] | jax.Array] | jax.Array,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None,
) -> tuple[jax.Array, jax.Array, int, jax.Array, bool]:
    if isinstance(temperatures, jax.Array):
        temperature_values = jnp.asarray(temperatures, dtype=float).reshape(-1)
    else:
        temperature_values = jnp.asarray([float(value) for value in temperatures], dtype=float)
    n_conditions = int(temperature_values.shape[0])
    if n_conditions == 0:
        raise ValueError("condition batch requires at least one condition")

    if isinstance(gas_partial_pressures, jax.Array):
        pressure_values = jnp.asarray(gas_partial_pressures, dtype=float)
        if pressure_values.ndim == 1:
            pressure_values = pressure_values[None, :]
    else:
        pressure_values = jnp.stack(
            [model._coerce_gas_partial_pressures(entry) for entry in gas_partial_pressures],
            axis=0,
        )
    if pressure_values.ndim != 2 or pressure_values.shape[0] != n_conditions:
        raise ValueError(
            "gas_partial_pressures must resolve to shape "
            f"({n_conditions}, {model.gas_partial_pressures.shape[0]}) or a per-condition "
            "sequence of mappings/arrays"
        )

    is_batched_guess = isinstance(initial_guess, jax.Array) and jnp.asarray(initial_guess).ndim == 2
    if is_batched_guess:
        theta0 = jnp.asarray(initial_guess, dtype=float)
        expected_shape = (n_conditions, model.n_adsorbates)
        if theta0.shape != expected_shape:
            raise ValueError(
                f"batched initial_guess must have shape {expected_shape}, got {theta0.shape}"
            )
    else:
        theta0 = model._coerce_adsorbate_coverages(initial_guess)
        if (
            initial_guess is not None
            and not isinstance(initial_guess, jax.Array)
            and not isinstance(theta0, jax.core.Tracer)
            and not bool(jnp.any(jnp.asarray(theta0) != 0.0))
        ):
            theta0 = model._coerce_adsorbate_coverages(None)

    return temperature_values, pressure_values, n_conditions, theta0, is_batched_guess


def _stack_condition_batch_parameters(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters | Sequence[ThermoKineticParameters] | None,
    n_conditions: int,
) -> tuple[ThermoKineticParameters, bool]:
    is_prestacked = (
        isinstance(parameters, ThermoKineticParameters)
        and jnp.asarray(parameters.species_energies).ndim == 2
    )
    per_condition_parameters = is_prestacked or isinstance(parameters, (list, tuple))
    if is_prestacked:
        assert isinstance(parameters, ThermoKineticParameters)
        if int(parameters.species_energies.shape[0]) != n_conditions:
            raise ValueError(
                "pre-stacked parameters batch dimension must equal the condition count: "
                f"{int(parameters.species_energies.shape[0])} != {n_conditions}"
            )
        return parameters, True
    if isinstance(parameters, (list, tuple)):
        parameters_list = list(cast(Sequence[Any], parameters))
        if len(parameters_list) != n_conditions:
            raise ValueError(
                "parameters sequence length must equal the condition count: "
                f"{len(parameters_list)} != {n_conditions}"
            )
        stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *parameters_list)
        return stacked, True
    resolved = model._runtime_parameters(cast(ThermoKineticParameters | None, parameters))
    return resolved, per_condition_parameters


def _build_scan_continuation_batch_kernel(
    model: MicrokineticModel,
    *,
    n_conditions: int,
    n_guesses: int,
    max_iterations: int,
    tolerance: float,
    is_batched_guess: bool,
    per_condition_parameters: bool,
) -> Any:
    def _solve_scan(
        temps: jax.Array,
        gpps: jax.Array,
        params_arg: ThermoKineticParameters,
        theta_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        init_carry = model._project_adsorbates(theta_in[0] if is_batched_guess else theta_in)

        def _rho_one(
            theta: jax.Array,
            prms: ThermoKineticParameters,
            temp_i: jax.Array,
            gpp_i: jax.Array,
        ) -> jax.Array:
            res_vec = model.surface_source_terms(
                theta,
                parameters=prms,
                temperature=temp_i,
                gas_partial_pressures=gpp_i,
            )
            return _scaled_residual_rho(
                model,
                theta,
                res_vec,
                parameters=prms,
                temperature=temp_i,
                gas_partial_pressures=gpp_i,
                tolerance=tolerance,
            )

        def _scan_body(
            carry_theta: jax.Array,
            row: tuple[jax.Array, jax.Array, Any],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
            temp_i, gpp_i, p_i = row
            prms = p_i if per_condition_parameters else params_arg
            resolved = model._effective_parameters(prms, temp_i) if model.thermo_models else prms
            th_n, it_n, conv_n, res_n, _m = model._solve_steady_state_coverages_with_iterations(
                initial_guess=carry_theta,
                parameters=resolved,
                temperature=temp_i,
                gas_partial_pressures=gpp_i,
                max_iterations=max_iterations,
                tolerance=tolerance,
                solver_method="newton",
            )
            conv_n = conv_n | (_rho_one(th_n, resolved, temp_i, gpp_i) <= 1.0)

            def _fallback(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                th_p, it_p, conv_p, res_p = model._solve_steady_state_ptc(
                    initial_guess=carry_theta,
                    parameters=resolved,
                    temperature=temp_i,
                    gas_partial_pressures=gpp_i,
                    max_iterations=max(int(max_iterations), 120),
                    tolerance=tolerance,
                )
                conv_p = conv_p | (_rho_one(th_p, resolved, temp_i, gpp_i) <= 1.0)
                th_m, st_m = model.solve_steady_state_coverages_multi_guess(
                    n_guesses=n_guesses,
                    initial_guess=carry_theta,
                    parameters=resolved,
                    temperature=temp_i,
                    gas_partial_pressures=gpp_i,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                )
                res_m = st_m.residual_norm if st_m.residual_norm is not None else jnp.asarray(0.0)
                conv_m = st_m.converged | (_rho_one(th_m, resolved, temp_i, gpp_i) <= 1.0)
                finite_p = jnp.where(jnp.isfinite(res_p), res_p, 1.0e30)
                finite_m = jnp.where(jnp.isfinite(res_m), res_m, 1.0e30)
                score_p = jnp.where(conv_p & jnp.isfinite(res_p), res_p, 1.0e30 + finite_p)
                score_m = jnp.where(conv_m & jnp.isfinite(res_m), res_m, 1.0e30 + finite_m)
                use_ptc = score_p <= score_m
                th_b = jnp.where(use_ptc, th_p, th_m)
                conv_b = jnp.where(use_ptc, conv_p, conv_m)
                res_b = jnp.where(use_ptc, res_p, res_m)
                it_b = jnp.asarray(it_n, dtype=jnp.int32) + jnp.where(
                    use_ptc,
                    jnp.asarray(it_p, dtype=jnp.int32),
                    jnp.asarray(st_m.iterations, dtype=jnp.int32),
                )
                return (
                    jnp.asarray(th_b, dtype=float),
                    jnp.asarray(it_b, dtype=jnp.int32),
                    jnp.asarray(conv_b, dtype=jnp.bool_),
                    jnp.asarray(res_b, dtype=float),
                )

            th_f, it_f, conv_f, res_f = jax.lax.cond(
                conv_n,
                lambda _: (
                    jnp.asarray(th_n, dtype=float),
                    jnp.asarray(it_n, dtype=jnp.int32),
                    jnp.asarray(conv_n, dtype=jnp.bool_),
                    jnp.asarray(res_n, dtype=float),
                ),
                _fallback,
                operand=None,
            )
            valid_next = jnp.all(jnp.isfinite(th_f)) & conv_f
            next_carry = model._project_adsorbates(jnp.where(valid_next, th_f, carry_theta))
            return next_carry, (th_f, conv_f, res_f, it_f)

        scan_params = (
            params_arg if per_condition_parameters else jnp.zeros((n_conditions,), dtype=float)
        )
        _, outputs = jax.lax.scan(_scan_body, init_carry, (temps, gpps, scan_params))
        return outputs

    return jax.jit(_solve_scan)


def _build_condition_batch_vmap_kernel(
    model: MicrokineticModel,
    *,
    solver_method: str,
    n_guesses: int,
    max_iterations: int,
    tolerance: float,
    is_batched_guess: bool,
    per_condition_parameters: bool,
) -> Any:
    def solve_one(
        temp: jax.Array,
        gpp: jax.Array,
        params: ThermoKineticParameters,
        theta_start: jax.Array,
    ) -> tuple[jax.Array, Any, Any, Any]:
        resolved = model._effective_parameters(params, temp) if model.thermo_models else params
        if solver_method == "multi_guess":
            theta, status = model.solve_steady_state_coverages_multi_guess(
                n_guesses=n_guesses,
                initial_guess=theta_start,
                parameters=resolved,
                temperature=temp,
                gas_partial_pressures=gpp,
                max_iterations=max_iterations,
                tolerance=tolerance,
            )
            converged = status.converged
            residual = (
                status.residual_norm if status.residual_norm is not None else jnp.asarray(0.0)
            )
            iterations = status.iterations
        elif solver_method == "ptc":
            theta, iterations, converged, residual = model._solve_steady_state_ptc(
                initial_guess=theta_start,
                parameters=resolved,
                temperature=temp,
                gas_partial_pressures=gpp,
                max_iterations=max(int(max_iterations), 120),
                tolerance=tolerance,
            )
        else:
            theta, iterations, converged, residual, _method = (
                model._solve_steady_state_coverages_with_iterations(
                    initial_guess=theta_start,
                    parameters=resolved,
                    temperature=temp,
                    gas_partial_pressures=gpp,
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                    solver_method="newton",
                )
            )
        # Uniform second opinion through the scale-invariant residual: the
        # inner solver's flag is rho-based already, so this only catches
        # paths whose own flag stayed absolute (defensive symmetry with the
        # scan-continuation kernel).
        residual_vector = model.surface_source_terms(
            theta,
            parameters=resolved,
            temperature=temp,
            gas_partial_pressures=gpp,
        )
        rho = _scaled_residual_rho(
            model,
            theta,
            residual_vector,
            parameters=resolved,
            temperature=temp,
            gas_partial_pressures=gpp,
            tolerance=tolerance,
        )
        converged = converged | (rho <= 1.0)
        return theta, converged, residual, iterations

    parameter_in_axes = 0 if per_condition_parameters else None
    guess_in_axes = 0 if is_batched_guess else None
    return jax.jit(jax.vmap(solve_one, in_axes=(0, 0, parameter_in_axes, guess_in_axes)))


def _compute_condition_batch_net_rates(
    model: MicrokineticModel,
    temperature_values: jax.Array,
    pressure_values: jax.Array,
    coverages: jax.Array,
    stacked_parameters: ThermoKineticParameters,
    *,
    per_condition_parameters: bool,
) -> jax.Array:
    def _net_rates_one(
        temp: jax.Array,
        gpp: jax.Array,
        theta: jax.Array,
        params: ThermoKineticParameters,
    ) -> jax.Array:
        resolved = model._effective_parameters(params, temp) if model.thermo_models else params
        return model.net_rates_array(
            theta,
            parameters=resolved,
            temperature=temp,
            gas_partial_pressures=gpp,
        )

    rate_cache: BoundedIdentityCache[Any] | None = getattr(
        model, "_condition_batch_net_rates_jit_cache", None
    )
    if rate_cache is None:
        rate_cache = BoundedIdentityCache(maxsize=64)
        model._condition_batch_net_rates_jit_cache = rate_cache
    rate_key = (per_condition_parameters, bool(model.thermo_models))
    net_rates_batch = rate_cache.get(rate_key)
    if net_rates_batch is None:
        parameter_in_axes = 0 if per_condition_parameters else None
        net_rates_batch = jax.jit(jax.vmap(_net_rates_one, in_axes=(0, 0, 0, parameter_in_axes)))
        rate_cache.set(rate_key, net_rates_batch, tracked_objects=(model,))
    return cast(
        jax.Array,
        net_rates_batch(temperature_values, pressure_values, coverages, stacked_parameters),
    )


def _extract_condition_row_parameters(
    stacked_parameters: ThermoKineticParameters,
    *,
    per_condition_parameters: bool,
    row_index: int,
) -> ThermoKineticParameters:
    if not per_condition_parameters:
        return stacked_parameters
    return cast(
        ThermoKineticParameters, jax.tree.map(lambda leaf: leaf[row_index], stacked_parameters)
    )


def _recover_stiff_condition_rows(
    model: MicrokineticModel,
    *,
    temperature_values: jax.Array,
    pressure_values: jax.Array,
    stacked_parameters: ThermoKineticParameters,
    per_condition_parameters: bool,
    theta0: jax.Array,
    is_batched_guess: bool,
    coverages: jax.Array,
    converged: jax.Array,
    residual_norms: jax.Array,
    iterations: jax.Array,
    max_iterations: int,
    tolerance: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Retry non-converged or non-finite batch rows via continuation, ODE, and Newton polish."""
    if model.n_adsorbates == 0:
        return coverages, converged, residual_norms, iterations

    cov_np = np.array(coverages, dtype=float, copy=True)
    conv_np = np.array(converged, dtype=bool, copy=True) & np.all(np.isfinite(cov_np), axis=1)
    res_np = np.array(residual_norms, dtype=float, copy=True)
    iters_np = np.array(iterations, dtype=int, copy=True)
    if bool(np.all(conv_np)):
        return coverages, jnp.asarray(conv_np, dtype=bool), residual_norms, iterations

    temp_np = np.asarray(temperature_values, dtype=float)
    gpp_np = np.asarray(pressure_values, dtype=float)
    fallback_tol = float(tolerance)
    polish_max_iter = max(int(max_iterations), 120)
    interior_seed = np.full(
        (model.n_adsorbates,),
        1.0 / float(model.n_adsorbates + 1),
        dtype=float,
    )

    pending = {int(idx) for idx in np.flatnonzero(~conv_np)}
    while pending:
        converged_indices = np.flatnonzero(conv_np)
        if converged_indices.size > 0:
            best_pair = min(
                (
                    (abs(idx - int(ref)), idx, int(ref))
                    for idx in pending
                    for ref in converged_indices
                ),
                key=lambda item: (item[0], item[1]),
            )
            idx = best_pair[1]
            seed_arr = cov_np[best_pair[2]]
        else:
            idx = min(pending)
            raw_seed = (
                np.asarray(theta0[idx], dtype=float)
                if is_batched_guess
                else np.asarray(theta0, dtype=float)
            )
            seed_arr = raw_seed if np.all(np.isfinite(raw_seed)) else interior_seed
        pending.remove(idx)

        row_params = _extract_condition_row_parameters(
            stacked_parameters,
            per_condition_parameters=per_condition_parameters,
            row_index=idx,
        )
        temp_val = float(temp_np[idx])
        gpp_jax = jnp.asarray(gpp_np[idx], dtype=float)
        if not np.all(np.isfinite(seed_arr)):
            seed_arr = interior_seed
        best_theta = (
            jnp.asarray(cov_np[idx], dtype=float)
            if bool(np.all(np.isfinite(cov_np[idx])))
            else model._project_adsorbates(jnp.asarray(seed_arr, dtype=float))
        )
        best_res = float(res_np[idx]) if np.isfinite(res_np[idx]) else float("inf")
        best_conv = False
        added_iters = 0

        candidate_seeds: list[jax.Array] = [
            model._project_adsorbates(jnp.asarray(seed_arr, dtype=float)),
        ]
        if bool(np.all(np.isfinite(cov_np[idx]))):
            candidate_seeds.append(model._project_adsorbates(jnp.asarray(cov_np[idx], dtype=float)))
        candidate_seeds.append(jnp.asarray(interior_seed, dtype=float))

        for seed in candidate_seeds:
            try:
                th_try, status_try = model.solve_steady_state_coverages_with_status(
                    initial_guess=seed,
                    parameters=row_params,
                    temperature=temp_val,
                    gas_partial_pressures=gpp_jax,
                    max_iterations=polish_max_iter,
                    tolerance=fallback_tol,
                    solver_method="auto",
                )
            except (RuntimeError, ValueError, TypeError, ArithmeticError):
                continue
            res_try = float(cast(Any, status_try.residual_norm))
            conv_try = bool(status_try.converged) and bool(jnp.all(jnp.isfinite(th_try)))
            added_iters += int(status_try.iterations)
            if np.isfinite(res_try) and (
                (conv_try and not best_conv) or (conv_try == best_conv and res_try < best_res)
            ):
                best_theta = th_try
                best_res = res_try
                best_conv = conv_try
            if best_conv:
                break

        if not best_conv:
            resolved_params = model._resolve_kinetic_parameters(row_params, temp_val)
            try:
                ode_theta, ode_res = model._ode_steady_state_fallback(
                    best_theta,
                    parameters=resolved_params,
                    temperature=temp_val,
                    gas_partial_pressures=gpp_jax,
                    tolerance=fallback_tol,
                )
                ode_res_f = float(ode_res)
                added_iters += 1
                if np.isfinite(ode_res_f) and ode_res_f < best_res:
                    best_theta = ode_theta
                    best_res = ode_res_f
                    # Same scale-invariant acceptance as the single-point
                    # solvers: the absolute norm alone would flag false
                    # roots of trace species as converged.
                    ode_conv = bool(
                        _scaled_residual_rho(
                            model,
                            ode_theta,
                            model.surface_source_terms(
                                ode_theta,
                                parameters=resolved_params,
                                temperature=temp_val,
                                gas_partial_pressures=gpp_jax,
                            ),
                            parameters=resolved_params,
                            temperature=temp_val,
                            gas_partial_pressures=gpp_jax,
                            tolerance=fallback_tol,
                        )
                        <= 1.0
                    )
                    best_conv = ode_conv
                polish_theta, polish_status = model.solve_steady_state_coverages_with_status(
                    initial_guess=ode_theta,
                    parameters=row_params,
                    temperature=temp_val,
                    gas_partial_pressures=gpp_jax,
                    max_iterations=polish_max_iter,
                    tolerance=fallback_tol,
                    solver_method="newton",
                )
                polish_res = float(cast(Any, polish_status.residual_norm))
                added_iters += int(polish_status.iterations)
                polish_conv = bool(polish_status.converged) and bool(
                    jnp.all(jnp.isfinite(polish_theta))
                )
                if np.isfinite(polish_res) and (
                    (polish_conv and not best_conv)
                    or (polish_conv == best_conv and polish_res < best_res)
                ):
                    best_theta = polish_theta
                    best_res = polish_res
                    best_conv = polish_conv
            except (RuntimeError, ValueError, TypeError, ArithmeticError):
                logger.debug("Batch row %d ODE+Newton fallback failed", idx, exc_info=True)

        if bool(jnp.all(jnp.isfinite(best_theta))) and (
            best_conv or not np.all(np.isfinite(cov_np[idx])) or best_res < res_np[idx]
        ):
            cov_np[idx] = np.asarray(best_theta, dtype=float)
            conv_np[idx] = bool(best_conv)
            res_np[idx] = float(best_res)
        iters_np[idx] = int(iters_np[idx]) + added_iters

    return (
        jnp.asarray(cov_np, dtype=float),
        jnp.asarray(conv_np, dtype=bool),
        jnp.asarray(res_np, dtype=float),
        jnp.asarray(iters_np, dtype=iterations.dtype),
    )


def solve_steady_state_condition_batch(
    model: MicrokineticModel,
    *,
    temperatures: Sequence[TemperatureLike] | jax.Array,
    gas_partial_pressures: Sequence[Mapping[str, float] | jax.Array] | jax.Array,
    parameters: ThermoKineticParameters | Sequence[ThermoKineticParameters] | None = None,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    n_guesses: int = 8,
    max_iterations: int = 64,
    tolerance: float = 1.0e-10,
    solver_method: str = "multi_guess",
    return_net_rates: bool = False,
    fallback_on_high_residual: bool = True,
) -> SteadyStateConditionBatch:
    """Solve one compiled kernel across a batch of (temperature, pressure) conditions."""

    if solver_method not in {"multi_guess", "newton", "ptc", "scan_continuation"}:
        raise ValueError(
            "condition batch supports solver_method 'multi_guess', 'newton', 'ptc', or "
            f"'scan_continuation' (got {solver_method!r}); other methods use eager Python "
            "control flow and cannot be traced"
        )

    temperature_values, pressure_values, n_conditions, theta0, is_batched_guess = (
        _coerce_condition_batch_inputs(model, temperatures, gas_partial_pressures, initial_guess)
    )
    stacked_parameters, per_condition_parameters = _stack_condition_batch_parameters(
        model, parameters, n_conditions
    )

    kernel_cache = getattr(model, "_condition_batch_jit_cache", None)
    if kernel_cache is None:
        kernel_cache = model._condition_batch_jit_cache = BoundedIdentityCache(maxsize=64)
    # The jitted kernels branch on ``model.thermo_models`` (dynamic thermo
    # corrections are folded in at trace time) and on ``model.pressure_mode``
    # (isochoric dispatch inside ``_solve_steady_state_coverages_with_iterations``);
    # both are read from the model object at trace time, so a cached kernel
    # compiled under one configuration must never be reused under another.
    cache_key: tuple[Any, ...] = (
        solver_method,
        int(n_guesses),
        int(max_iterations),
        float(tolerance),
        n_conditions,
        int(pressure_values.shape[1]),
        is_batched_guess,
        per_condition_parameters,
        bool(model.thermo_models),
        str(model.pressure_mode),
    )
    jitted_batch = kernel_cache.get(cache_key)
    if jitted_batch is None:
        if solver_method == "scan_continuation":
            jitted_batch = _build_scan_continuation_batch_kernel(
                model,
                n_conditions=n_conditions,
                n_guesses=n_guesses,
                max_iterations=max_iterations,
                tolerance=tolerance,
                is_batched_guess=is_batched_guess,
                per_condition_parameters=per_condition_parameters,
            )
        else:
            jitted_batch = _build_condition_batch_vmap_kernel(
                model,
                solver_method=solver_method,
                n_guesses=n_guesses,
                max_iterations=max_iterations,
                tolerance=tolerance,
                is_batched_guess=is_batched_guess,
                per_condition_parameters=per_condition_parameters,
            )
        kernel_cache.set(cache_key, jitted_batch, tracked_objects=(model,))

    coverages, converged, residual_norms, iterations = jitted_batch(
        temperature_values,
        pressure_values,
        stacked_parameters,
        theta0,
    )
    coverages = jnp.asarray(coverages, dtype=float)
    converged_arr = jnp.asarray(converged, dtype=bool)
    residual_arr = jnp.asarray(residual_norms, dtype=float)
    iterations_arr = jnp.asarray(iterations)
    row_finite = jnp.all(jnp.isfinite(coverages), axis=1)
    row_ok = row_finite & converged_arr
    if fallback_on_high_residual and model.n_adsorbates > 0 and not bool(jnp.all(row_ok)):
        coverages, converged_arr, residual_arr, iterations_arr = _recover_stiff_condition_rows(
            model,
            temperature_values=temperature_values,
            pressure_values=pressure_values,
            stacked_parameters=stacked_parameters,
            per_condition_parameters=per_condition_parameters,
            theta0=theta0,
            is_batched_guess=is_batched_guess,
            coverages=coverages,
            converged=converged_arr,
            residual_norms=residual_arr,
            iterations=iterations_arr,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        row_finite = jnp.all(jnp.isfinite(coverages), axis=1)
        row_ok = row_finite & converged_arr
    n_failed = 0 if bool(jnp.all(row_ok)) else int(jnp.sum(~row_ok))

    net_rates = None
    if return_net_rates:
        net_rates = _compute_condition_batch_net_rates(
            model,
            temperature_values,
            pressure_values,
            coverages,
            stacked_parameters,
            per_condition_parameters=per_condition_parameters,
        )

    return SteadyStateConditionBatch(
        coverages=coverages,
        converged=converged_arr,
        residual_norm=residual_arr,
        iterations=iterations_arr,
        solver_method=solver_method,
        n_conditions=n_conditions,
        n_failed=n_failed,
        net_rates=net_rates,
        net_reaction_labels=tuple(model.network.reaction_labels),
    )


def _ode_steady_state_fallback(
    model: MicrokineticModel,
    theta_ads: jax.Array,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: TemperatureLike | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    tolerance: float = 1.0e-10,
) -> tuple[jax.Array, float]:
    """Relax a stalled Newton iterate with the Diffrax transient path.

    Integrates the coverage ODE to successively larger final times
    (each integration bounded by the transient step cap), keeping the
    lowest-residual end point.  This reuses the existing
    :meth:`integrate_transient` machinery, so the fallback is
    consistent with the pseudo-transient seeding already used inside
    the ``"auto"`` solver path.
    """
    best_theta = theta_ads
    res0 = model.surface_source_terms(
        theta_ads,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )
    best_norm = float(jnp.linalg.norm(res0))
    best_rho = float(
        _scaled_residual_rho(
            model,
            theta_ads,
            res0,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
            tolerance=tolerance,
        )
    )
    if best_rho <= 1.0:
        return best_theta, best_norm
    deadline = time.monotonic() + _ODE_FALLBACK_TIME_BUDGET_S
    for final_time in _ODE_FALLBACK_FINAL_TIMES:
        if time.monotonic() > deadline:
            logger.warning(
                "ODE steady-state fallback exceeded its %.1f s budget; "
                "returning the best iterate with residual %.3e (not "
                "converged). Raise HETKIN_ODE_FALLBACK_BUDGET_S to try "
                "harder on a stiff network.",
                _ODE_FALLBACK_TIME_BUDGET_S,
                best_norm,
            )
            break
        try:
            solution = model.integrate_transient(
                final_time=final_time,
                num_points=16,
                max_steps=_ODE_FALLBACK_MAX_STEPS,
                initial_coverages=best_theta,
                parameters=parameters,
                gas_partial_pressures=gas_partial_pressures,
                temperature=temperature,
                throw=False,
            )
            theta_last = solution.adsorbate_coverages[-1]
            jax.block_until_ready(theta_last)  # surface deferred device errors
            theta_final = model._project_adsorbates(theta_last)
            res_final = model.surface_source_terms(
                theta_final,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_partial_pressures,
            )
            residual_norm = float(jnp.linalg.norm(res_final))
            ode_rho = float(
                _scaled_residual_rho(
                    model,
                    theta_final,
                    res_final,
                    parameters=parameters,
                    temperature=temperature,
                    gas_partial_pressures=gas_partial_pressures,
                    tolerance=tolerance,
                )
            )
        except (RuntimeError, ValueError, TypeError, ArithmeticError):
            # A stiff transient may exhaust its step budget for this
            # final time; skip it and keep the best relaxation so far.
            logger.debug(
                "ODE fallback integration to t=%g failed; keeping best iterate",
                final_time,
                exc_info=True,
            )
            continue
        if bool(_is_better_state(ode_rho, best_rho, residual_norm, best_norm, tolerance=tolerance)):
            best_theta = theta_final
            best_norm = residual_norm
            best_rho = ode_rho
        if best_rho <= 1.0:
            break
    return best_theta, best_norm


def scan_steady_states(
    model: MicrokineticModel,
    *,
    temperatures: jax.Array,
    initial_guess: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
) -> jax.Array:
    """Vectorize steady-state solves across temperature points."""

    guess = model._coerce_adsorbate_coverages(initial_guess)
    return jax.vmap(
        lambda temperature: model.solve_steady_state_coverages(
            initial_guess=guess,
            temperature=temperature,
        )
    )(jnp.asarray(temperatures, dtype=float))
