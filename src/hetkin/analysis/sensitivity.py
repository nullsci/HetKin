#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Sensitivity analysis: DRC, DSC, reaction orders, apparent activation energy.

All quantities are computed via JAX autodiff.  The non-differentiable Newton
steady-state loop is bypassed with the implicit function theorem::

    theta_ss   = stop_gradient(solve_steady_state_coverages(params))
    F(theta; params) = surface_source_terms(theta; params)
    J          = d F / d theta | theta=theta_ss
    theta_diff = theta_ss - J^{-1} F(theta_ss; params)

``theta_diff`` evaluates to ``theta_ss`` numerically yet carries the correct
parameter gradient through ``F`` and ``J``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.core._cache import BoundedIdentityCache, identity_token, weak_object_accessor
from hetkin.core.linear_solve import solve_ift_linear as _shared_solve_ift_linear
from hetkin.core.units import K_B_EV as _K_B_EV

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel


def _resolve_temperature(model: MicrokineticModel, temperature: float | None) -> float:
    return float(model.temperature if temperature is None else temperature)


def _parameter_array(value: jax.Array | None, *, field_name: str) -> jax.Array:
    if value is None:
        raise ValueError(f"{field_name} must be materialized before sensitivity analysis")
    return value


def _resolve_gas_pressures(
    model: MicrokineticModel,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None,
) -> jax.Array:
    if gas_partial_pressures is None:
        return jnp.asarray(model.gas_partial_pressures, dtype=float)
    if isinstance(gas_partial_pressures, Mapping):
        return jnp.asarray(
            [float(gas_partial_pressures.get(name, 0.0)) for name in model.gas_species],
            dtype=float,
        )
    return jnp.asarray(gas_partial_pressures, dtype=float)


def _solve_ift_linear(jacobian: jax.Array, rhs: jax.Array) -> jax.Array:
    """Solve ``jacobian @ x = rhs`` via the shared implicit-function-theorem helper.

    Thin alias kept for backward compatibility (``hetkin.analysis.drc`` and the
    test suite import it from here); the implementation lives in
    :func:`hetkin.core.linear_solve.solve_ift_linear`.
    """

    return _shared_solve_ift_linear(jacobian, rhs)


def _differentiable_steady_state_with_vacancy(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    *,
    temperature: float | jax.Array,
    gas_pressures: jax.Array,
    initial_guess: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None]:
    """Return ``(theta_diff, theta_vacant_diff)`` carrying IFT gradients w.r.t. ``parameters``."""

    # Stop gradients on the solver inputs rather than only on its output:
    # the IFT correction below differentiates through ``residual_z`` at the
    # converged anchor, so linearizing the iterative Newton/homotopy solver
    # itself is both mathematically discarded and hugely expensive to trace.
    def _stop_if_array(x: Any) -> Any:
        return jax.lax.stop_gradient(x) if isinstance(x, (jax.Array, jax.core.Tracer)) else x

    theta_ss, solve_status = model.solve_steady_state_coverages_with_status(
        initial_guess=(
            jax.tree_util.tree_map(_stop_if_array, initial_guess)
            if initial_guess is not None
            else None
        ),
        parameters=jax.tree_util.tree_map(_stop_if_array, parameters),
        temperature=_stop_if_array(temperature),
        gas_partial_pressures=_stop_if_array(gas_pressures),
    )
    theta_ss = jax.lax.stop_gradient(theta_ss)

    # The warning path needs concrete status fields.  Under ``jax.grad`` the
    # AD linearization concretises the (dead) loop counter ``iterations``
    # while ``residual_norm``/``converged`` stay traced, so key the check on
    # the residual and skip the warning whenever any field is still traced.
    if (
        not isinstance(solve_status.residual_norm, jax.core.Tracer)
        and not isinstance(solve_status.converged, jax.core.Tracer)
        and not solve_status.converged
    ):
        if solve_status.residual_norm is None:
            residual_text = "unknown"
        else:
            residual_text = f"{solve_status.residual_norm:.3e}"
        warnings.warn(
            "sensitivity analysis: steady-state solve did not converge "
            f"(residual norm {residual_text} after {solve_status.iterations} "
            "iterations); sensitivity results may be unreliable",
            stacklevel=2,
        )

    if model.n_adsorbates == 0:
        return theta_ss, None

    log_ratios = getattr(solve_status, "log_ratios", None)
    active_mask = getattr(solve_status, "active_mask", None)
    if (
        log_ratios is not None
        and active_mask is not None
        and hasattr(model, "_closed_site_conservation")
        and not model._closed_site_conservation
    ):
        from hetkin.meanfield._log_ratio_solver import _Z_CLIP, z_to_coverages

        group_ids = jnp.asarray(model._adsorbate_group_ids, dtype=jnp.int32)
        n_groups = max(len(model._site_group_site_indices), 1)
        z_ss = jax.lax.stop_gradient(jnp.asarray(log_ratios, dtype=float))
        active = jax.lax.stop_gradient(jnp.asarray(active_mask, dtype=bool))
        active_diff = active & (jnp.abs(z_ss) < _Z_CLIP)

        def residual_z(z_vec: jax.Array, params: ThermoKineticParameters) -> jax.Array:
            th_z, tv_z = z_to_coverages(z_vec, active, group_ids, n_groups, closed=False)
            return model.surface_source_terms(
                th_z,
                parameters=params,
                temperature=temperature,
                gas_partial_pressures=gas_pressures,
                theta_vacant=tv_z,
            )

        eye = jnp.eye(model.n_adsorbates, dtype=float)
        jac_z = jax.lax.stop_gradient(jax.jacfwd(residual_z, argnums=0)(z_ss, parameters))
        jac_masked = jnp.where(active_diff[:, None] & active_diff[None, :], jac_z, eye)
        f_masked = jnp.where(active_diff, residual_z(z_ss, parameters), 0.0)
        delta_z = _solve_ift_linear(jac_masked, f_masked)
        z_diff = z_ss - jnp.where(active_diff, delta_z, 0.0)
        theta_diff, tv_diff = z_to_coverages(z_diff, active, group_ids, n_groups, closed=False)
        return jnp.asarray(theta_diff, dtype=float), jnp.asarray(tv_diff, dtype=float)

    def residual(theta: jax.Array, params: ThermoKineticParameters) -> jax.Array:
        return model.surface_source_terms(
            theta,
            parameters=params,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )

    # The Jacobian enters the IFT gradient as a constant (standard
    # construction): ``d theta_ss / d p = -J^{-1} dF/dp``.  Differentiating J
    # as well would add the second-order term ``J^{-1} (dJ/dp) J^{-1} F``,
    # which only vanishes when F is exactly zero at the anchor.
    jacobian = jax.lax.stop_gradient(jax.jacfwd(residual, argnums=0)(theta_ss, parameters))
    f_value = residual(theta_ss, parameters)
    delta = _solve_ift_linear(jacobian, f_value)
    return jnp.asarray(theta_ss - delta, dtype=float), None


def _differentiable_steady_state(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    *,
    temperature: float | jax.Array,
    gas_pressures: jax.Array,
    initial_guess: jax.Array | None,
) -> jax.Array:
    """Return a theta that equals the steady state but carries grad w.r.t. ``parameters``.

    Single Newton correction step anchored at the non-diff ``theta_ss``; this is
    the standard IFT trick for differentiating through a fixed point.
    """
    return _differentiable_steady_state_with_vacancy(
        model,
        parameters,
        temperature=temperature,
        gas_pressures=gas_pressures,
        initial_guess=initial_guess,
    )[0]


def _target_index(model: MicrokineticModel, target_reaction: str | None) -> int:
    labels = list(model.network.reaction_labels)
    if not labels:
        raise ValueError("Model has no reactions to analyze.")
    if target_reaction is None:
        return 0
    if target_reaction not in labels:
        raise ValueError(
            f"target_reaction={target_reaction!r} not in network.reaction_labels={labels!r}"
        )
    return labels.index(target_reaction)


def _perturbed_params(
    parameters: ThermoKineticParameters,
    delta: jax.Array,
    *,
    temperature: float | None = None,
) -> ThermoKineticParameters:
    """Shift the transition-state energy of each reaction by ``delta[i]``.

    Shifting forward and reverse prefactor logs equally by ``-delta / kT``
    raises forward and reverse barriers identically (preserving equilibrium
    constants) uniformly across explicit-TS, BEP, Blowers-Masel, TS-matrix,
    and Hertz-Knudsen rate families.  Falls back to direct barrier shifting if
    ``temperature`` is omitted.
    """

    if temperature is not None:
        # Tracer-safe ``float(p.boltzmann_ev_per_k or _K_B_EV)`` replacement:
        # the fallback must survive ``parameters`` arriving as a traced pytree
        # under the compiled DRC kernel (``float()``/``or`` would concretise).
        boltzmann = jnp.asarray(parameters.boltzmann_ev_per_k, dtype=float)
        k_b = jnp.where(boltzmann != 0.0, boltzmann, jnp.asarray(_K_B_EV, dtype=float))
        k_t = k_b * float(temperature)
        log_shift = -delta / k_t
        prefactor_log = _parameter_array(
            parameters.prefactor_log,
            field_name="prefactor_log",
        )
        reverse_prefactor_log = _parameter_array(
            parameters.reverse_prefactor_log,
            field_name="reverse_prefactor_log",
        )
        return replace(
            parameters,
            prefactor_log=prefactor_log + log_shift,
            reverse_prefactor_log=reverse_prefactor_log + log_shift,
        )

    ts_matrix = _parameter_array(
        parameters.transition_state_matrix,
        field_name="transition_state_matrix",
    )
    ts_offsets_base = _parameter_array(
        parameters.transition_state_offsets,
        field_name="transition_state_offsets",
    )
    reverse_base = _parameter_array(
        parameters.reverse_activation_energy,
        field_name="reverse_activation_energy",
    )
    base = parameters.base_activation_energy + delta
    has_ts = jnp.isfinite(ts_offsets_base) | jnp.any(jnp.isfinite(ts_matrix), axis=1)
    safe_ts_offsets = jnp.where(jnp.isfinite(ts_offsets_base), ts_offsets_base, 0.0)
    ts_offsets = jnp.where(
        has_ts,
        safe_ts_offsets + delta,
        ts_offsets_base,
    )
    reverse = jnp.where(
        jnp.isfinite(reverse_base),
        reverse_base + delta,
        reverse_base,
    )
    return replace(
        parameters,
        base_activation_energy=base,
        transition_state_offsets=ts_offsets,
        reverse_activation_energy=reverse,
    )


def _net_rate_at(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    *,
    temperature: float,
    gas_pressures: jax.Array,
    initial_guess: jax.Array | None,
    target_idx: int,
) -> jax.Array:
    theta_diff, tv_diff = _differentiable_steady_state_with_vacancy(
        model,
        parameters,
        temperature=temperature,
        gas_pressures=gas_pressures,
        initial_guess=initial_guess,
    )
    rates = model.net_rates_array(
        theta_diff,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_pressures,
        theta_vacant=tv_diff,
    )
    return rates[target_idx]


def _resolve_runtime_parameters(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters | None,
    *,
    temperature: float,
) -> ThermoKineticParameters:
    if parameters is not None:
        return parameters
    return model.build_runtime_parameters(temperature=temperature)


_DRC_GRAD_JIT_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=64)
_SENSITIVITY_JIT_CACHE: BoundedIdentityCache[Any] = BoundedIdentityCache(maxsize=64)


def _resolve_guess_arg(
    model: MicrokineticModel,
    initial_guess: jax.Array | Mapping[str, float] | Sequence[float] | None,
) -> tuple[jax.Array, tuple[int, ...] | None]:
    if model.n_adsorbates > 0:
        resolved = model._coerce_adsorbate_coverages(initial_guess)
        return resolved, tuple(int(dim) for dim in resolved.shape)
    return jnp.zeros((0,), dtype=float), None


def _drc_gradient_kernel(
    model: MicrokineticModel,
    parameters: ThermoKineticParameters,
    *,
    target_idx: int,
    temperature: float,
    initial_guess: jax.Array | Mapping[str, float] | Sequence[float] | None,
) -> tuple[
    Callable[[jax.Array, ThermoKineticParameters, jax.Array, jax.Array], jax.Array],
    jax.Array | None,
]:
    """Return the cached ``jax.jit(jax.grad(log_rate))`` kernel and resolved guess.

    ``MicrokineticModel`` is not a pytree, so the kernel closes over the model
    through a weak accessor instead of taking it as a traced argument.  The
    cache key therefore carries every model attribute the kernel reads at
    trace time (thermo-model presence, pressure mode) plus everything else the
    kernel closes over: the parameter pytree structure, the target reaction
    index, and the temperature.  Traced arguments are the delta vector, the
    parameters pytree, the gas partial pressures, and the resolved initial
    guess (coerced exactly as the solver would coerce it, so a ``None`` guess
    and the solver default produce one identical traced array; its shape is
    part of the kernel signature, and fresh per-call guess values ride in as a
    traced argument rather than a stale closure constant).
    """

    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    resolved_guess: jax.Array | None = None
    guess_key: tuple[int, ...] | None = None
    if model.n_adsorbates > 0:
        resolved_guess = model._coerce_adsorbate_coverages(initial_guess)
        guess_key = tuple(int(dim) for dim in resolved_guess.shape)
    cache_key = (
        identity_token(model),
        p_treedef,
        bool(model.thermo_models),
        str(model.pressure_mode),
        int(target_idx),
        float(temperature),
        guess_key,
    )
    cached = _DRC_GRAD_JIT_CACHE.get(cache_key)
    if cached is not None:
        return cast(
            tuple[
                Callable[[jax.Array, ThermoKineticParameters, jax.Array, jax.Array], jax.Array],
                jax.Array | None,
            ],
            cached,
        )

    get_model = weak_object_accessor(model)

    def log_rate(
        delta: jax.Array,
        params: ThermoKineticParameters,
        gas_pressures: jax.Array,
        guess: jax.Array,
    ) -> jax.Array:
        mdl = get_model()
        perturbed = _perturbed_params(params, delta, temperature=temperature)
        rate = _net_rate_at(
            mdl,
            perturbed,
            temperature=temperature,
            gas_pressures=gas_pressures,
            initial_guess=guess,
            target_idx=target_idx,
        )
        return jnp.log(jnp.abs(rate) + 1.0e-300)

    kernel = cast(
        Callable[[jax.Array, ThermoKineticParameters, jax.Array, jax.Array], jax.Array],
        jax.jit(jax.grad(log_rate, argnums=0)),
    )
    entry = (kernel, resolved_guess)
    _DRC_GRAD_JIT_CACHE.set(cache_key, entry, tracked_objects=(model,))
    return entry


def degree_rate_control(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> dict[str, float]:
    """Campbell degree of rate control X_RC per elementary step.

    ``X_RC,i = -kT * ∂ ln(r_target) / ∂ G_TS,i`` (dimensionless; equivalently
    ``∂ ln(r_target) / ∂(-G_TS,i / kT)``).  By the sum rule the returned values
    satisfy ``sum(X_RC) ≈ 1`` for a well-defined mechanism.

    The reverse-mode sweep runs through :func:`_drc_gradient_kernel` — a
    per-model cached ``jax.jit(jax.grad(...))`` — so warm calls cost the same
    order as a hand-jitted gradient instead of re-tracing eagerly per call.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    n_reactions = int(parameters.base_activation_energy.shape[0])
    kernel, resolved_guess = _drc_gradient_kernel(
        model,
        parameters,
        target_idx=target_idx,
        temperature=temperature,
        initial_guess=initial_guess,
    )
    zero = jnp.zeros((n_reactions,), dtype=float)
    guess_arg = resolved_guess if resolved_guess is not None else jnp.zeros((0,), dtype=float)
    gradient = kernel(zero, parameters, gas_pressures, guess_arg)
    kT = _K_B_EV * temperature
    x_rc = np.asarray(-kT * gradient, dtype=float)  # one host transfer, not per-label indexing
    return {label: float(x_rc[i]) for i, label in enumerate(model.network.reaction_labels)}


def degree_rate_control_batch(
    model: MicrokineticModel,
    *,
    coverages_batch: jax.Array,
    parameters_batch: ThermoKineticParameters,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> jax.Array:
    """Vectorized Campbell DRC ``(N, n_reactions)`` at pre-solved steady states.

    Uses the implicit function theorem anchored at each converged ``theta_ss``
    row so the full descriptor or condition batch differentiates in one XLA
    ``jit(vmap(...))`` launch instead of re-solving and re-tracing per point.
    """
    resolved_T = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    target_idx = _target_index(model, target_reaction)
    cov_arr = jnp.asarray(coverages_batch, dtype=float)
    n_batch = int(cov_arr.shape[0])
    n_reactions = int(parameters_batch.base_activation_energy.shape[-1])
    zero = jnp.zeros((n_reactions,), dtype=float)
    n_ads = model.n_adsorbates

    cache = getattr(model, "_drc_batch_jit_cache", None)
    if cache is None:
        cache = {}
        model._drc_batch_jit_cache = cache  # type: ignore[attr-defined]
    cache_key = (target_idx, n_batch, n_reactions)
    kernel = cache.get(cache_key)
    if kernel is None:

        def _drc_one(
            theta_ss: jax.Array,
            params: ThermoKineticParameters,
            temp_in: jax.Array,
            gpp_in: jax.Array,
        ) -> jax.Array:
            theta_anchor = jax.lax.stop_gradient(theta_ss)

            def _log_rate(delta: jax.Array) -> jax.Array:
                log_shift = -delta / (_K_B_EV * temp_in)
                prefactor_log = _parameter_array(params.prefactor_log, field_name="prefactor_log")
                reverse_prefactor_log = _parameter_array(
                    params.reverse_prefactor_log,
                    field_name="reverse_prefactor_log",
                )
                perturbed = replace(
                    params,
                    prefactor_log=prefactor_log + log_shift,
                    reverse_prefactor_log=reverse_prefactor_log + log_shift,
                )
                if n_ads == 0:
                    theta_diff = theta_anchor
                else:

                    def _res(theta_val: jax.Array) -> jax.Array:
                        return model.surface_source_terms(
                            theta_val,
                            parameters=perturbed,
                            temperature=temp_in,
                            gas_partial_pressures=gpp_in,
                        )

                    # Same constant-Jacobian IFT construction as
                    # ``_differentiable_steady_state``: the Jacobian carries no
                    # parameter gradient, so the batch and scalar DRC paths
                    # agree.
                    jac = jax.lax.stop_gradient(jax.jacfwd(_res)(theta_anchor))
                    theta_diff = theta_anchor - _solve_ift_linear(jac, _res(theta_anchor))
                rates = model.net_rates_array(
                    theta_diff,
                    parameters=perturbed,
                    temperature=temp_in,
                    gas_partial_pressures=gpp_in,
                )
                return jnp.log(jnp.abs(rates[target_idx]) + 1.0e-300)

            grad = jax.grad(_log_rate)(zero)
            return cast(jax.Array, -_K_B_EV * temp_in * grad)

        kernel = jax.jit(jax.vmap(_drc_one, in_axes=(0, 0, None, None)))
        cache[cache_key] = kernel

    return cast(
        jax.Array,
        kernel(
            cov_arr,
            parameters_batch,
            jnp.asarray(resolved_T, dtype=float),
            gas_pressures,
        ),
    )


def degree_selectivity_control(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    numerator_reaction: str,
    denominator_reaction: str,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> dict[str, float]:
    """Degree of selectivity control for ``r_num / r_den``.

    ``X_SC,i = -(1/kT) * ∂ ln(r_num/r_den) / ∂ G_TS,i``.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    num_idx = _target_index(model, numerator_reaction)
    den_idx = _target_index(model, denominator_reaction)
    n_reactions = int(parameters.base_activation_energy.shape[0])
    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    guess_arg, guess_key = _resolve_guess_arg(model, initial_guess)
    cache_key = (
        "dsc",
        identity_token(model),
        p_treedef,
        bool(model.thermo_models),
        str(model.pressure_mode),
        int(num_idx),
        int(den_idx),
        float(temperature),
        guess_key,
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def log_ratio(
            delta: jax.Array,
            params: ThermoKineticParameters,
            pressures: jax.Array,
            guess: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            perturbed = _perturbed_params(params, delta, temperature=temperature)
            guess_val = guess if mdl.n_adsorbates > 0 else None
            theta_diff, tv_diff = _differentiable_steady_state_with_vacancy(
                mdl,
                perturbed,
                temperature=temperature,
                gas_pressures=pressures,
                initial_guess=guess_val,
            )
            rates = mdl.net_rates_array(
                theta_diff,
                parameters=perturbed,
                temperature=temperature,
                gas_partial_pressures=pressures,
                theta_vacant=tv_diff,
            )
            numerator = jnp.abs(rates[num_idx]) + 1.0e-300
            denominator = jnp.abs(rates[den_idx]) + 1.0e-300
            return jnp.log(numerator) - jnp.log(denominator)

        kernel = jax.jit(jax.grad(log_ratio))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    zero = jnp.zeros((n_reactions,), dtype=float)
    gradient = kernel(zero, parameters, gas_pressures, guess_arg)
    kT = _K_B_EV * temperature
    x_sc = np.asarray(-kT * gradient, dtype=float)
    return {label: float(x_sc[i]) for i, label in enumerate(model.network.reaction_labels)}


def reaction_order(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    species: str | Sequence[str] | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> dict[str, float]:
    """Reaction orders ``n_j = ∂ ln(r_target) / ∂ ln(p_j)`` for gas-phase species.

    When ``species`` is None, returns orders for all gas species.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    gas_species = tuple(model.gas_species)
    if not gas_species:
        return {}

    if species is None:
        requested = gas_species
    elif isinstance(species, str):
        requested = (species,)
    else:
        requested = tuple(species)
    unknown = set(requested) - set(gas_species)
    if unknown:
        raise ValueError(f"Unknown gas species: {sorted(unknown)!r}. Known: {gas_species!r}")

    log_p0 = jnp.log(jnp.maximum(gas_pressures, 1.0e-300))
    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    guess_arg, guess_key = _resolve_guess_arg(model, initial_guess)
    cache_key = (
        "reaction_order",
        identity_token(model),
        p_treedef,
        bool(model.thermo_models),
        str(model.pressure_mode),
        int(target_idx),
        float(temperature),
        guess_key,
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def log_rate(
            log_p: jax.Array,
            params: ThermoKineticParameters,
            guess: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            pressures = jnp.exp(log_p)
            guess_val = guess if mdl.n_adsorbates > 0 else None
            theta_diff, tv_diff = _differentiable_steady_state_with_vacancy(
                mdl,
                params,
                temperature=temperature,
                gas_pressures=pressures,
                initial_guess=guess_val,
            )
            rates = mdl.net_rates_array(
                theta_diff,
                parameters=params,
                temperature=temperature,
                gas_partial_pressures=pressures,
                theta_vacant=tv_diff,
            )
            return jnp.log(jnp.abs(rates[target_idx]) + 1.0e-300)

        kernel = jax.jit(jax.grad(log_rate))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    gradient = np.asarray(kernel(log_p0, parameters, guess_arg), dtype=float)
    return {name: float(gradient[gas_species.index(name)]) for name in requested}


def apparent_activation_energy(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> float:
    """Apparent activation energy E_a,app = -kT^2 * ∂ ln(r)/∂T (eV).

    Equivalent to ``-k * ∂ ln(r)/∂(1/T) * (-T^2) = kT^2 * ∂ ln(r)/∂T``.
    """

    explicit_parameters = parameters is not None
    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    resolved_parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    _, p_treedef = jax.tree_util.tree_flatten(resolved_parameters)
    guess_arg, guess_key = _resolve_guess_arg(model, initial_guess)
    cache_key = (
        "ea_app",
        identity_token(model),
        p_treedef,
        bool(explicit_parameters),
        bool(model.thermo_models),
        str(model.pressure_mode),
        int(target_idx),
        guess_key,
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def log_rate(
            temp_val: jax.Array,
            params_in: ThermoKineticParameters,
            pressures: jax.Array,
            guess: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            params_at_T = (
                params_in
                if explicit_parameters
                else mdl.build_runtime_parameters(temperature=temp_val)
            )
            guess_val = guess if mdl.n_adsorbates > 0 else None
            theta_diff, tv_diff = _differentiable_steady_state_with_vacancy(
                mdl,
                params_at_T,
                temperature=temp_val,
                gas_pressures=pressures,
                initial_guess=guess_val,
            )
            rates = mdl.net_rates_array(
                theta_diff,
                parameters=params_at_T,
                temperature=temp_val,
                gas_partial_pressures=pressures,
                theta_vacant=tv_diff,
            )
            return jnp.log(jnp.abs(rates[target_idx]) + 1.0e-300)

        kernel = jax.jit(jax.grad(log_rate))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    T = jnp.asarray(temperature, dtype=float)
    d_lnr_dT = float(kernel(T, resolved_parameters, gas_pressures, guess_arg))
    return float(_K_B_EV * float(temperature) * float(temperature) * d_lnr_dT)


def energy_sensitivity(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> dict[str, float]:
    """Species-energy sensitivity ``∂ ln(r_target) / ∂ G_j`` (1/eV).

    One entry per species in ``model.network.species_names``.  Useful for
    thermodynamic DRC where you want to see how perturbing a binding energy
    propagates through the mechanism.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    n_species = int(parameters.species_energies.shape[0])
    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    guess_arg, guess_key = _resolve_guess_arg(model, initial_guess)
    cache_key = (
        "energy_sens",
        identity_token(model),
        p_treedef,
        bool(model.thermo_models),
        str(model.pressure_mode),
        int(target_idx),
        float(temperature),
        guess_key,
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def log_rate(
            species_shift: jax.Array,
            params: ThermoKineticParameters,
            pressures: jax.Array,
            guess: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            perturbed = replace(
                params,
                species_energies=params.species_energies + species_shift,
            )
            guess_val = guess if mdl.n_adsorbates > 0 else None
            rate = _net_rate_at(
                mdl,
                perturbed,
                temperature=temperature,
                gas_pressures=pressures,
                initial_guess=guess_val,
                target_idx=target_idx,
            )
            return jnp.log(jnp.abs(rate) + 1.0e-300)

        kernel = jax.jit(jax.grad(log_rate))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    zero = jnp.zeros((n_species,), dtype=float)
    gradient = np.asarray(kernel(zero, parameters, gas_pressures, guess_arg), dtype=float)
    return {name: float(gradient[i]) for i, name in enumerate(model.network.species_names)}


def _finite_diff_drc(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
    epsilon: float = 1.0e-3,
) -> dict[str, float]:
    """Central finite-difference reference implementation of DRC.

    Used by tests to validate the autodiff path.  Not intended for production.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    n_reactions = int(parameters.base_activation_energy.shape[0])

    def rate_at(delta_array: Any) -> float:
        perturbed = _perturbed_params(
            parameters, jnp.asarray(delta_array, dtype=float), temperature=temperature
        )
        theta_ss = model.solve_steady_state_coverages(
            initial_guess=initial_guess,
            parameters=perturbed,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        rates = model.net_rates_array(
            theta_ss,
            parameters=perturbed,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        return float(jnp.abs(rates[target_idx]))

    kT = _K_B_EV * temperature
    result: dict[str, float] = {}
    for i, label in enumerate(model.network.reaction_labels):
        plus = [0.0] * n_reactions
        minus = [0.0] * n_reactions
        plus[i] = epsilon
        minus[i] = -epsilon
        r_plus = rate_at(plus)
        r_minus = rate_at(minus)
        # ∂ ln r / ∂ delta ≈ (ln r+ - ln r-) / (2ε)
        d_lnr = (jnp.log(r_plus + 1.0e-300) - jnp.log(r_minus + 1.0e-300)) / (2.0 * epsilon)
        result[label] = float(-kT * d_lnr)
    return result


# ---------------------------------------------------------------------------
# Indexed (time / axial) per-reaction parameter sensitivities
# ---------------------------------------------------------------------------


def _solve_steady_state_robust(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters,
    temperature: float,
    gas_pressures: jax.Array,
    initial_guess: jax.Array | None = None,
) -> jax.Array:
    """Steady-state solve with residual verification and method retries.

    The default ``"auto"`` pipeline can occasionally stall on stiff
    mechanisms (its log-space fallback exits non-converged with a large
    residual), which would silently corrupt derivative-based analyses.  This
    helper verifies the residual of the returned coverage and retries with
    the strictly-positive numbers parameterisations when needed, warning only
    if every attempt fails.  Eager (concrete) path only.
    """

    def attempt(method: str) -> tuple[jax.Array, bool]:
        theta, status = model.solve_steady_state_coverages_with_status(
            initial_guess=initial_guess,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            solver_method=method,
        )
        if model.n_adsorbates == 0:
            return theta, True
        return theta, bool(status.converged) and bool(jnp.all(jnp.isfinite(theta)))

    for method in ("auto", "numbers_squared", "numbers_exponential", "newton", "log_newton"):
        theta, ok = attempt(method)
        if ok:
            return theta
    warnings.warn(
        "sensitivity analysis: steady-state solve did not converge under any "
        "solver method; results may be unreliable",
        stacklevel=2,
    )
    return theta


def _perturb_reaction_parameter(
    parameters: ThermoKineticParameters,
    delta: jax.Array,
    *,
    parameter: str,
    temperature: float,
) -> ThermoKineticParameters:
    """Apply a per-reaction parameter perturbation ``delta[i]``.

    ``parameter="ln_prefactor"`` scales the forward rate constant of step
    ``i`` by ``exp(delta[i])`` (``prefactor_log`` shift); the reverse constant
    is untouched, so the equilibrium constant moves with the forward step.

    ``parameter="barrier"`` raises the forward BEP barrier of step ``i`` by
    ``delta[i]`` (eV); the reverse barrier is untouched.
    """

    if parameter == "ln_prefactor":
        prefactor = _parameter_array(
            parameters.prefactor_log,
            field_name="prefactor_log",
        )
        return replace(parameters, prefactor_log=prefactor + delta)
    if parameter == "barrier":
        base = _parameter_array(
            parameters.base_activation_energy,
            field_name="base_activation_energy",
        )
        ts_offsets_base = _parameter_array(
            parameters.transition_state_offsets,
            field_name="transition_state_offsets",
        )
        ts_offsets = jnp.where(
            jnp.isfinite(ts_offsets_base),
            ts_offsets_base + delta,
            ts_offsets_base,
        )
        return replace(
            parameters,
            base_activation_energy=base + delta,
            transition_state_offsets=ts_offsets,
        )
    raise ValueError(f"parameter must be 'ln_prefactor' or 'barrier', got {parameter!r}")


def _ode_log_rate_trajectory(
    model: MicrokineticModel,
    delta: jax.Array,
    *,
    final_time: float,
    num_points: int,
    initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None,
    parameters: ThermoKineticParameters,
    temperature: float,
    gas_pressures: jax.Array,
    target_idx: int,
    parameter: str,
) -> jax.Array:
    perturbed = _perturb_reaction_parameter(
        parameters,
        delta,
        parameter=parameter,
        temperature=temperature,
    )
    solution = model.integrate_transient(
        final_time=final_time,
        num_points=num_points,
        initial_coverages=initial_coverages,
        parameters=perturbed,
        temperature=temperature,
        gas_partial_pressures=gas_pressures,
    )
    rates = solution.net_rates[:, target_idx]
    return jnp.log(jnp.abs(rates) + 1.0e-300)


def trajectory_sensitivity(
    model: MicrokineticModel,
    *,
    final_time: float,
    num_points: int,
    initial_coverages: Mapping[str, float] | Sequence[float] | jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    target_reaction: str | None = None,
    parameter: str = "ln_prefactor",
) -> dict[str, jax.Array]:
    """Per-reaction parameter sensitivities along a transient trajectory.

    Integrates the transient ODE (``model.integrate_transient``) and
    differentiates the saved net-rate trajectory with respect to the
    per-reaction parameter vector, giving the full time series
    ``d ln(r_target(t)) / d parameter_i`` (sensitivity time series, MKMCXX
    style — the coverage response through the ODE is included).  ``jax.jacrev``
    over the delta vector is the batched equivalent of
    ``jax.vmap(jax.grad(...))`` across the reactions.  Note that reverse-mode
    differentiation replays the ODE once per saved time point, so keep
    ``num_points`` modest.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    final_time:
        End of the transient window (s).
    num_points:
        Number of saved time points.
    initial_coverages:
        Initial coverages for the transient integration.
    parameters:
        Optional runtime parameters; defaults to ``model.build_runtime_parameters``.
    temperature:
        Overrides the model temperature (K).
    gas_partial_pressures:
        Overrides the gas partial pressures (bar).
    target_reaction:
        Reaction whose net rate is the observable; defaults to the first
        reaction in network order.
    parameter:
        ``"ln_prefactor"`` (default): sensitivity to ``ln`` of the forward
        pre-factor; ``"barrier"``: sensitivity to the forward BEP barrier (eV).

    Returns
    -------
    dict[str, jax.Array]
        One ``(num_points,)`` sensitivity array per reaction label.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    n_reactions = int(parameters.base_activation_energy.shape[0])
    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    guess_arg, guess_key = _resolve_guess_arg(model, initial_coverages)
    cache_key = (
        "trajectory",
        identity_token(model),
        p_treedef,
        float(final_time),
        int(num_points),
        int(target_idx),
        str(parameter),
        float(temperature),
        guess_key,
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def _ode_log_rate(
            delta: jax.Array,
            params: ThermoKineticParameters,
            pressures: jax.Array,
            guess: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            init_cov = guess if mdl.n_adsorbates > 0 else None
            return _ode_log_rate_trajectory(
                mdl,
                delta,
                final_time=final_time,
                num_points=num_points,
                initial_coverages=init_cov,
                parameters=params,
                temperature=temperature,
                gas_pressures=pressures,
                target_idx=target_idx,
                parameter=parameter,
            )

        kernel = jax.jit(jax.jacrev(_ode_log_rate, argnums=0))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    zero = jnp.zeros((n_reactions,), dtype=float)
    jacobian = kernel(zero, parameters, gas_pressures, guess_arg)
    return {label: jacobian[:, i] for i, label in enumerate(model.network.reaction_labels)}


def profile_sensitivity(
    model: MicrokineticModel,
    *,
    coverages_profile: jax.Array | Sequence[Sequence[float]],
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    target_reaction: str | None = None,
    parameter: str = "ln_prefactor",
) -> dict[str, jax.Array]:
    """Per-reaction parameter sensitivities along an axial coverage profile.

    Applies the rate-expression sensitivity to a precomputed spatial profile
    (e.g. a plug-flow reactor solve): the coverage profile is treated as fixed
    data — the local sensitivity of ``ln r_target`` at every axial point,
    without axial coupling through the reactor ODE.  ``jax.jacfwd`` over the
    delta vector is the batched equivalent of ``jax.vmap(jax.grad(...))``
    across the reactions.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    coverages_profile:
        Array of shape ``(n_points, n_adsorbates)`` — adsorbate coverages
        along the spatial axis.
    parameters, temperature, gas_partial_pressures, target_reaction, parameter:
        As in :func:`trajectory_sensitivity`.

    Returns
    -------
    dict[str, jax.Array]
        One ``(n_points,)`` sensitivity array per reaction label.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    states = jnp.asarray(coverages_profile, dtype=float)
    if states.ndim != 2 or states.shape[1] != model.n_adsorbates:
        raise ValueError(
            "coverages_profile must have shape (n_points, n_adsorbates) = "
            f"(*, {model.n_adsorbates}) for this model, got {states.shape}"
        )
    n_reactions = int(parameters.base_activation_energy.shape[0])
    n_points = int(states.shape[0])
    _, p_treedef = jax.tree_util.tree_flatten(parameters)
    cache_key = (
        "profile",
        identity_token(model),
        p_treedef,
        int(n_points),
        int(model.n_adsorbates),
        int(target_idx),
        str(parameter),
        float(temperature),
    )
    kernel = _SENSITIVITY_JIT_CACHE.get(cache_key)
    if kernel is None:
        get_model = weak_object_accessor(model)

        def log_rate(
            states_in: jax.Array,
            delta: jax.Array,
            params: ThermoKineticParameters,
            pressures: jax.Array,
        ) -> jax.Array:
            mdl = get_model()
            perturbed = _perturb_reaction_parameter(
                params,
                delta,
                parameter=parameter,
                temperature=temperature,
            )
            rates = jax.vmap(
                lambda state: mdl.net_rates_array(
                    state,
                    parameters=perturbed,
                    temperature=temperature,
                    gas_partial_pressures=pressures,
                )[target_idx]
            )(states_in)
            return jnp.log(jnp.abs(rates) + 1.0e-300)

        kernel = jax.jit(jax.jacfwd(log_rate, argnums=1))
        _SENSITIVITY_JIT_CACHE.set(cache_key, kernel, tracked_objects=(model,))

    zero = jnp.zeros((n_reactions,), dtype=float)
    jacobian = kernel(states, zero, parameters, gas_pressures)
    return {label: jacobian[:, i] for i, label in enumerate(model.network.reaction_labels)}
