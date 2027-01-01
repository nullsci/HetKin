#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Forward-mode implicit residual-vector sensitivities (least squares).

For a parameter vector ``p`` the steady-state surface ``theta(p)`` solves
``F(theta(p); p) = 0``.  A residual vector ``r(theta(p), p)`` (e.g. the
standardized measurement residuals ``(y(theta(p)) - y_obs) / sigma`` of a
Gaussian least-squares fit) has the forward-mode implicit Jacobian

    dr/dp = dr/dtheta * dtheta/dp + dr/dp|_theta,
    dtheta/dp = -J_theta^{-1} dF/dp.

The package evaluates the state sensitivity in logarithmic vacancy
coordinates (``z_i = ln(theta_i / theta_*)``): ``dz/dp = -J_z^{-1} dF/dp``
with the equilibrated linear solve and the analytic vacancy, then chains
through the observation/residual map.  The result is the ``N_res x N_p``
Jacobian used by Gauss-Newton least-squares fits (``scipy.optimize.least_squares``)
without differentiating through the iterative steady-state solver.

Unlike :meth:`InferenceProblem.log_likelihood_gradient` (one reverse-mode
adjoint per scalar objective) this is the full forward sensitivity: it costs
one linear solve with ``N_p`` right-hand sides and is the natural input for
least-squares / Fisher-information diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .problem import InferenceProblem

__all__ = ["implicit_residual_jacobian"]


def implicit_residual_jacobian(
    problem: InferenceProblem,
    vector: ArrayLike,
    *,
    residual_fn: Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array] | None = None,
) -> np.ndarray:
    """Forward-mode implicit Jacobian of a residual vector w.r.t. the parameters.

    Parameters
    ----------
    problem:
        An :class:`~hetkin.inference.InferenceProblem`; its model, protocol,
        observation operator, data, noise and parameter slots define the
        steady state and the default residual vector.
    vector:
        Parameter vector (same ordering as ``problem.parameter_slots``).
    residual_fn:
        Optional residual-vector callable
        ``residual_fn(theta_ads, theta_vacant, prediction, parameters) -> r``.
        ``theta_vacant`` is the per-adsorbate aligned exact vacancy and
        ``prediction`` the observation model output.  The default is the
        standardized Gaussian measurement residual
        ``(prediction - data) / noise``.  Use this hook for, e.g.,
        ``arcsinh`` rate residuals or coverage residuals.

    Returns
    -------
    np.ndarray
        ``dr/dp`` with shape ``(N_res, N_p)`` (float64).  For the default
        residual, ``N_res`` is the number of observables.  The Jacobian is
        evaluated at the steady state solved for ``vector``; it does not
        differentiate through the iterative solver (implicit function
        theorem).
    """

    from hetkin.core.linear_solve import solve_ift_linear
    from hetkin.meanfield._log_ratio_solver import (
        equilibrated_linear_solve,
        residual_z_of_core,
        z_to_coverages,
    )
    from hetkin.meanfield._steady_solvers import (
        _log_ratio_rate_terms_fn,
        _log_ratio_site_groups,
    )

    v = jnp.asarray(vector, dtype=float)
    model = problem.model
    temperature = float(problem.protocol.temperature_k)
    gas_pressures = problem._gas_pressures()
    n_params = int(v.shape[0])

    observed = problem._observed_vector()
    noise = problem._noise_vector()

    if residual_fn is None:

        def _default_residual(
            theta_ads: jax.Array,
            theta_vacant: jax.Array,
            prediction: jax.Array,
            parameters: object,
        ) -> jax.Array:
            del theta_ads, theta_vacant, parameters
            return (prediction - observed) / noise

        residual_fn = _default_residual

    theta_ss, vac_ss, z_ss, active_mask = problem._solve_steady_state_root(v)

    use_log_ratio = bool(
        z_ss is not None
        and active_mask is not None
        and model.n_adsorbates > 0
        and not getattr(model, "_closed_site_conservation", False)
    )

    if use_log_ratio:
        active = jnp.asarray(active_mask, dtype=bool)
        from hetkin.meanfield._log_ratio_solver import _Z_CLIP

        active_diff = active & (jnp.abs(z_ss) < _Z_CLIP)
        group_ids, n_groups = _log_ratio_site_groups(model)
        group_ids_j = jnp.asarray(group_ids, dtype=jnp.int32)
        closed = bool(model._closed_site_conservation)
        rate_terms = _log_ratio_rate_terms_fn(model)
        residual_z = residual_z_of_core(rate_terms, group_ids_j, n_groups, closed=closed)

        def _state(z_value: jax.Array) -> tuple[jax.Array, jax.Array]:
            return z_to_coverages(z_value, active, group_ids_j, n_groups, closed=closed)

        def _residual_of_z(z_value: jax.Array, params_vec: jax.Array) -> jax.Array:
            params_v = problem._protocol_parameters(params_vec)
            theta_v, vac_v = _state(z_value)
            prediction = problem._observe(theta_v, params_v, theta_vacant=vac_v)
            return jnp.atleast_1d(
                jnp.asarray(residual_fn(theta_v, vac_v, prediction, params_v), dtype=float)
            )

        jac_z = jax.jacfwd(
            lambda z_value: residual_z(
                z_value,
                temperature,
                gas_pressures,
                model._resolve_kinetic_parameters(problem._protocol_parameters(v), temperature),
                active,
            )
        )(z_ss)
        # dF/dp only (the residual map's direct parameter dependence is added below).
        dF_dp = jax.jacfwd(
            lambda param_vec: residual_z(
                z_ss,
                temperature,
                gas_pressures,
                model._resolve_kinetic_parameters(
                    problem._protocol_parameters(param_vec), temperature
                ),
                active,
            )
        )(v)
        dz_dv, _cond = equilibrated_linear_solve(jac_z, -dF_dp, active_diff)
        dr_dz = jax.jacfwd(lambda z_value: _residual_of_z(z_value, v))(z_ss)
        dr_dv = jax.jacfwd(lambda param_vec: _residual_of_z(z_ss, param_vec))(v)
        jacobian = dr_dz @ dz_dv + dr_dv
        return np.asarray(jacobian, dtype=float).reshape((-1, n_params))

    # Coverage-coordinate IFT fallback (closed-site-conservation models or
    # models whose solver status carries no log-ratio state).
    def _residual_of_theta(theta: jax.Array, params_vec: jax.Array) -> jax.Array:
        params_v = problem._protocol_parameters(params_vec)
        prediction = problem._observe(theta, params_v, theta_vacant=vac_ss)
        return jnp.atleast_1d(
            jnp.asarray(residual_fn(theta, vac_ss, prediction, params_v), dtype=float)
        )

    def _residual_at_state(theta: jax.Array, params_vec: jax.Array) -> jax.Array:
        rp_v = model._resolve_kinetic_parameters(
            problem._protocol_parameters(params_vec), temperature
        )
        return model.surface_source_terms(
            theta,
            parameters=rp_v,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=vac_ss,
        )

    if model.n_adsorbates == 0:
        dr_dv = jax.jacfwd(lambda param_vec: _residual_of_theta(theta_ss, param_vec))(v)
        return np.asarray(dr_dv, dtype=float).reshape((-1, n_params))

    jac_theta = jax.jacfwd(lambda theta: _residual_at_state(theta, v))(theta_ss)
    dF_dp = jax.jacfwd(lambda param_vec: _residual_at_state(theta_ss, param_vec))(v)
    dtheta_dv = -solve_ift_linear(jac_theta, dF_dp)
    dr_dtheta = jax.jacfwd(lambda theta: _residual_of_theta(theta, v))(theta_ss)
    dr_dv = jax.jacfwd(lambda param_vec: _residual_of_theta(theta_ss, param_vec))(v)
    jacobian = dr_dtheta @ dtheta_dv + dr_dv
    return np.asarray(jacobian, dtype=float).reshape((-1, n_params))
