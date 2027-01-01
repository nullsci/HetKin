#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Adjoint residual projection in logarithmic vacancy coordinates (Eq. 8).

For a displaced surface state the warm-started finite difference of a scalar
observable ``L`` is biased by incomplete relaxation.  At the displaced state
``z = (z_i)`` with ``z_i = ln(theta_i / theta_*)`` the local balance residual
``F(z)`` and the local gradient ``g = dL/dz`` define the signed residual
projection (Eq. 8)::

    J = dF/dz,      J^T lambda = g,      R = lambda^T F.

``R`` is the first-order amount by which ``L`` would still change if the
displaced surface relaxed: for one undamped Newton step
``z_new = z - J^{-1} F``, ``L(z) - L(z_new) = R + O(||F||^2)``.  Subtracting
the central difference of ``R`` from the raw central difference gives the
adjoint-corrected finite difference used throughout the Pt and WGS analyses::

    g_corrected = (L_+ - L_-)/(2h) - (R_+ - R_-)/(2h).

Everything is evaluated in the logarithmic vacancy coordinates of the
steady-state solver.  The map ``z -> (theta_ads, theta_*)`` is the analytic,
subtraction-free softmax map :func:`hetkin.meanfield._log_ratio_solver.z_to_coverages`
whose ``custom_jvp`` rule (Eq. 3) uses the exact complementary sum
``theta_{*,g} + sum_{k != i} theta_k`` instead of ``1 - theta_i``; the
Jacobian ``J`` is therefore exact and cancellation-free down to trace
vacancies.  This is *not* the coverage-coordinate helper that reconstructs the
vacancy as ``1 - sum(theta)``: near saturation that reconstruction quantises
the vacancy and biases the projection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters

from .sensitivity import (
    _resolve_gas_pressures,
    _resolve_runtime_parameters,
    _resolve_temperature,
)

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel

__all__ = [
    "AdjointCorrectedFD",
    "DisplacedResidualProjection",
    "adjoint_corrected_fd",
    "project_displaced_residual",
]


@dataclass(frozen=True, slots=True)
class DisplacedResidualProjection:
    """Signed residual projection ``R = lambda^T F`` at one displaced state.

    Attributes
    ----------
    projection:
        ``R``, the signed first-order relaxation correction (Eq. 8); the same
        value is returned by ``float(result)``.
    residual_norm:
        Euclidean norm of the surface balance ``F`` (active rows).
    adjoint_residual:
        Relative residual of the transposed system ``J^T lambda = g``.
    newton_step_norm:
        Infinity norm of the scaled undamped Newton step ``J^{-1} F`` at the
        displaced state (the dual-stopping quantity of the steady-state
        solver; small values mean the state is nearly relaxed and ``R`` is
        small).
    log_ratios, theta_ads, vacant_coverages, active_mask:
        The state at which the projection was evaluated (analytic log-ratio
        coordinates, coverages, per-adsorbate aligned vacancy and mask).
    """

    projection: float
    residual_norm: float
    adjoint_residual: float
    newton_step_norm: float
    log_ratios: np.ndarray
    theta_ads: np.ndarray
    vacant_coverages: np.ndarray
    active_mask: np.ndarray

    def __float__(self) -> float:
        return float(self.projection)


@dataclass(frozen=True, slots=True)
class AdjointCorrectedFD:
    """Result of an adjoint-corrected central finite difference (Eq. 8)."""

    raw: float
    defect: float
    corrected: float

    def as_dict(self) -> dict[str, float]:
        return {"raw": self.raw, "defect": self.defect, "corrected": self.corrected}


def _resolve_observable(
    model: MicrokineticModel,
    observable: Callable[[jax.Array, jax.Array], jax.Array] | None,
    target_reaction: str | None,
    *,
    parameters: ThermoKineticParameters,
    temperature: float,
    gas_pressures: jax.Array,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    if observable is not None:
        return observable
    if target_reaction is None:
        raise ValueError(
            "project_displaced_residual needs either an `observable` callable or a "
            "`target_reaction` label (the default observable is ln|r_target|)"
        )
    labels = list(model.network.reaction_labels)
    if target_reaction not in labels:
        raise ValueError(
            f"target_reaction={target_reaction!r} not in network.reaction_labels={labels!r}"
        )
    target_index = labels.index(target_reaction)

    def _log_rate(theta_ads: jax.Array, theta_vacant: jax.Array) -> jax.Array:
        rates = model.net_rates_array(
            theta_ads,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=theta_vacant,
        )
        return jnp.log(jnp.abs(rates[target_index]) + 1.0e-300)

    return _log_rate


def project_displaced_residual(
    model: MicrokineticModel,
    *,
    log_ratios: jax.Array | Sequence[float],
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    observable: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    target_reaction: str | None = None,
    active_mask: jax.Array | None = None,
) -> DisplacedResidualProjection:
    """Signed residual projection ``R = lambda^T F`` at a displaced state (Eq. 8).

    The state is given by its logarithmic vacancy coordinates
    ``z_i = ln(theta_i / theta_*)``.  Coverages and the analytic vacancy are
    obtained from the subtraction-free map
    :func:`~hetkin.meanfield._log_ratio_solver.z_to_coverages` (custom JVP,
    Eq. 3), the surface balance ``F`` from :meth:`MicrokineticModel.surface_source_terms`
    evaluated with that exact vacancy, and the transposed adjoint system is
    solved with the package's equilibrated linear solve:

    .. math::

        J = \\partial F/\\partial z,\\qquad J^T \\lambda = \\partial L/\\partial z,
        \\qquad R = \\lambda^T F.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    log_ratios:
        ``z_i = ln(theta_i/theta_*)`` of the *displaced* state.  This is the
        ``status.log_ratios`` / ``status.z`` returned by the steady-state
        solver for that displacement (do not pass the base root).
    parameters, temperature, gas_partial_pressures:
        Runtime parameters / conditions of the displaced state.  ``parameters``
        must be the perturbed parameter object used for the displaced solve
        (the projection differentiates the *state* observable at fixed
        parameters; parameter derivatives enter only through the finite
        difference of ``R``).
    observable:
        Scalar observable ``L(theta_ads, theta_vacant)``.  The second argument
        is the per-adsorbate aligned exact vacancy so rate or coverage
        observables keep full precision.  For a Pt likelihood close over the
        problem, e.g.
        ``lambda th, tv: problem._log_likelihood_from_prediction(problem._observe(th, params, theta_vacant=tv))``.
    target_reaction:
        Convenience alternative to ``observable``: use ``ln|r_target|`` of the
        named net reaction (the WGS/Pt DRC convention).
    active_mask:
        Chemical-reachability mask; defaults to the mask the steady-state
        solver would use at this feed (unreachable species are excluded from
        the projection).

    Returns
    -------
    DisplacedResidualProjection
        ``R`` plus the residual/adjoint/Newton-step diagnostics and the state
        (``float(result)`` is the scalar projection).
    """

    if model.n_adsorbates == 0:
        raise ValueError("project_displaced_residual requires at least one adsorbate")

    from hetkin.meanfield._log_ratio_solver import (
        _Z_CLIP,
        equilibrated_linear_solve,
        z_to_coverages,
    )
    from hetkin.meanfield._steady_solvers import (
        _log_ratio_active_fn,
        _log_ratio_site_groups,
    )

    resolved_temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    resolved_parameters = _resolve_runtime_parameters(
        model, parameters, temperature=resolved_temperature
    )
    group_ids, n_groups = _log_ratio_site_groups(model)
    group_ids_j = jnp.asarray(group_ids, dtype=jnp.int32)
    closed = bool(model._closed_site_conservation)

    if active_mask is None:
        active = jnp.asarray(_log_ratio_active_fn(model)(gas_pressures), dtype=bool)
    else:
        active = jnp.asarray(active_mask, dtype=bool)

    z = jnp.asarray(log_ratios, dtype=float)
    if z.shape != (model.n_adsorbates,):
        raise ValueError(
            f"log_ratios must have shape ({model.n_adsorbates},), got {tuple(z.shape)}"
        )

    observable_fn = _resolve_observable(
        model,
        observable,
        target_reaction,
        parameters=resolved_parameters,
        temperature=resolved_temperature,
        gas_pressures=gas_pressures,
    )

    def _state(z_value: jax.Array) -> tuple[jax.Array, jax.Array]:
        return z_to_coverages(z_value, active, group_ids_j, n_groups, closed=closed)

    def residual_z(z_value: jax.Array) -> jax.Array:
        theta_ads, theta_vac = _state(z_value)
        return model.surface_source_terms(
            theta_ads,
            parameters=resolved_parameters,
            temperature=resolved_temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=theta_vac,
        )

    def observable_z(z_value: jax.Array) -> jax.Array:
        theta_ads, theta_vac = _state(z_value)
        value = observable_fn(theta_ads, theta_vac)
        return jnp.asarray(value, dtype=float)

    flux = residual_z(z)
    jacobian = jax.jacfwd(residual_z)(z)
    grad_z = jax.grad(observable_z)(z)

    # States pinned at the z clip use a zero JVP tangent (the map is
    # constant there); treat them like unreachable rows in the linear solve.
    solve_mask = active & (jnp.abs(z) < _Z_CLIP)
    lam, _cond = equilibrated_linear_solve(jacobian.T, grad_z, solve_mask)

    flux_active = jnp.where(active, flux, 0.0)
    projection = jnp.sum(jnp.where(active, lam * flux, 0.0))
    residual_norm = jnp.linalg.norm(flux_active)

    adjoint_rhs = jacobian.T @ lam
    diff = jnp.where(solve_mask, adjoint_rhs - grad_z, 0.0)
    grad_scale = jnp.maximum(1.0, jnp.linalg.norm(jnp.where(solve_mask, grad_z, 0.0)))
    adjoint_residual = jnp.linalg.norm(diff) / grad_scale

    newton_step, _cond_step = equilibrated_linear_solve(jacobian, -flux, active)
    step_finite = jnp.all(jnp.isfinite(newton_step))
    newton_step = jnp.where(step_finite, newton_step, 0.0)
    newton_step_norm = jnp.where(step_finite, jnp.max(jnp.abs(newton_step)), jnp.inf)

    theta_ads, theta_vac = _state(z)
    return DisplacedResidualProjection(
        projection=float(projection),
        residual_norm=float(residual_norm),
        adjoint_residual=float(adjoint_residual),
        newton_step_norm=float(newton_step_norm),
        log_ratios=np.asarray(z, dtype=float),
        theta_ads=np.asarray(theta_ads, dtype=float),
        vacant_coverages=np.asarray(theta_vac, dtype=float),
        active_mask=np.asarray(active, dtype=bool),
    )


def adjoint_corrected_fd(
    plus_value: float,
    minus_value: float,
    plus_projection: float | DisplacedResidualProjection,
    minus_projection: float | DisplacedResidualProjection,
    *,
    step: float,
) -> AdjointCorrectedFD:
    """Adjoint-corrected central difference from a ``+h/-h`` displaced pair.

    Implements Eq. 8 at the level of the scalar observable::

        raw       = (L_+ - L_-) / (2h)
        defect    = (R_+ - R_-) / (2h)
        corrected = raw - defect

    ``plus_projection`` / ``minus_projection`` may be
    :class:`DisplacedResidualProjection` objects (their ``projection`` field is
    used) or plain floats.  ``step`` is the displacement ``h`` in the
    parameter whose derivative is being estimated.
    """

    h = float(step)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"step must be a positive finite number, got {step!r}")
    raw = (float(plus_value) - float(minus_value)) / (2.0 * h)
    defect = (float(plus_projection) - float(minus_projection)) / (2.0 * h)
    return AdjointCorrectedFD(raw=raw, defect=defect, corrected=raw - defect)
