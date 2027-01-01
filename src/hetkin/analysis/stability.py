#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Site-conserving kinetic stability of mean-field steady states.

The linearisation admits only perturbations that conserve surface sites.  With ``u_j = ln theta_j`` for the adsorbates, ``u_* = ln theta_*``
for the (family) vacancy and ``F_i`` the surface production of adsorbate
``i``, the reduced kinetic Jacobian is

    H_ij = theta_j^{-1} dF_i/du_j - theta_*^{-1} dF_i/du_*,

which is the coverage-space Jacobian ``dF_i/dtheta_j - dF_i/dtheta_*``
restricted to the site-conserving manifold (``theta_*`` eliminated through
``theta_* = 1 - sum_j theta_j``).  A negative leading real part
``alpha = max Re lambda`` implies local asymptotic stability; ``alpha > 0``
identifies at least one growing mode.

The matrix is assembled in logarithmic coordinates, so trace coverages and
near-saturated vacancies keep their relative precision and the derivative
never forms the cancelling difference ``1 - theta_i``.  For multi-family
mechanisms each family has its own vacancy and the second term uses the
vacancy of the adsorbate's family,

    H_ij = theta_j^{-1} dF_i/du_j - theta_{*,g(j)}^{-1} dF_i/du_{*,g(j)}.

The definitions are the ones used by the archived Pt analysis
(``pt_spectra.py`` / ``pt_dynamics.py``): coverage derivatives are evaluated
by the package's own rate machinery (``surface_source_terms``), and the 70-digit
control in that script computes the same coverage-coordinate Jacobian
``A_ij/theta_j - A_i*/theta_*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ThermoKineticParameters
from hetkin.meanfield._spectrum import stability_spectrum

from .sensitivity import (
    _resolve_gas_pressures,
    _resolve_runtime_parameters,
    _resolve_temperature,
)

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel

__all__ = [
    "KineticStabilityResult",
    "kinetic_stability_analysis",
    "kinetic_stability_eigenvalues",
    "kinetic_stability_matrix",
    "leading_stability_rate",
]


@dataclass(frozen=True, slots=True)
class KineticStabilityResult:
    """Site-conserving kinetic linearisation of one surface state.

    Attributes
    ----------
    eigenvalues:
        Complex eigenvalues of ``H`` sorted by descending real part
        (``np.ndarray``, shape ``(n_active,)``).
    alpha:
        ``max Re(lambda)``, the leading stability rate in ``s^-1``.
    jacobian:
        The reduced Jacobian ``H`` (real ``np.ndarray``).
    theta_ads:
        Adsorbate coverages of the analysed state (active species only in
        the rows of ``H``; the full vector is kept here).
    vacant_coverages:
        Vacancy of each site family (one entry per family).
    active_mask:
        Boolean mask of the adsorbate species included in ``H``.
    alpha_binary64:
        Unrefined leading real part from the binary64 eigensolver.
    screen_threshold:
        Screening scale including balancing and, when needed, modal residuals.
    precision_dps:
        Final decimal working precision, or ``None`` for the binary64 path.
    stable:
        ``True`` when ``alpha < 0``.
    """

    eigenvalues: np.ndarray
    alpha: float
    jacobian: np.ndarray
    theta_ads: np.ndarray
    vacant_coverages: np.ndarray
    active_mask: np.ndarray
    alpha_binary64: float | None = None
    screen_threshold: float | None = None
    precision_dps: int | None = None

    @property
    def stable(self) -> bool:
        return bool(self.alpha < 0.0)


def _resolve_state(
    model: MicrokineticModel,
    theta: jax.Array | Sequence[float] | Mapping[str, float] | None,
    *,
    parameters: ThermoKineticParameters | None,
    temperature: float | None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None,
    log_ratios: jax.Array | Sequence[float] | None,
    active_mask: jax.Array | None,
    theta_vacant: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, float, ThermoKineticParameters]:
    """Return ``(theta_ads, vacant_per_group, active, group_ids, temperature, parameters)``."""

    resolved_temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    resolved_parameters = _resolve_runtime_parameters(
        model, parameters, temperature=resolved_temperature
    )

    if model.n_adsorbates == 0:
        empty = jnp.zeros((0,), dtype=float)
        return (
            empty,
            empty,
            jnp.zeros((0,), dtype=bool),
            empty.astype(jnp.int32),
            resolved_temperature,
            resolved_parameters,
        )

    if theta is None and log_ratios is None:
        theta_solved, status = model.solve_steady_state_coverages_with_status(
            parameters=resolved_parameters,
            temperature=resolved_temperature,
            gas_partial_pressures=gas_pressures,
        )
        z_status = getattr(status, "log_ratios", None)
        vac_status = getattr(status, "vacant_coverages", None)
        active_status = getattr(status, "active_mask", None)
        if z_status is not None and vac_status is not None:
            log_ratios = z_status
            if active_mask is None:
                active_mask = active_status
            theta = theta_solved

    group_ids_np = np.asarray(model._adsorbate_group_ids_tuple, dtype=np.int32)
    n_groups = max(len(model._site_group_site_indices), 1)

    if log_ratios is not None and not bool(model._closed_site_conservation):
        from hetkin.meanfield._log_ratio_solver import z_to_coverages

        z = jnp.asarray(log_ratios, dtype=float)
        if active_mask is None:
            from hetkin.meanfield._steady_solvers import _log_ratio_active_fn

            active_mask = _log_ratio_active_fn(model)(gas_pressures)
        active = jnp.asarray(active_mask, dtype=bool)
        theta_ads, per_ads_vac = z_to_coverages(
            z, active, jnp.asarray(group_ids_np), n_groups, closed=False
        )
        vacant = jnp.stack(
            [
                jnp.max(jnp.where(jnp.asarray(group_ids_np) == g, per_ads_vac, 0.0))
                for g in range(n_groups)
            ]
        )
        return (
            theta_ads,
            vacant,
            active,
            jnp.asarray(group_ids_np),
            resolved_temperature,
            resolved_parameters,
        )

    theta_ads = model._project_adsorbates(model._coerce_adsorbate_coverages(theta))
    full = model.full_coverages(theta_ads, theta_vacant=theta_vacant)
    site_indices = tuple(int(i) for i in model._site_group_site_indices)
    if site_indices:
        vacant = jnp.stack([full[i] for i in site_indices])
    else:
        vacant = jnp.zeros((max(n_groups, 1),), dtype=float)
    if active_mask is None:
        active = jnp.asarray(theta_ads, dtype=float) > 0.0
    else:
        active = jnp.asarray(active_mask, dtype=bool)
    return (
        theta_ads,
        vacant,
        active,
        jnp.asarray(group_ids_np),
        resolved_temperature,
        resolved_parameters,
    )


def kinetic_stability_matrix(
    model: MicrokineticModel,
    theta: jax.Array | Sequence[float] | Mapping[str, float] | None = None,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    log_ratios: jax.Array | Sequence[float] | None = None,
    active_mask: jax.Array | None = None,
    theta_vacant: jax.Array | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(H, theta_ads, vacant_coverages)`` for a surface state.

    ``H`` is the site-conserving kinetic Jacobian
    ``theta_j^{-1} dF_i/du_j - theta_{*,g(j)}^{-1} dF_i/du_{*,g(j)}`` in the
    logarithmic coverage/vacancy coordinates ``u_j = ln theta_j`` and
    ``u_* = ln theta_*``.  Only adsorbates in ``active_mask`` enter (the
    default mask is the chemical-reachability mask when ``log_ratios`` is
    supplied, otherwise the strictly positive coverages).

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    theta:
        Adsorbate coverages of the state.  ``None`` solves the steady state
        (using the subsequent ``parameters``/``temperature``/``feed``) and
        analyses the returned root.  Prefer passing ``log_ratios`` (or the
        solver's ``vacant_coverages`` alongside ``theta``) for near-saturated
        states: the coverage-only vacancy ``1 - sum(theta)`` loses relative
        precision there.
    parameters, temperature, gas_partial_pressures:
        Optional runtime overrides, resolved like the sensitivity routines.
    log_ratios:
        Log-ratio coordinates ``z_i = ln(theta_i/theta_*)`` of the state; when
        given, the analytic (subtraction-free) map is used for coverages and
        vacancy.
    active_mask:
        Admissible adsorbate species; defaults to the reachability mask for
        log-ratio input and ``theta > 0`` for coverage input.
    theta_vacant:
        Optional exact vacancy (scalar, per-family or per-adsorbate aligned),
        forwarded to :meth:`MicrokineticModel.full_coverages`.
    """

    (
        theta_ads,
        vacant,
        active,
        group_ids,
        resolved_temperature,
        resolved_parameters,
    ) = _resolve_state(
        model,
        theta,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        log_ratios=log_ratios,
        active_mask=active_mask,
        theta_vacant=theta_vacant,
    )
    n_ads = int(model.n_adsorbates)
    active_np = np.asarray(active, dtype=bool)
    active_idx = np.flatnonzero(active_np)
    n_active = int(active_idx.size)
    if n_active == 0:
        return (
            np.zeros((0, 0)),
            np.asarray(theta_ads, dtype=float),
            np.asarray(vacant, dtype=float),
        )

    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    theta_np = np.asarray(theta_ads, dtype=float)

    if bool(model._closed_site_conservation):
        # No explicit vacancy species: the conserved sum(theta) == 1 leaves
        # n_active - 1 independent coordinates; use the last active species as
        # the dependent reference (theta_ref = 1 - sum of the others).
        reference = int(active_idx[-1])
        independent = active_idx[:-1]
        if independent.size == 0:
            return np.zeros((0, 0)), theta_np, np.asarray(vacant, dtype=float)

        def _residual_closed(u_ind: jax.Array) -> jax.Array:
            theta = jnp.zeros((n_ads,), dtype=float)
            theta = theta.at[jnp.asarray(independent)].set(jnp.exp(u_ind))
            theta = theta.at[reference].set(jnp.maximum(1.0 - jnp.sum(jnp.exp(u_ind)), 1.0e-300))
            return model.surface_source_terms(
                theta,
                parameters=resolved_parameters,
                temperature=resolved_temperature,
                gas_partial_pressures=gas_pressures,
            )[jnp.asarray(active_idx)]

        u0 = jnp.log(jnp.maximum(jnp.asarray(theta_np[independent]), 1.0e-300))
        jac_u = jax.jacfwd(_residual_closed)(u0)
        theta_ind = jnp.exp(u0)
        jac_theta = jac_u / theta_ind[None, :]
        h = jac_theta[:, :-1] - jac_theta[:, -1:]
        return np.asarray(h, dtype=float), theta_np, np.asarray(vacant, dtype=float)

    group_ids_np = np.asarray(group_ids, dtype=np.int32)
    n_groups = int(np.max(group_ids_np)) + 1 if group_ids_np.size else 1
    active_groups = np.asarray(group_ids_np[active_idx], dtype=np.int32)
    vac_np = np.asarray(vacant, dtype=float)
    if vac_np.shape[0] < n_groups:
        vac_np = np.resize(vac_np, n_groups)
    theta_active = np.maximum(theta_np[active_idx], 1.0e-300)

    active_jnp = jnp.asarray(active_idx)
    theta_active_j = jnp.asarray(theta_active)
    active_groups_j = jnp.asarray(active_groups)
    n_vac = int(n_groups)

    def _residual_u(u: jax.Array) -> jax.Array:
        theta = jnp.zeros((n_ads,), dtype=float)
        theta = theta.at[active_jnp].set(jnp.exp(u[:n_active]))
        vac = jnp.exp(u[n_active : n_active + n_vac])
        theta_vacant_vec = vac[active_groups_j]
        return model.surface_source_terms(
            theta,
            parameters=resolved_parameters,
            temperature=resolved_temperature,
            gas_partial_pressures=gas_pressures,
            theta_vacant=theta_vacant_vec,
        )[active_jnp]

    u0 = jnp.concatenate(
        [jnp.log(theta_active_j), jnp.log(jnp.maximum(jnp.asarray(vac_np), 1.0e-300))]
    )
    jac_u = jax.jacfwd(_residual_u)(u0)
    jac_theta = jac_u[:, :n_active] / theta_active_j[None, :]
    jac_vac = (
        jac_u[:, n_active : n_active + n_vac] / jnp.maximum(jnp.asarray(vac_np), 1.0e-300)[None, :]
    )
    h = jac_theta - jac_vac[:, active_groups_j]
    return np.asarray(h, dtype=float), theta_np, vac_np


def kinetic_stability_eigenvalues(
    model: MicrokineticModel,
    theta: jax.Array | Sequence[float] | Mapping[str, float] | None = None,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    log_ratios: jax.Array | Sequence[float] | None = None,
    active_mask: jax.Array | None = None,
    theta_vacant: jax.Array | None = None,
    precision: Literal["auto", "high"] = "auto",
) -> np.ndarray:
    """Eigenvalues of the site-conserving kinetic Jacobian ``H``.

    ``H_ij = theta_j^{-1} dF_i/du_j - theta_*^{-1} dF_i/du_*`` with
    ``u_j = ln theta_j`` and ``u_* = ln theta_*`` (per-family vacancy for
    multi-family mechanisms).  The eigenvalues are returned as a complex
    ``np.ndarray`` sorted by descending real part, so ``eigenvalues[0]`` is the
    leading mode.  ``alpha = max Re lambda`` is available directly from
    :func:`leading_stability_rate`.

    Pass ``theta`` (with an exact ``theta_vacant``/``log_ratios`` for
    near-saturated states), or pass ``log_ratios`` alone, or leave both
    ``None`` to solve the steady state first.  See
    :func:`kinetic_stability_matrix` for the shared keyword arguments.

    In auto mode, a leading real part within
    ``8 n eps64 max(||H||_inf, cond_inf(T) ||B||_inf)`` of zero triggers a
    high-precision eigensolve of the same matrix. Here ``B = T^-1 H T``
    is the LAPACK-balanced matrix (permutation and diagonal scaling).
    Otherwise auto checks the eigenvector basis and modal residual to
    screen nonnormal systems. Neither screen is a rigorous certificate.
    Use ``precision="high"``
    to force the check. The leading real part must agree to relative
    tolerance 1e-10 at two working precisions (65, 90, then 130 decimal
    digits if needed), or a FloatingPointError is raised. The input
    Jacobian and returned eigenvalues retain their original precision.
    """

    h, _theta, _vac = kinetic_stability_matrix(
        model,
        theta,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        log_ratios=log_ratios,
        active_mask=active_mask,
        theta_vacant=theta_vacant,
    )
    return stability_spectrum(h, precision=precision).eigenvalues


def leading_stability_rate(
    model: MicrokineticModel,
    theta: jax.Array | Sequence[float] | Mapping[str, float] | None = None,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    log_ratios: jax.Array | Sequence[float] | None = None,
    active_mask: jax.Array | None = None,
    theta_vacant: jax.Array | None = None,
    precision: Literal["auto", "high"] = "auto",
) -> float:
    """Leading stability rate ``alpha = max Re lambda`` of the surface state.

    Negative values imply local asymptotic stability on the site-conserving
    manifold; a positive value identifies a growing mode.  Units are the
    model's rate units (``s^-1`` for the mean-field surface balances).
    See :func:`kinetic_stability_eigenvalues` for precision screening.
    """

    eigenvalues = kinetic_stability_eigenvalues(
        model,
        theta,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        log_ratios=log_ratios,
        active_mask=active_mask,
        theta_vacant=theta_vacant,
        precision=precision,
    )
    if eigenvalues.size == 0:
        return float("-inf")
    return float(np.max(np.real(eigenvalues)))


def kinetic_stability_analysis(
    model: MicrokineticModel,
    theta: jax.Array | Sequence[float] | Mapping[str, float] | None = None,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    log_ratios: jax.Array | Sequence[float] | None = None,
    active_mask: jax.Array | None = None,
    theta_vacant: jax.Array | None = None,
    precision: Literal["auto", "high"] = "auto",
) -> KineticStabilityResult:
    """Full stability diagnostic: eigenvalues, ``alpha``, ``H`` and the state.

    Convenience wrapper around :func:`kinetic_stability_matrix` and
    :func:`kinetic_stability_eigenvalues` that resolves the state once.
    """

    h, theta_ads, vacant = kinetic_stability_matrix(
        model,
        theta,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
        log_ratios=log_ratios,
        active_mask=active_mask,
        theta_vacant=theta_vacant,
    )
    spectrum = stability_spectrum(h, precision=precision)
    theta_np = np.asarray(theta_ads, dtype=float)
    if theta is not None and active_mask is None and log_ratios is None:
        active = theta_np > 0.0
    elif active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
    else:
        from hetkin.meanfield._steady_solvers import _log_ratio_active_fn

        active = np.asarray(
            _log_ratio_active_fn(model)(_resolve_gas_pressures(model, gas_partial_pressures)),
            dtype=bool,
        )
    return KineticStabilityResult(
        eigenvalues=spectrum.eigenvalues,
        alpha=spectrum.alpha,
        alpha_binary64=spectrum.alpha_binary64,
        screen_threshold=spectrum.screen_threshold,
        precision_dps=spectrum.precision_dps,
        jacobian=h,
        theta_ads=theta_np,
        vacant_coverages=np.asarray(vacant, dtype=float),
        active_mask=active,
    )
