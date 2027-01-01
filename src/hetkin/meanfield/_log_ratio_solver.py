#!/usr/bin/env python3
"""Log-ratio steady-state solver core (post-review mean-field engine).

This module is the clean-sheet steady-state kernel described in the review
design: every solve runs in *log-ratio coordinates* :math:`z_i =
ln(theta_i / theta_{*,g(i)})` with the vacant site of each site family as the
reference state, so the vacant coverage is available *analytically* along the
whole iteration and the catastrophic ``1 - sum(theta)`` cancellation that
quantised ``theta_*`` to multiples of ``ulp(1)`` never happens.

Building blocks (all pure jnp, jit/vmap-safe, no Python branching on traced
values):

* :func:`smooth_positive_part` -- the :math:`C^\\infty` replacement for the
  hard ``max(v, eps)`` vacancy floor of the public theta-space API.
* :func:`compute_reachable_adsorbates` -- static chemical-reachability
  propagation: species with no possible source stream (e.g. carbon-containing
  adsorbates under a carbon-free feed) are pinned to ``theta == 0`` exactly,
  which removes them from the acceptance test (a source-free species has
  ``|F_i| / S_i == 1`` at any positive coverage and can never satisfy it).
* :func:`z_to_coverages` -- analytic, subtraction-free map
  :math:`z \\mapsto (theta_{ads}, theta_*)`; accurate for vacancies down to
  ``~1e-300`` (``z`` is clipped to ``+-680``).
* :func:`equilibrated_linear_solve` -- row (gross-flux-like) / column
  equilibration followed by LU, switching to a truncated SVD only when the
  *equilibrated* condition number exceeds 1e11; rows/columns of chemically
  unreachable species become identity equations with zero right-hand side.
  No Tikhonov diagonal is ever added.
* :func:`make_log_ratio_core` -- the deterministic solve driver: adaptive
  implicit-Euler pseudo-transient continuation (PTC) in z space with an
  opportunistic damped Newton branch, a state-step acceptance rule
  (``||dtheta||_inf <= 0.2`` and ``||dz||_inf <= 3``) instead of residual
  monotonicity, a multi-start selection over structured cold-start
  candidates, and a 3-stage inverse-temperature homotopy
  (``alpha = 0.35, 0.70, 1.0``) fallback.  The main loop has a fixed budget
  of 180 iterations (+80 per homotopy stage); there is *no* wall-clock ODE
  fallback anywhere on this path, so the kernel is deterministic under
  ``jit`` and ``vmap``.  **Dual stopping** (``step_tolerance``): convergence
  requires both the flux-scaled residual test and the infinity norm of the
  scaled *undamped* log-ratio Newton step ``J_z dz = -F`` to lie at or below
  ``step_tolerance``; pass ``step_tolerance=None`` to restore the legacy
  flux-only stopping rule.
* :func:`make_differentiable_steady_state` -- the same solve exposed as a
  ``jax.custom_vjp`` implicit-function-theorem operator: the backward pass
  solves the adjoint equation ``J_z^T lambda = g`` with the *same*
  equilibrated linear solve and pulls the cotangent back through a VJP of
  the residual.  Differentiating through ``lax.while_loop`` is never done.

The acceptance criterion is the paper's flux-scaled residual, evaluated on
the analytic coordinates:

    ``rho = max_{i active} |F_i| / ((tol + C*eps_mach) * S_i + floor) <= 1``

with ``tol = 1e-10`` and ``C = 1e6`` for standard tolerances -- unchanged
from the reviewed contract -- while the status additionally carries a
stricter per-row rounding-floor diagnostic ``|F_i| / (64*K_i*eps_mach*S_i)``
(where ``K_i`` counts the one-way rate terms of row ``i``) for the
manuscript tables.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import os
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

#: ``exp`` argument clip: ``exp(680) ~ 3.3e295`` stays below the float64 max,
#: so ``theta_*`` remains representable down to ~1e-300 (and ``exp`` never
#: overflows for any finite ``z``).
_Z_CLIP = 680.0
#: Underflow guard used only where a denominator could be exactly zero
#: (``0/0``); it never relaxes any acceptance threshold.
_TINY = 1.0e-300
#: Smoothing scale of the public-API vacancy floor ``phi_delta``: for
#: ``v >= 1e-11`` the relative deviation ``(delta/v)**2`` is below 1e-18,
#: i.e. under machine epsilon, so existing theta-space call sites are
#: numerically unchanged.
_SMOOTH_DELTA = 1.0e-20
#: Switch from LU to truncated SVD when the *equilibrated* condition number
#: exceeds this value (true stoichiometric conservation null spaces only).
_SVD_COND_SWITCH = 1.0e11
#: Truncation threshold of the equilibrated SVD branch.
_SVD_RCOND = 1.0e-14
#: ``0/0`` guard of the acceptance test (float64 tiny; same constant as the
#: legacy ``_RHO_FLOOR``).
_RHO_FLOOR = float(np.finfo(np.float64).tiny)
#: float64 machine epsilon via numpy so the constant does not follow the
#: enabled-x64 flag.
_RHO_EPS_MACH = float(np.finfo(np.float64).eps)
#: Headroom of the acceptance denominator: ``C = 1e6`` for tolerances
#: ``>= 1e-12`` (paper contract), ``0`` below (sub-1e-12 polish pushes to the
#: machine floor).  Must stay identical to ``_steady_solvers._RHO_EPS_HEADROOM``.
_RHO_EPS_HEADROOM = 1.0e6
#: Strict per-row rounding-floor diagnostic: each one-way rate term carries a
#: relative float64 error of at most ``~|z|*eps/2 <= 30*eps``; ``64*K_i*eps``
#: upper-bounds the sum of ``K_i`` such terms per row.
_STRICT_DIAG_HEADROOM = 64.0

#: Linear-solve branch accounting (manuscript boundary numbers).  When the
#: env flag is set, every :func:`equilibrated_linear_solve` call records the
#: equilibrated condition number and whether the truncated SVD branch fired,
#: via ``jax.debug.callback`` (host-side counter, works eager/jit/vmap on
#: CPU; zero overhead when the flag is off).
_SVD_COUNTING = os.environ.get("HETKIN_LOGRATIO_COUNT_SVD", "0") == "1"
_SVD_COUNT_STATE: dict[str, float] = {
    "n_linear_solves": 0,
    "n_svd_branches": 0,
    "n_forward_solves": 0,
    "n_forward_svd_branches": 0,
    "n_adjoint_solves": 0,
    "n_adjoint_svd_branches": 0,
    "max_cond_svd_branch": 0.0,
    "max_cond_lu_branch": 0.0,
}


def _record_linear_solve(cond_eq: Any, used_svd: Any, phase_code: Any) -> None:
    cond_value = float(cond_eq)
    svd_fired = bool(used_svd)
    adjoint = float(phase_code) == 1.0
    _SVD_COUNT_STATE["n_linear_solves"] += 1
    if adjoint:
        _SVD_COUNT_STATE["n_adjoint_solves"] += 1
        if svd_fired:
            _SVD_COUNT_STATE["n_adjoint_svd_branches"] += 1
    else:
        _SVD_COUNT_STATE["n_forward_solves"] += 1
        if svd_fired:
            _SVD_COUNT_STATE["n_forward_svd_branches"] += 1
    if svd_fired:
        _SVD_COUNT_STATE["n_svd_branches"] += 1
        _SVD_COUNT_STATE["max_cond_svd_branch"] = max(
            _SVD_COUNT_STATE["max_cond_svd_branch"], cond_value
        )
    else:
        _SVD_COUNT_STATE["max_cond_lu_branch"] = max(
            _SVD_COUNT_STATE["max_cond_lu_branch"], min(cond_value, 1.0e308)
        )


def svd_count_state() -> dict[str, float]:
    """Snapshot of the linear-solve branch counters (see the env flag above)."""

    return dict(_SVD_COUNT_STATE)


def reset_svd_count_state() -> None:
    _SVD_COUNT_STATE.update({key: 0.0 for key in _SVD_COUNT_STATE})


#: Deterministic iteration budgets (no wall clock anywhere).
MAIN_MAX_ITERATIONS = 180
HOMOTOPY_STAGE_ITERATIONS = 80
#: Inverse-temperature homotopy stages (``T_eff = T / alpha``).
DEFAULT_HOMOTOPY_ALPHAS: tuple[float, ...] = (0.35, 0.70, 1.0)
#: PTC pseudo-time-step bounds.
_PTC_DT_MIN = 1.0e-20
_PTC_DT_MAX = 1.0e30
#: State-step acceptance rule of the adaptive implicit-Euler PTC.
_THETA_STEP_LIMIT = 0.2
_Z_STEP_LIMIT = 3.0
#: Opportunistic Newton branch: engaged when the worst relative flux
#: imbalance drops below this value; the raw step is capped and line-searched
#: against a merit function with the *current* flux scale frozen.
_NEWTON_ENGAGE_IMBALANCE = 0.5
_NEWTON_STEP_CAP = 8.0
_NEWTON_TRIAL_REJECT = 20.0
_NEWTON_ALPHAS: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)
#: Structured cold-start candidate values (see ``structured_z_candidates``).
_WEAK_COVERAGE_Z = -1.0
_CLEAN_SURFACE_Z = -6.0


def smooth_positive_part(
    v: jax.Array | float, delta: float = _SMOOTH_DELTA
) -> jax.Array:
    """Smooth strictly-positive part ``phi_delta(v) = (v + sqrt(v^2 + 4d^2)) / 2``.

    ``C^oo`` everywhere, ``phi' in (0, 1)``, never overflows for negative
    inputs, and agrees with ``v`` to a relative ``'(delta/v)**2'`` (below
    machine epsilon for ``v >= 1e-11``).  Replaces the hard
    ``max(1 - sum(theta), eps)`` vacancy floor of the public theta-space API.
    """

    v_arr = jnp.asarray(v, dtype=float)
    delta_arr = jnp.asarray(delta, dtype=float)
    return 0.5 * (v_arr + jnp.sqrt(v_arr * v_arr + 4.0 * delta_arr * delta_arr))


def compute_reachable_adsorbates(
    *,
    reactant_matrix: jax.Array,
    product_matrix: jax.Array,
    gas_available: jax.Array,
    gas_indices: np.ndarray,
    adsorbate_indices: np.ndarray,
    reversible_mask: jax.Array,
    n_ads: int,
) -> jax.Array:
    """Static chemical-reachability mask over the adsorbate rows.

    A species is *reachable* when some sequence of reactions can produce it
    from the vacancy-rich initial state: a reaction can fire forward when
    every gas reactant has a positive partial pressure and every adsorbate
    reactant is already reachable (site/vacancy reactants are always
    available), and analogously backward for reversible rows.  The least
    fixpoint is reached after at most ``n_ads`` propagation sweeps, written
    as a static Python loop of pure jnp set-algebra so the whole analysis
    compiles under ``jit``/``vmap`` with zero dynamic branching.

    Unreachable species have an identically zero source term: their only
    steady states are ``theta == 0``, and at any ``theta > 0`` the row
    imbalance ``|F_i| / S_i`` is exactly 1 (which the acceptance test can
    never accept).  The mask therefore pins them to zero analytically.
    """

    if n_ads == 0:
        return jnp.zeros((0,), dtype=bool)
    reactant_matrix = jnp.asarray(reactant_matrix, dtype=float)
    product_matrix = jnp.asarray(product_matrix, dtype=float)
    gas_available = jnp.asarray(gas_available, dtype=bool)
    reversible_mask = jnp.asarray(reversible_mask, dtype=float) > 0.0
    active = jnp.zeros((n_ads,), dtype=bool)
    if len(gas_indices):
        gas_react = reactant_matrix[jnp.asarray(gas_indices, dtype=int), :] > 0.0
        gas_prod = product_matrix[jnp.asarray(gas_indices, dtype=int), :] > 0.0
        gas_blocked_fwd = jnp.any(gas_react & ~gas_available[:, None], axis=0)
        gas_blocked_rev = jnp.any(gas_prod & ~gas_available[:, None], axis=0)
    else:
        n_rxn = int(reactant_matrix.shape[1])
        gas_blocked_fwd = jnp.zeros((n_rxn,), dtype=bool)
        gas_blocked_rev = jnp.zeros((n_rxn,), dtype=bool)
    ads_react = reactant_matrix[jnp.asarray(adsorbate_indices, dtype=int), :] > 0.0
    ads_prod = product_matrix[jnp.asarray(adsorbate_indices, dtype=int), :] > 0.0
    for _ in range(n_ads):
        missing_reactant = jnp.any(ads_react & ~active[:, None], axis=0)
        missing_product = jnp.any(ads_prod & ~active[:, None], axis=0)
        fwd_ready = ~gas_blocked_fwd & ~missing_reactant
        rev_ready = reversible_mask & ~gas_blocked_rev & ~missing_product
        produced = jnp.any(ads_prod & fwd_ready[None, :], axis=1)
        regenerated = jnp.any(ads_react & rev_ready[None, :], axis=1)
        active = active | produced | regenerated
    return active


def _z_to_coverages_primal(
    z: jax.Array,
    active: jax.Array,
    group_ids: jax.Array,
    n_groups: int,
    closed: bool,
) -> tuple[jax.Array, jax.Array]:
    z = jnp.clip(jnp.asarray(z, dtype=float), -_Z_CLIP, _Z_CLIP)
    theta_ads = jnp.zeros_like(z)
    theta_vac = jnp.ones_like(z)
    for group_id in range(max(int(n_groups), 1)):
        in_group = (group_ids == group_id) & active
        z_group = jnp.where(in_group, z, -jnp.inf)
        m_g = jax.lax.stop_gradient(jnp.maximum(0.0, jnp.max(z_group)))
        m_g = jnp.where(jnp.isfinite(m_g), m_g, 0.0)
        exp_zero = jnp.exp(-m_g) if not closed else jnp.asarray(0.0, dtype=float)
        exp_z = jnp.where(in_group, jnp.exp(z - m_g), 0.0)
        denom = exp_zero + jnp.sum(exp_z)
        safe_denom = jnp.maximum(denom, _TINY)
        theta_ads = jnp.where(in_group, exp_z / safe_denom, theta_ads)
        vacancy = exp_zero / safe_denom
        theta_vac = jnp.where(group_ids == group_id, vacancy, theta_vac)
    if closed:
        theta_vac = jnp.zeros_like(z)
    return theta_ads, theta_vac


@functools.partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _z_to_coverages_diff(
    z: jax.Array,
    active: jax.Array,
    group_ids: jax.Array,
    n_groups: int,
    closed: bool,
) -> tuple[jax.Array, jax.Array]:
    return _z_to_coverages_primal(z, active, group_ids, n_groups, closed)


@_z_to_coverages_diff.defjvp
def _z_to_coverages_jvp(
    n_groups: int,
    closed: bool,
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, Any, Any],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    z, active, group_ids = primals
    dz, _, _ = tangents
    theta_ads, theta_vac = _z_to_coverages_primal(
        z, active, group_ids, n_groups, closed
    )
    if isinstance(dz, jax.custom_derivatives.SymbolicZero):
        zeros = jnp.zeros_like(theta_ads)
        return (theta_ads, theta_vac), (zeros, zeros)
    z_arr = jnp.asarray(z, dtype=float)
    n_ads = z_arr.shape[0]
    if n_ads == 0:
        zeros = jnp.zeros_like(theta_ads)
        return (theta_ads, theta_vac), (zeros, zeros)
    dz_arr = jnp.asarray(dz, dtype=theta_ads.dtype)
    in_bounds = (z_arr >= -_Z_CLIP) & (z_arr <= _Z_CLIP)
    not_self = ~jnp.eye(n_ads, dtype=bool)
    dtheta_ads = jnp.zeros_like(theta_ads)
    dtheta_vac = jnp.zeros_like(theta_vac)
    for group_id in range(max(int(n_groups), 1)):
        in_group = (group_ids == group_id) & active
        dz_g = jnp.where(in_group & in_bounds, dz_arr, 0.0)
        off_diag = in_group[:, None] & in_group[None, :] & not_self
        theta_vac_g = jnp.max(jnp.where(group_ids == group_id, theta_vac, 0.0))
        compl_i = theta_vac_g + jnp.sum(
            jnp.where(off_diag, theta_ads[None, :], 0.0), axis=1
        )
        cross_i = jnp.sum(jnp.where(off_diag, (theta_ads * dz_g)[None, :], 0.0), axis=1)
        dtheta_ads = dtheta_ads + jnp.where(
            in_group, theta_ads * (dz_g * compl_i - cross_i), 0.0
        )
        if not closed:
            sum_theta_dz = jnp.sum(jnp.where(in_group, theta_ads * dz_g, 0.0))
            dtheta_vac = jnp.where(
                group_ids == group_id, -theta_vac * sum_theta_dz, dtheta_vac
            )
    return (theta_ads, theta_vac), (dtheta_ads, dtheta_vac)


def z_to_coverages(
    z: jax.Array,
    active: jax.Array,
    group_ids: jax.Array,
    n_groups: int,
    *,
    closed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Analytic log-ratio map ``z -> (theta_ads, theta_vac_per_adsorbate)``.

    For every site family ``g`` (``closed`` mechanisms have a single virtual
    family and no vacancy at all):

        ``M_g = stop_gradient(max(0, max_{j in g, active} z_j))``
        ``Z_g = e^{-M_g} + sum_{j in g, active} e^{z_j - M_g}``
        ``theta_{*,g} = e^{-M_g} / Z_g``,  ``theta_i = e^{z_i - M_g} / Z_g``

    The shift ``M_g`` is ``stop_gradient``-ed: it is a pure float-point
    stabiliser (a softmax shift), not a quantity the derivative should flow
    through -- its gradient contribution is analytically zero at the true
    softmax and keeping it detached avoids injecting a spurious
    ``dM/dz`` term into AD graphs that re-evaluate the map.  All terms are
    positive, so there is no subtraction cancellation anywhere and ``theta_*``
    keeps full relative precision down to ``e^{-680}``.  A custom JVP rule
    computes ``d theta_i / d z_i = theta_i (theta_{*,g} + sum_{k != i} theta_k)``
    without ``1 - theta_i`` cancellation so forward and reverse derivatives also
    retain full precision near saturation.

    Unreachable (inactive) species are excluded from their group's softmax
    and returned with ``theta == 0`` exactly; the returned ``theta_vac``
    holds the (per-adsorbate aligned) vacancy of each species' family.
    """

    return _z_to_coverages_diff(
        jnp.asarray(z, dtype=float),
        jnp.asarray(active, dtype=bool),
        jnp.asarray(group_ids, dtype=jnp.int32),
        int(n_groups),
        bool(closed),
    )


def log_ratios_from_theta(
    theta_ads: jax.Array,
    group_ids: jax.Array,
    n_groups: int,
    *,
    closed: bool = False,
) -> jax.Array:
    """Inverse of :func:`z_to_coverages` up to the per-group shift freedom.

    The vacancy of each family is reconstructed from ``theta_ads`` with the
    smooth positive part (this conversion only ever happens at *call-entry*
    warm starts, never on the acceptance path).  Under closed site
    conservation the map degenerates to ``z = ln(theta)``, which the shift
    invariance of the softmax makes exact.
    """

    theta_ads = jnp.asarray(theta_ads, dtype=float)
    if closed:
        return jnp.log(jnp.maximum(theta_ads, float(jnp.finfo(float).tiny)))
    floor = float(jnp.finfo(float).tiny)
    z = jnp.zeros_like(theta_ads)
    for group_id in range(max(int(n_groups), 1)):
        mask = group_ids == group_id
        group_total = jnp.sum(jnp.where(mask, theta_ads, 0.0))
        vacancy = smooth_positive_part(1.0 - group_total)
        vacancy = jnp.maximum(vacancy, floor)
        z = jnp.where(mask, jnp.log(jnp.maximum(theta_ads, floor) / vacancy), z)
    return z


def equilibrated_linear_solve(
    lhs: jax.Array,
    rhs: jax.Array,
    active: jax.Array,
    *,
    phase: str = "forward",
) -> tuple[jax.Array, jax.Array]:
    """Row/column equilibrated LU solve with a condition-gated SVD fallback.

    Rows and columns of chemically unreachable species are replaced by unit
    equations with zero right-hand side, so dead species can never pollute
    the solve.  The remaining system is equilibrated by its row maxima and
    column maxima (infinity-norm scaling), which caps the condition number of
    stiff flux-scaling systems near ``O(1)``.

    The hot path never touches the SVD: the LU solve is taken, and the
    equilibrated condition number is estimated from the LU inverse as
    ``kappa_inf = ||lhs_eq||_inf * ||lhs_eq^-1||_inf`` (one extra batched
    triangular back-substitution against the identity, far cheaper than a
    batched small-matrix SVD on GPU backends).  Only when the estimate
    exceeds 1e11 (true stoichiometric conservation null spaces) does a
    truncated SVD (``rcond = 1e-14`` relative to the largest singular value)
    supply the minimum-norm solution inside a ``lax.cond`` -- so the SVD is
    compiled but essentially never executed.  No Tikhonov diagonal is ever
    added.

    Returns ``(solution, equilibrated_condition_number)``; ``rhs`` may be a
    vector or a matrix of right-hand sides.  With ``HETKIN_LOGRATIO_COUNT_SVD=1``
    every call reports its branch and condition number to the host counter
    (``svd_count_state``).
    """

    lhs = jnp.asarray(lhs, dtype=float)
    rhs = jnp.asarray(rhs, dtype=float)
    n = int(lhs.shape[0])
    active_matrix = active[:, None] & active[None, :]
    eye = jnp.eye(n, dtype=float)
    identity_matrix = jnp.where(eye > 0.0, 1.0, 0.0)
    lhs_clean = jnp.where(active_matrix, lhs, identity_matrix)
    rhs_2d = rhs.ndim == 2
    active_rhs = active[:, None] if rhs_2d else active
    rhs_clean = jnp.where(active_rhs, rhs, 0.0)

    row_scale = jnp.maximum(jnp.max(jnp.abs(lhs_clean), axis=1), _TINY)
    lhs_rows = lhs_clean / row_scale[:, None]
    col_scale = jnp.maximum(jnp.max(jnp.abs(lhs_rows), axis=0), _TINY)
    lhs_eq = lhs_rows / col_scale[None, :]
    rhs_eq = rhs_clean / (row_scale[:, None] if rhs_2d else row_scale)

    lhs_finite = jnp.all(jnp.isfinite(lhs_eq)) & jnp.all(jnp.isfinite(rhs_eq))
    lhs_safe = jnp.where(jnp.isfinite(lhs_eq), lhs_eq, identity_matrix)
    rhs_safe = jnp.where(jnp.isfinite(rhs_eq), rhs_eq, 0.0)

    def _svd_solve(_: None) -> jax.Array:
        u, s, vt = jnp.linalg.svd(lhs_safe, full_matrices=False)
        s_max = jnp.maximum(s[0], _TINY)
        s_inv = jnp.where(s > _SVD_RCOND * s_max, 1.0 / jnp.maximum(s, _TINY), 0.0)
        ut_rhs = u.T @ rhs_safe
        scaled = s_inv[:, None] * ut_rhs if rhs_2d else s_inv * ut_rhs
        return vt.T @ scaled

    # Single LU factorization shared between the RHS solve and an O(n^2) 2-step
    # Hager-Higham 1-norm condition estimate (avoids forming full A^{-1}).
    lu_factors = jax.scipy.linalg.lu_factor(lhs_safe)
    solution_eq = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, rhs_safe))
    norm_1 = jnp.maximum(jnp.max(jnp.sum(jnp.abs(lhs_safe), axis=0)), _TINY)
    v0 = jnp.full((n,), 1.0 / float(n), dtype=float)
    w1 = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, v0))
    xi = jnp.where(w1 >= 0.0, 1.0, -1.0)
    z_vec = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, xi, trans=1))
    j_max = jnp.argmax(jnp.abs(z_vec))
    e_j = jnp.zeros((n,), dtype=float).at[j_max].set(1.0)
    w2 = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, e_j))
    inv_norm_1 = jnp.maximum(
        jnp.maximum(jnp.sum(jnp.abs(w1)), jnp.sum(jnp.abs(w2))), _TINY
    )
    cond_raw = norm_1 * inv_norm_1
    res_rhs = jnp.max(jnp.abs(lhs_safe @ solution_eq - rhs_safe))
    rhs_scale = jnp.maximum(
        norm_1 * jnp.max(jnp.abs(solution_eq)) + jnp.max(jnp.abs(rhs_safe)),
        _TINY,
    )
    bad_lu_res = (res_rhs / rhs_scale) > 1.0e-3
    cond_eq = jnp.where(lhs_finite & jnp.isfinite(cond_raw), cond_raw, jnp.inf)
    use_svd = (
        (~lhs_finite)
        | (~jnp.all(jnp.isfinite(solution_eq)))
        | bad_lu_res
        | (cond_eq > _SVD_COND_SWITCH)
    )
    solution_eq = jax.lax.cond(use_svd, _svd_solve, lambda _: solution_eq, operand=None)
    solution_eq = jnp.where(lhs_finite, solution_eq, 0.0)
    if _SVD_COUNTING:
        jax.debug.callback(
            _record_linear_solve,
            cond_eq,
            use_svd,
            jnp.asarray(1.0 if phase == "adjoint" else 0.0, dtype=float),
        )
    solution = solution_eq / (col_scale[:, None] if rhs_2d else col_scale)
    solution = jnp.where(active_rhs, solution, 0.0)
    return solution, cond_eq


class LogRatioCoreOutput(NamedTuple):
    """Arrays returned by a :func:`make_log_ratio_core` solve."""

    z: jax.Array
    theta_ads: jax.Array
    theta_vac: jax.Array
    active_mask: jax.Array
    iterations: jax.Array
    converged: jax.Array
    rho: jax.Array
    strict_rho: jax.Array
    equilibrated_condition_number: jax.Array
    n_homotopy_stages: jax.Array
    #: Infinity norm of the scaled undamped log-ratio Newton step at the
    #: returned state (always evaluated; used as the second stopping test
    #: when ``step_tolerance`` is not ``None``).
    newton_step_norm: jax.Array


def make_log_ratio_core(
    *,
    rate_terms_fn: Callable[
        [jax.Array, jax.Array, jax.Array, jax.Array, Any], tuple[jax.Array, jax.Array]
    ],
    active_fn: Callable[[jax.Array], jax.Array],
    group_ids: jax.Array,
    n_groups: int,
    row_term_counts: jax.Array,
    tolerance: float = 1.0e-10,
    rho_headroom: float = _RHO_EPS_HEADROOM,
    closed: bool = False,
    main_iterations: int = MAIN_MAX_ITERATIONS,
    stage_iterations: int = HOMOTOPY_STAGE_ITERATIONS,
    homotopy_alphas: tuple[float, ...] = DEFAULT_HOMOTOPY_ALPHAS,
    step_tolerance: float | None = None,
) -> Callable[[jax.Array, jax.Array, jax.Array, Any], LogRatioCoreOutput]:
    """Build the deterministic log-ratio PTC-Newton solve driver.

    ``rate_terms_fn(theta_ads, theta_vac, temperature, gas_pressures,
    parameters) -> (F, S)`` evaluates the surface balance and its gross flux
    scale on *analytic* coordinates (the vacancy is passed in, never
    reconstructed from ``1 - sum(theta)``).  ``active_fn(gas_pressures)``
    returns the chemical-reachability mask.  The returned callable has the
    signature ``core(z_candidates, temperature, gas_pressures, parameters)``
    where ``z_candidates`` is ``(G, n_ads)``; every candidate is solved in
    parallel through ``jax.vmap`` and the best answer (converged preferred,
    then smallest ``rho``) wins.  If no candidate reaches ``rho <= 1`` the
    3-stage inverse-temperature homotopy runs from the best candidate inside
    a ``lax.cond`` (so the whole driver stays ``jit``/``vmap`` clean).

    Convergence is the paper's flux-scaled acceptance test evaluated on the
    analytic coordinates; inactive (unreachable) rows never enter the max.

    ``step_tolerance`` adds the second (dual) stopping test: the scaled
    undamped log-ratio Newton step at the returned state must have infinity
    norm ``<= step_tolerance`` as well (``||J_z^{-1} F||_inf`` with the
    equilibrated linear solve, no line search or step cap applied).  When
    ``step_tolerance is None`` the legacy flux-only rule is used; the
    returned ``newton_step_norm`` is still populated (a pure diagnostic in
    that mode).
    """

    n = int(group_ids.shape[0])
    if n == 0:
        raise ValueError("the log-ratio core requires at least one adsorbate row")
    tol = float(tolerance)
    headroom = float(rho_headroom) if tol >= 1.0e-12 else 0.0
    step_limit = None if step_tolerance is None else float(step_tolerance)
    same_group = jnp.asarray(group_ids[:, None] == group_ids[None, :], dtype=float)
    counts = jnp.asarray(row_term_counts, dtype=float)
    alphas = tuple(float(a) for a in homotopy_alphas)
    main_max = jnp.asarray(max(int(main_iterations), 1), dtype=jnp.int32)
    stage_max = jnp.asarray(max(int(stage_iterations), 1), dtype=jnp.int32)

    def _residual_and_scales(
        z: jax.Array,
        active: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        theta_ads, theta_vac = z_to_coverages(
            z, active, group_ids, n_groups, closed=closed
        )
        flux, gross = rate_terms_fn(
            theta_ads, theta_vac, temperature, gas_pressures, parameters
        )
        denominator = (tol + headroom * _RHO_EPS_MACH) * gross + _RHO_FLOOR
        rho_rows = jnp.abs(flux) / denominator
        strict_denominator = (
            _STRICT_DIAG_HEADROOM * counts * _RHO_EPS_MACH
        ) * gross + _RHO_FLOOR
        strict_rows = jnp.abs(flux) / strict_denominator
        if n > 0:
            rho = jnp.max(jnp.where(active, rho_rows, 0.0))
            strict_rho = jnp.max(jnp.where(active, strict_rows, 0.0))
        else:  # pragma: no cover - n >= 1 by the guard above
            rho = jnp.asarray(0.0, dtype=float)
            strict_rho = jnp.asarray(0.0, dtype=float)
        return flux, gross, rho, strict_rho, theta_ads, theta_vac

    def _mass_matrix(theta_ads: jax.Array) -> jax.Array:
        """Exact z-space conversion matrix ``d theta_ads / d z`` (per family)."""

        return jnp.diag(theta_ads) - jnp.where(
            same_group > 0.0, theta_ads[:, None] * theta_ads[None, :], 0.0
        )

    def _trajectory(
        z_init: jax.Array,
        active: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
        max_iterations: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """One adaptive implicit-Euler PTC + opportunistic Newton trajectory.

        Returns ``(best_z, iterations, best_rho, certified)``.  With
        ``step_tolerance is None`` the loop exits on the flux criterion alone
        (legacy behaviour; ``certified`` is then reported as ``False`` and the
        caller keys on ``best_rho <= 1``).  With a finite ``step_tolerance``
        the loop keeps iterating until the *current* iterate satisfies both
        the flux criterion and the undamped-Newton-step bound; only that
        state is flagged ``certified`` and returned.
        """

        z0 = jnp.where(active, jnp.clip(z_init, -_Z_CLIP, _Z_CLIP), 0.0)
        flux0, gross0, rho0, _strict0, theta0, _vac0 = _residual_and_scales(
            z0, active, temperature, gas_pressures, parameters
        )
        dt0 = 0.1 / jnp.maximum(jnp.max(jnp.where(active, gross0, 0.0)), 1.0)
        newton_alphas = jnp.asarray(_NEWTON_ALPHAS, dtype=float)

        init_carry = (
            jnp.asarray(0, dtype=jnp.int32),
            z0,
            z0,
            rho0,
            dt0,
            jnp.asarray(False),
        )

        def _cond(
            carry: tuple[
                jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
            ],
        ) -> jax.Array:
            iteration, _z, _best_z, best_rho, _dt, certified = carry
            if step_limit is None:
                return (iteration < max_iterations) & (best_rho > 1.0)
            return (iteration < max_iterations) & (~certified)

        def _body(
            carry: tuple[
                jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
            ],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            iteration, z, best_z, best_rho, dt, certified = carry
            flux, gross, rho, _strict, theta_ads, _vac = _residual_and_scales(
                z, active, temperature, gas_pressures, parameters
            )
            jacobian = jax.jacfwd(
                lambda z_value: _residual_and_scales(
                    z_value, active, temperature, gas_pressures, parameters
                )[0]
            )(z)
            mass = _mass_matrix(theta_ads)

            # --- Dual stopping check (Eq. 4 flux test + scaled undamped
            # log-ratio Newton step).  Only evaluated when the flux criterion
            # already passes, so the legacy cost profile is unchanged while
            # far from the root.  ``step_tolerance=None`` keeps the exact
            # legacy flux-only path.
            if step_limit is None:
                dual_ok = rho <= 1.0
            else:

                def _check_newton_step(_: None) -> tuple[jax.Array, jax.Array]:
                    candidate, _cond_n = equilibrated_linear_solve(
                        jacobian, -flux, active
                    )
                    finite = jnp.all(jnp.isfinite(candidate))
                    candidate = jnp.where(finite, candidate, 0.0)
                    norm = jnp.where(finite, jnp.max(jnp.abs(candidate)), jnp.inf)
                    return candidate, norm

                def _skip_check(_: None) -> tuple[jax.Array, jax.Array]:
                    return jnp.zeros_like(flux), jnp.asarray(jnp.inf, dtype=float)

                _step_check, step_norm_check = jax.lax.cond(
                    rho <= 1.0, _check_newton_step, _skip_check, operand=None
                )
                dual_ok = (
                    (rho <= 1.0)
                    & jnp.isfinite(step_norm_check)
                    & (step_norm_check <= step_limit)
                )

            rel_imbalance = jnp.max(
                jnp.where(active, jnp.abs(flux) / (gross + _RHO_FLOOR), 0.0)
            )

            def _try_newton(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                step, _cond_n = equilibrated_linear_solve(jacobian, -flux, active)
                step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
                step_inf = jnp.max(jnp.abs(step))
                capped = step * jnp.minimum(
                    1.0, _NEWTON_STEP_CAP / jnp.maximum(step_inf, _TINY)
                )
                frozen_gross = gross + _RHO_FLOOR
                merit0 = jnp.linalg.norm(jnp.where(active, flux / frozen_gross, 0.0))

                def _eval_trial(
                    alpha: jax.Array,
                ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                    trial_z = jnp.where(
                        active, jnp.clip(z + alpha * capped, -_Z_CLIP, _Z_CLIP), 0.0
                    )
                    trial_flux, _trial_gross, trial_rho, _s, _t, _v = (
                        _residual_and_scales(
                            trial_z, active, temperature, gas_pressures, parameters
                        )
                    )
                    trial_merit = jnp.linalg.norm(
                        jnp.where(active, trial_flux / frozen_gross, 0.0)
                    )
                    ok = jnp.isfinite(trial_rho) & (
                        (trial_rho < rho)
                        | (trial_merit <= (1.0 - 1.0e-4 * alpha) * merit0)
                    )
                    return trial_z, jnp.where(ok, trial_rho, jnp.inf), ok, trial_merit

                trial_zs, trial_rhos, ok_mask, _merits = jax.vmap(_eval_trial)(
                    newton_alphas
                )
                # argmax returns the first True: the largest accepted alpha
                # (quadratic-convergence zone prefers alpha = 1).
                first_ok = jnp.argmax(ok_mask)
                any_ok = jnp.any(ok_mask) & (step_inf < _NEWTON_TRIAL_REJECT)
                chosen_z = trial_zs[first_ok]
                chosen_rho = trial_rhos[first_ok]
                return jnp.asarray(any_ok, dtype=bool), chosen_z, chosen_rho

            def _skip_newton(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                return jnp.asarray(False, dtype=bool), z, rho

            newton_ok, newton_z, newton_rho = jax.lax.cond(
                rel_imbalance < _NEWTON_ENGAGE_IMBALANCE,
                _try_newton,
                _skip_newton,
                operand=None,
            )

            def _run_ptc(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                lhs = mass / dt - jacobian
                dz, _cond_p = equilibrated_linear_solve(lhs, flux, active)
                dz = jnp.where(jnp.all(jnp.isfinite(dz)), dz, 0.0)
                dtheta_estimate = mass @ dz
                error_indicator = jnp.maximum(
                    jnp.max(jnp.abs(dtheta_estimate)) / _THETA_STEP_LIMIT,
                    jnp.max(jnp.abs(dz)) / _Z_STEP_LIMIT,
                )
                accept = jnp.isfinite(error_indicator) & (error_indicator <= 1.0)
                z_next = jnp.where(
                    accept,
                    jnp.where(active, jnp.clip(z + dz, -_Z_CLIP, _Z_CLIP), 0.0),
                    z,
                )
                _f_next, _s_next, rho_next, _s2, _t2, _v2 = _residual_and_scales(
                    z_next, active, temperature, gas_pressures, parameters
                )
                grow = jnp.clip(0.75 / jnp.maximum(error_indicator, 1.0e-3), 1.2, 5.0)
                dt_next = jnp.where(
                    accept,
                    jnp.minimum(dt * grow, _PTC_DT_MAX),
                    jnp.maximum(dt * 0.25, _PTC_DT_MIN),
                )
                return z_next, rho_next, dt_next

            def _take_newton(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                return newton_z, newton_rho, jnp.minimum(dt * 5.0, _PTC_DT_MAX)

            def _advance(
                _: None,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                """Take one Newton/PTC update from the current iterate."""
                z_next, rho_next, dt_next = jax.lax.cond(
                    newton_ok,
                    _take_newton,
                    _run_ptc,
                    operand=None,
                )
                improved = jnp.isfinite(rho_next) & (rho_next < best_rho)
                next_best_z = jnp.where(improved, z_next, best_z)
                next_best_rho = jnp.where(improved, rho_next, best_rho)
                return iteration + 1, z_next, next_best_z, next_best_rho, dt_next

            def _certified(
                _: None,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                """Dual convergence at the current iterate: stop without a step."""
                return iteration, z, z, rho, dt

            iteration_out, z_out, best_z_out, best_rho_out, dt_out = jax.lax.cond(
                dual_ok, _certified, _advance, operand=None
            )
            return (
                iteration_out,
                z_out,
                best_z_out,
                best_rho_out,
                dt_out,
                certified | dual_ok,
            )

        _iterations, _z_final, best_z, best_rho, _dt_final, certified = (
            jax.lax.while_loop(_cond, _body, init_carry)
        )
        return best_z, _iterations, best_rho, certified

    def core(
        z_candidates: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
    ) -> LogRatioCoreOutput:
        active = jnp.asarray(active_fn(gas_pressures), dtype=bool)
        temperature = jnp.asarray(temperature, dtype=float)
        candidates = jnp.atleast_2d(jnp.asarray(z_candidates, dtype=float))

        def _run_candidate(
            z_init: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _trajectory(
                z_init, active, temperature, gas_pressures, parameters, main_max
            )

        if candidates.shape[0] == 1:
            z_best, iterations, rho_best, certified_best = _run_candidate(candidates[0])
        else:
            # Evaluate candidates via jax.lax.map instead of inner jax.vmap or
            # a Python unrolled loop: lax.map compiles _run_candidate once (1x
            # MLIR size) while keeping inner lax.cond branches short-circuiting
            # (avoiding unnecessary SVD/PTC fallback on well-conditioned CPU
            # steps), and composes cleanly under outer jax.vmap batches.
            z_all, it_all, rho_all, cert_all = jax.lax.map(_run_candidate, candidates)
            if step_limit is None:
                scores = rho_all + jnp.where(rho_all <= 1.0, -1.0e3, 0.0)
            else:
                # Dual-certified candidates (flux + step test) outrank
                # flux-only ones; otherwise lowest rho wins as before.
                scores = rho_all + jnp.where(
                    cert_all,
                    -2.0e3,
                    jnp.where(rho_all <= 1.0, -1.0e3, 0.0),
                )
            scores = jnp.where(jnp.isfinite(scores), scores, jnp.inf)
            winner = jnp.argmin(scores)
            z_best = z_all[winner]
            rho_best = rho_all[winner]
            iterations = it_all[winner]
            certified_best = cert_all[winner]

        # ``certified`` already encodes the flux test for the dual path; on the
        # legacy path the trajectory only reports the flux-based exit.
        main_ok = certified_best if step_limit is not None else (rho_best <= 1.0)

        def _accepted(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
            return z_best, iterations, jnp.asarray(0, dtype=jnp.int32)

        def _homotopy(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
            # Under outer jax.vmap, lax.cond evaluates both branches; setting
            # stage_budget = 0 for already-converged rows makes the inner
            # while_loop exit immediately instead of running 240 wasted steps.
            stage_budget = jnp.where(
                main_ok,
                jnp.asarray(0, dtype=jnp.int32),
                stage_max,
            )
            z_stage = z_best
            z_best_h = z_best
            rho_best_h = rho_best
            cert_h = main_ok
            iterations_stage = iterations
            for alpha in alphas:
                z_out, it_out, _rho_out, cert_out = _trajectory(
                    z_stage,
                    active,
                    temperature / jnp.asarray(alpha, dtype=float),
                    gas_pressures,
                    parameters,
                    stage_budget,
                )
                # Propagate the finite homotopy continuation state across stages
                # (alpha = 0.35 -> 0.70 -> 1.0) while tracking the best cold-T state.
                z_stage = jnp.where(jnp.all(jnp.isfinite(z_out)), z_out, z_stage)
                _f_t, _s_t, rho_out_true, _st_t, _t_t, _v_t = _residual_and_scales(
                    z_stage, active, temperature, gas_pressures, parameters
                )
                if step_limit is None:
                    take = jnp.isfinite(rho_out_true) & (rho_out_true <= rho_best_h)
                else:
                    take = jnp.isfinite(rho_out_true) & (
                        (cert_out & ~cert_h)
                        | (~cert_h & ~cert_out & (rho_out_true <= rho_best_h))
                    )
                z_best_h = jnp.where(take, z_stage, z_best_h)
                rho_best_h = jnp.where(take, rho_out_true, rho_best_h)
                cert_h = jnp.where(take, cert_out, cert_h)
                iterations_stage = iterations_stage + it_out
            return z_best_h, iterations_stage, jnp.asarray(len(alphas), dtype=jnp.int32)

        z_final, iterations_final, n_stages = jax.lax.cond(
            main_ok,
            _accepted,
            _homotopy,
            operand=None,
        )
        _flux_final, _gross_final, rho_final, strict_rho, theta_ads, theta_vac = (
            _residual_and_scales(
                z_final, active, temperature, gas_pressures, parameters
            )
        )
        # Equilibrated condition number of the converged z-space Jacobian *and*
        # the scaled undamped Newton step at the returned state (one extra
        # evaluation, shared by the condition diagnostic and the dual test).
        jacobian_final = jax.jacfwd(
            lambda z_value: _residual_and_scales(
                z_value, active, temperature, gas_pressures, parameters
            )[0]
        )(z_final)
        step_final, cond_final = equilibrated_linear_solve(
            jacobian_final, -_flux_final, active
        )
        step_finite = jnp.all(jnp.isfinite(step_final))
        step_final = jnp.where(step_finite, step_final, 0.0)
        newton_step_norm = jnp.where(step_finite, jnp.max(jnp.abs(step_final)), jnp.inf)
        converged = jnp.isfinite(rho_final) & (rho_final <= 1.0)
        if step_limit is not None:
            converged = (
                converged
                & jnp.isfinite(newton_step_norm)
                & (newton_step_norm <= step_limit)
            )
        return LogRatioCoreOutput(
            z=z_final,
            theta_ads=theta_ads,
            theta_vac=theta_vac,
            active_mask=active,
            iterations=iterations_final,
            converged=converged,
            rho=rho_final,
            strict_rho=strict_rho,
            equilibrated_condition_number=cond_final,
            n_homotopy_stages=n_stages,
            newton_step_norm=newton_step_norm,
        )

    return core


def residual_z_of_core(
    core_rate_terms_fn: Callable[
        [jax.Array, jax.Array, jax.Array, jax.Array, Any], tuple[jax.Array, jax.Array]
    ],
    group_ids: jax.Array,
    n_groups: int,
    *,
    closed: bool = False,
) -> Callable[[jax.Array, jax.Array, jax.Array, Any, jax.Array], jax.Array]:
    """Build ``F_tilde(z, temperature, gas_pressures, parameters)`` for IFT."""

    def residual_z(
        z: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
        active: jax.Array,
    ) -> jax.Array:
        theta_ads, theta_vac = z_to_coverages(
            z, active, group_ids, n_groups, closed=closed
        )
        flux, _gross = core_rate_terms_fn(
            theta_ads, theta_vac, temperature, gas_pressures, parameters
        )
        return flux

    return residual_z


def make_differentiable_steady_state(
    core: Callable[[jax.Array, jax.Array, jax.Array, Any], LogRatioCoreOutput],
    residual_z: Callable[[jax.Array, jax.Array, jax.Array, Any, jax.Array], jax.Array],
    group_ids: jax.Array,
    n_groups: int,
    *,
    closed: bool = False,
    strict_certified: bool = False,
) -> Callable[[jax.Array, jax.Array, jax.Array, Any], tuple[jax.Array, jax.Array]]:
    """Wrap the log-ratio core as a ``jax.custom_vjp`` IFT steady-state operator.

    The forward pass runs the deterministic core; the backward pass solves
    the adjoint equation ``J_z^T lambda = g`` with
    :func:`equilibrated_linear_solve` (row/column equilibration, SVD only on
    the true conservation null space) and pulls the cotangent back through a
    VJP of the residual with respect to ``(temperature, gas_pressures,
    parameters)``.  The analytic map Jacobian is applied in closed form:

        ``g_j = theta_j*c_j - theta_j * sum_{k in g(j)} theta_k*c_k
                - theta_j*theta_{*,g(j)} * sum_{k in g(j)} c^vac_k``

    so no AD graph ever traverses the ``while_loop``.
    """

    same_group = jnp.asarray(group_ids[:, None] == group_ids[None, :], dtype=float)
    # The parameter pytree can be neither a custom_vjp *argument* nor a
    # residue element: JAX rebuilds both with AD-unknown sentinel leaves when
    # transposing the backward (``_flatten_bwd``), and
    # ThermoKineticParameters' __post_init__ coerces leaves with
    # ``jnp.asarray``, which breaks on sentinels.  Cache one immutable
    # custom_vjp primitive per pytree structure ``treedef`` so interleaved
    # calls with different parameter structures never clobber each other.
    primitives_by_treedef: dict[Any, Any] = {}

    def _get_primitive(treedef: Any) -> Any:
        cached = primitives_by_treedef.get(treedef)
        if cached is not None:
            return cached

        @jax.custom_vjp
        def _solve_flat(
            z_init: jax.Array,
            temperature: jax.Array,
            gas_pressures: jax.Array,
            leaves: tuple[jax.Array, ...],
        ) -> tuple[jax.Array, jax.Array]:
            parameters = jax.tree_util.tree_unflatten(treedef, list(leaves))
            output = core(z_init, temperature, gas_pressures, parameters)
            return output.theta_ads, output.theta_vac

        def _forward(
            z_init: jax.Array,
            temperature: jax.Array,
            gas_pressures: jax.Array,
            leaves: tuple[jax.Array, ...],
        ) -> tuple[tuple[jax.Array, jax.Array], tuple[Any, ...]]:
            output = core(
                z_init,
                temperature,
                gas_pressures,
                jax.tree_util.tree_unflatten(treedef, list(leaves)),
            )
            z_saved = jax.lax.stop_gradient(output.z)
            active_saved = jax.lax.stop_gradient(output.active_mask)
            converged_saved = jax.lax.stop_gradient(output.converged)
            if not isinstance(output.converged, jax.core.Tracer) and not bool(
                output.converged
            ):
                import warnings

                warnings.warn(
                    f"differentiable log-ratio steady state did not certify "
                    f"(rho={float(output.rho):.3e}); implicit gradients may be unreliable",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return (output.theta_ads, output.theta_vac), (
                z_saved,
                temperature,
                gas_pressures,
                tuple(leaves),
                active_saved,
                converged_saved,
            )

        def _backward(
            saved: tuple[Any, ...], cotangents: tuple[jax.Array, jax.Array]
        ) -> tuple[None, jax.Array, jax.Array, tuple[jax.Array, ...]]:
            z, temperature, gas_pressures, leaves, active, converged = saved
            parameters = jax.tree_util.tree_unflatten(treedef, list(leaves))
            cot_ads, cot_vac = cotangents
            theta_ads, theta_vac = z_to_coverages(
                z, active, group_ids, n_groups, closed=closed
            )
            vac_cot_per_ads = jnp.where(same_group > 0.0, cot_vac[None, :], 0.0)
            group_cot_vac = jnp.sum(vac_cot_per_ads, axis=1)
            group_cot_ads = jnp.sum(
                jnp.where(same_group > 0.0, cot_ads[None, :] * theta_ads[None, :], 0.0),
                axis=1,
            )
            g = (
                theta_ads * cot_ads
                - theta_ads * group_cot_ads
                - theta_ads * theta_vac * group_cot_vac
            )
            # Match jnp.clip(..., -_Z_CLIP, _Z_CLIP) inside z_to_coverages so
            # saturated coordinates have consistent zero tangent in both g and J_z.
            active_diff = active & (jnp.abs(z) < _Z_CLIP)
            g = jnp.where(active_diff, g, 0.0)
            jacobian = jax.jacfwd(
                lambda z_value: residual_z(
                    z_value, temperature, gas_pressures, parameters, active
                )
            )(z)
            adjoint, _cond = equilibrated_linear_solve(
                jacobian.T, g, active_diff, phase="adjoint"
            )
            _value, vjp_fn = jax.vjp(
                lambda temp, gas_pressures_value, params: residual_z(
                    z, temp, gas_pressures_value, params, active
                ),
                temperature,
                gas_pressures,
                parameters,
            )
            cot_temperature, cot_gas, cot_params = vjp_fn(adjoint)

            def _negate(x: Any) -> Any:
                # params carry non-numeric leaves (boolean masks); cotangents on
                # those are zero-shaped placeholders that must pass through.
                if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.number):
                    neg = jnp.negative(x)
                    if strict_certified and jnp.issubdtype(x.dtype, jnp.floating):
                        return jnp.where(converged, neg, jnp.nan)
                    return neg
                return x

            cot_params = jax.tree.map(_negate, cot_params)
            cot_leaves = jax.tree_util.tree_leaves(cot_params)
            neg_temp = -cot_temperature
            neg_gas = -cot_gas
            if strict_certified:
                neg_temp = jnp.where(converged, neg_temp, jnp.nan)
                neg_gas = jnp.where(converged, neg_gas, jnp.nan)
            return None, neg_temp, neg_gas, tuple(cot_leaves)

        _solve_flat.defvjp(_forward, _backward)
        primitives_by_treedef[treedef] = _solve_flat
        return _solve_flat

    def solve_steady_state(
        z_init: jax.Array,
        temperature: jax.Array,
        gas_pressures: jax.Array,
        parameters: Any,
    ) -> tuple[jax.Array, jax.Array]:
        leaves, treedef = jax.tree_util.tree_flatten(parameters)
        solve_flat = _get_primitive(treedef)
        theta_ads, theta_vac = solve_flat(
            z_init, temperature, gas_pressures, tuple(leaves)
        )
        return theta_ads, theta_vac

    return solve_steady_state


__all__ = [
    "DEFAULT_HOMOTOPY_ALPHAS",
    "HOMOTOPY_STAGE_ITERATIONS",
    "LogRatioCoreOutput",
    "MAIN_MAX_ITERATIONS",
    "_SVD_COND_SWITCH",
    "_SVD_RCOND",
    "_Z_CLIP",
    "compute_reachable_adsorbates",
    "equilibrated_linear_solve",
    "log_ratios_from_theta",
    "make_differentiable_steady_state",
    "make_log_ratio_core",
    "residual_z_of_core",
    "smooth_positive_part",
    "z_to_coverages",
]
