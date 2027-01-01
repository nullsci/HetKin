#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Linear solve used by every implicit-function-theorem gradient.
"""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp

# Diagonal Jacobian shift applied only when the Jacobian is singular or rank-deficient.
_FALLBACK_DAMPING = 1.0e-10
_INVERTIBILITY_LIMIT = 1.0e-2


def solve_ift_linear(jacobian: jax.Array, rhs: jax.Array) -> jax.Array:
    """Solve ``jacobian @ x = rhs`` without damping away slow stiff modes.

    An unregularized solve is used whenever ``jacobian`` is numerically
    invertible. A diagonal Jacobian shift, ``max(|J_eq|) * 1e-10`` solving
    ``(J_eq + scale * I) y = rhs_eq`` (a shifted linear system rather than
    normal-equation Tikhonov regularization), is applied only when the Jacobian
    is singular or rank-deficient. Applying it unconditionally limits the
    accuracy of the gradient to about ``1e-5`` on stiff mechanisms, which is why
    no caller may add a regularization of its own. The probe runs on
    ``stop_gradient`` values so that automatic differentiation never
    differentiates through a singular ``linalg.solve`` branch.
    """

    n = jacobian.shape[0]
    if n == 0:
        return jnp.zeros_like(rhs)
    eye = jnp.eye(n, dtype=rhs.dtype)
    jac_sg = jax.lax.stop_gradient(jacobian)
    # Ruiz-style row then column equilibration using stop_gradient scaling
    # factors so J_eq = diag(1/r) @ J @ diag(1/c) preserves exact AD while
    # eliminating multi-scale row/column ill-conditioning on stiff networks.
    r = jnp.max(jnp.abs(jac_sg), axis=1)
    r = jnp.where(jnp.isfinite(r) & (r > 0.0), r, 1.0)
    j_row = jac_sg / r[:, None]
    c = jnp.max(jnp.abs(j_row), axis=0)
    c = jnp.where(jnp.isfinite(c) & (c > 0.0), c, 1.0)
    j_eq_sg = j_row / c[None, :]
    j_eq_safe = jnp.where(jnp.isfinite(j_eq_sg), j_eq_sg, eye)
    # O(n^2) LU-based invertibility & conditioning check (avoids forming full J^{-1}):
    # reuse a single LU factorization to run a 2-step Hager-Higham 1-norm estimate
    # of ||J_eq^{-1}||_1 and verify the residual on the probe vector.
    lu_factors = jax.scipy.linalg.lu_factor(j_eq_safe)
    v0 = jnp.full((n,), 1.0 / float(n), dtype=rhs.dtype)
    w1 = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, v0))
    xi = jnp.where(w1 >= 0.0, 1.0, -1.0).astype(rhs.dtype)
    z_vec = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, xi, trans=1))
    j_max = jnp.argmax(jnp.abs(z_vec))
    e_j = jnp.zeros((n,), dtype=rhs.dtype).at[j_max].set(1.0)
    w2 = cast(jax.Array, jax.scipy.linalg.lu_solve(lu_factors, e_j))
    inv_norm_est = jnp.maximum(jnp.sum(jnp.abs(w1)), jnp.sum(jnp.abs(w2)))
    probe_error = jnp.maximum(
        jnp.max(jnp.abs(j_eq_sg @ w1 - v0)),
        jnp.max(jnp.abs(j_eq_sg @ w2 - e_j)),
    )
    use_exact = (
        jnp.all(jnp.isfinite(j_eq_sg))
        & jnp.all(jnp.isfinite(w1))
        & jnp.all(jnp.isfinite(w2))
        & jnp.isfinite(inv_norm_est)
        & (probe_error < _INVERTIBILITY_LIMIT)
    )

    j_eq = (jacobian / r[:, None]) / c[None, :]
    rhs_1d = rhs.ndim == 1
    rhs_eq = rhs / r if rhs_1d else rhs / r[:, None]

    def _exact(_: None) -> jax.Array:
        y = jnp.linalg.solve(j_eq, rhs_eq)
        return cast(jax.Array, y / c if rhs_1d else y / c[:, None])

    def _damped(_: None) -> jax.Array:
        j_clean = jnp.where(jnp.isfinite(j_eq), j_eq, 0.0)
        rhs_clean = jnp.where(jnp.isfinite(rhs_eq), rhs_eq, 0.0)
        scale = jnp.maximum(jnp.max(jnp.abs(j_clean)), 1.0) * _FALLBACK_DAMPING
        y = jnp.linalg.solve(j_clean + scale * eye, rhs_clean)
        return cast(jax.Array, y / c if rhs_1d else y / c[:, None])

    return cast(jax.Array, jax.lax.cond(use_exact, _exact, _damped, operand=None))
