"""Implicit-function-theorem differentiation for steady-state roots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any

import jax
import jax.numpy as jnp

from hetkin.core.linear_solve import solve_ift_linear

_LOGGER = logging.getLogger(__name__)

Array = jax.Array
# ``parameters`` may be any pytree of arrays (a single array is the common case).
ResidualFunction = Callable[[Array, Any], Array]

#: Backtracking ladder of the damped Newton line search.  The extended tail
#: (down to 1e-4) keeps highly nonlinear residuals making progress where the
#: old ``[1, 1/2, 1/4, 1/10]`` ladder would stall.
_LINE_SEARCH_SCALES = (1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 1.0e-3, 1.0e-4)
_SINGULAR_RTOL: float = 1.0e-12


@dataclass(frozen=True, slots=True)
class ImplicitSolveDiagnostics:
    """Diagnostics for an implicit root solve."""

    converged: bool
    residual_norm: float
    condition_number: float
    rank: int
    regularized: bool
    iterations: int


def _ift_solve(jacobian: Array, rhs: Array) -> Array:
    """Solve ``jacobian @ x = rhs`` through :func:`solve_ift_linear`.

    The exact solve is used whenever the Jacobian is numerically invertible
    (never an unconditional regularization).  For an *exactly rank-deficient*
    Jacobian (smallest singular value at the float64 cancellation floor of
    ``sigma_max``) :func:`solve_ift_linear`'s Tikhonov damping would return
    an ``O(1/1e-10)`` step along the null direction — unusable as a Newton
    step and as an adjoint — so the Moore-Penrose minimum-norm solution is
    used in that case only.  Unlike a blanket ``lstsq``, sensitive
    directions of nonsingular systems are never truncated.

    ``jax.vmap``-safe: a batched ``(batch, n, n)`` Jacobian (as seen inside
    a vmapped Newton iteration or the custom-VJP backward) is mapped solve
    by solve; the singularity gate is evaluated per batch element.
    """

    singular_values = jnp.linalg.svd(jacobian, compute_uv=False)
    sigma_max = jnp.max(singular_values, axis=-1)
    sigma_min = jnp.min(singular_values, axis=-1)
    is_singular = sigma_min <= _SINGULAR_RTOL * jnp.maximum(sigma_max, 1.0e-300)
    minimum_norm = jnp.linalg.lstsq(jacobian, rhs, rcond=_SINGULAR_RTOL)[0]
    if jacobian.ndim == 3:
        exact = jax.vmap(solve_ift_linear)(jacobian, rhs)
    else:
        exact = solve_ift_linear(jacobian, rhs)
    return jnp.where(is_singular, minimum_norm, exact)


def _solve_transposed(jacobian: Array, rhs: Array) -> Array:
    """Solve ``jacobian.T @ x = rhs`` through :func:`_ift_solve`."""

    return _ift_solve(jacobian.T, rhs)


def _newton(
    residual: ResidualFunction,
    initial_state: Array,
    parameters: Any,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[Array, Any]:
    """Damped Newton root find: jit/vmap-compatible, pytree parameters.

    Each iteration solves ``J dx = -F`` through :func:`_ift_solve` — the
    exact solve whenever the Jacobian is numerically invertible (Tikhonov
    damping only on true singularity, via
    :func:`hetkin.core.linear_solve.solve_ift_linear`) and the
    minimum-norm least-squares step only on exact rank deficiency — so no
    unconditional regularization biases the iteration and no ``lstsq``
    truncation silently drops sensitive directions.  The line search
    evaluates the full backtracking ladder and accepts the largest scale
    that reduces the residual norm.  The loop is a ``jax.lax.while_loop``,
    so it runs identically eagerly and under ``jax.jit``/``jax.vmap`` (the
    returned iteration count is a traced array then).
    """

    state = jnp.asarray(initial_state, dtype=float)
    scales = jnp.asarray(_LINE_SEARCH_SCALES, dtype=float)
    value0 = residual(state, parameters)
    norm0 = jnp.linalg.norm(value0)
    max_iters_arr = jnp.asarray(int(max_iterations), dtype=jnp.int32)

    def cond_fn(carry: tuple[Any, ...]) -> Any:
        iteration, _state, _norm, alive = carry
        return (iteration < max_iters_arr) & alive

    def body_fn(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        iteration, state_c, norm_c, _ = carry
        value = residual(state_c, parameters)
        jacobian = jax.jacfwd(residual, argnums=0)(state_c, parameters)
        step = _ift_solve(jacobian, -value)
        step_ok = jnp.all(jnp.isfinite(step))

        def eval_scale(scale: Array) -> Array:
            candidate = state_c + scale * step
            candidate_norm: Array = jnp.linalg.norm(residual(candidate, parameters))
            ok = step_ok & jnp.isfinite(candidate_norm) & jnp.all(jnp.isfinite(candidate))
            return jnp.where(ok, candidate_norm, jnp.inf)

        trial_norms = jax.vmap(eval_scale)(scales)
        best = jnp.argmin(trial_norms)
        candidate = state_c + scales[best] * step
        candidate_norm = trial_norms[best]
        improved = jnp.isfinite(candidate_norm) & (candidate_norm < norm_c)
        next_state = jnp.where(improved, candidate, state_c)
        next_norm = jnp.where(improved, candidate_norm, norm_c)
        alive = improved & (next_norm > tolerance)
        return iteration + 1, next_state, next_norm, alive

    _iteration, final_state, _final_norm, _alive = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (
            jnp.asarray(0, dtype=jnp.int32),
            state,
            norm0,
            jnp.isfinite(norm0) & (norm0 > tolerance),
        ),
    )
    return final_state, _iteration


def _newton_solving_stall(
    residual: ResidualFunction,
    initial_state: Array,
    parameters: Any,
    *,
    tolerance: float,
    max_iterations: int,
) -> Array:
    """Run the Newton solve and warn when it ends off-root.

    The adjoint gradient ``-(dF/dp).T lambda`` is only the implicit-function
    derivative *at a root*; evaluating it at a stalled iterate is silently
    wrong, so every caller surfaces the stall instead of swallowing it.
    Under ``jax.jit``/``jax.vmap`` tracing the numeric fields are tracers,
    so the concretised warning is skipped there (the root itself is
    unaffected).
    """

    state, iterations = _newton(
        residual,
        initial_state,
        parameters,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    if isinstance(state, jax.core.Tracer):
        return state
    final_norm = float(jnp.linalg.norm(residual(state, parameters)))
    if final_norm > tolerance:
        _LOGGER.warning(
            "implicit_root Newton solve did not converge "
            "(residual %.3e > tolerance %.3e after %d iterations); "
            "the returned value is not a root and its implicit gradient is unreliable",
            final_norm,
            tolerance,
            int(iterations),
        )
    return state


def implicit_root_with_diagnostics(
    residual: ResidualFunction,
    initial_state: Array,
    parameters: Any,
    *,
    tolerance: float = 1.0e-10,
    max_iterations: int = 100,
    regularization: float = 1.0e-8,
) -> tuple[Array, ImplicitSolveDiagnostics]:
    """Solve a root and report conditioning used by the implicit derivative.

    Eager entry point (the diagnostics are concrete floats).  The Jacobian
    is never shifted by an unconditional Tikhonov term; ``regularization``
    is accepted for backward compatibility and ignored — damping is owned by
    :func:`solve_ift_linear` inside the Newton iteration and applied only
    when the Jacobian is singular.
    """

    del regularization  # legacy argument, kept for API compatibility
    state, iterations = _newton(
        residual,
        initial_state,
        parameters,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    value = residual(state, parameters)
    jacobian = jax.jacfwd(residual, argnums=0)(state, parameters)
    singular_values = jnp.linalg.svd(jacobian, compute_uv=False)
    largest = float(jnp.max(singular_values)) if singular_values.size else 0.0
    smallest = float(jnp.min(singular_values)) if singular_values.size else 0.0
    scale = max(largest, 1.0e-30)
    is_singular = smallest <= _SINGULAR_RTOL * scale
    condition = float("inf") if is_singular else largest / smallest
    rank = int(jnp.linalg.matrix_rank(jacobian, tol=_SINGULAR_RTOL * scale))
    # ``regularized`` reports that the Jacobian meets the singular threshold
    # (smallest <= 1e-12 * scale), where _ift_solve selects its minimum-norm
    # fallback branch.
    regularized = bool(is_singular)
    diagnostics = ImplicitSolveDiagnostics(
        converged=float(jnp.linalg.norm(value)) <= tolerance,
        residual_norm=float(jnp.linalg.norm(value)),
        condition_number=condition,
        rank=rank,
        regularized=regularized,
        iterations=int(iterations),
    )
    return state, diagnostics


def implicit_root(
    residual: ResidualFunction,
    initial_state: Array,
    parameters: Any,
    *,
    tolerance: float = 1.0e-10,
    max_iterations: int = 100,
    regularization: float = 1.0e-8,
) -> Array:
    """Return a differentiable root without differentiating through Newton.

    The custom VJP solves ``J.T lambda = dz`` with
    :func:`hetkin.core.linear_solve.solve_ift_linear` (exact solve; Tikhonov
    damping only when the Jacobian is singular) and pulls ``lambda`` back
    through ``jax.vjp`` of the residual with respect to the parameters, so
    the adjoint costs O(1) memory in the number of parameters instead of
    materialising the full parameter Jacobian, and returns
    ``dL/dp = -(dF/dp).T lambda``.  ``parameters`` may be any pytree and the
    primitive runs eagerly, under ``jax.jit`` and under ``jax.vmap``.  A
    non-converged Newton solve is logged as a warning (eager only) because
    the implicit gradient is only valid at a root; callers needing the
    diagnostic flag can use :func:`implicit_root_with_diagnostics` for the
    same root.  ``regularization`` is legacy and ignored: an unconditional
    diagonal shift would move the negative eigenvalues of a dissipative
    microkinetic Jacobian toward zero (towards singularity) and bias the
    gradient.
    """

    initial_state = jnp.asarray(initial_state, dtype=float)

    @jax.custom_vjp
    def _root(initial: Array, parameter_value: Any) -> Array:
        return _newton_solving_stall(
            residual,
            initial,
            parameter_value,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )

    def forward(initial: Array, parameter_value: Any) -> tuple[Array, tuple[Array, Any]]:
        state = _newton_solving_stall(
            residual,
            initial,
            parameter_value,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        return state, (state, parameter_value)

    def backward(saved: tuple[Array, Any], cotangent: Array) -> tuple[None, Any]:
        state, parameter_value = saved
        jacobian = jax.jacfwd(residual, argnums=0)(state, parameter_value)
        adjoint = _solve_transposed(jacobian, cotangent)
        _value, vjp_fn = jax.vjp(lambda p: residual(state, p), parameter_value)
        (parameter_pullback,) = vjp_fn(adjoint)
        return (None, jax.tree.map(jnp.negative, parameter_pullback))

    _root.defvjp(forward, backward)
    return _root(initial_state, parameters)


# Descriptive aliases used by callers that prefer the phrase “steady state”.
implicit_steady_state = implicit_root
solve_implicit_root = implicit_root

__all__ = [
    "ImplicitSolveDiagnostics",
    "implicit_root",
    "implicit_root_with_diagnostics",
    "implicit_steady_state",
    "solve_implicit_root",
]
