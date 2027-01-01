"""Parameter continuation and periodic convergence utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp

from ._spectrum import stability_spectrum

Array = jax.Array
ResidualCallback = Callable[[Array, float | Array], Array]
JacobianCallback = Callable[[Array, float | Array], Array]


@dataclass(frozen=True, slots=True)
class BranchPoint:
    """One converged or attempted point on a continuation branch."""

    parameter: float
    state: Array
    residual_norm: float
    converged: bool
    dynamically_stable: bool | None = None
    leading_eigenvalue: float | None = None
    minimum_singular_value: float | None = None
    used_pseudo_arclength: bool = False


@dataclass(frozen=True, slots=True)
class ContinuationResult:
    """Continuation branch with turning-point and hysteresis metadata."""

    points: tuple[BranchPoint, ...]
    ignition_candidates: tuple[float, ...] = ()
    extinction_candidates: tuple[float, ...] = ()
    hysteresis_intervals: tuple[tuple[float, float], ...] = ()
    used_pseudo_arclength: bool = False


def _effective_tolerance(state: Array, tolerance: float) -> float:
    dtype = jnp.asarray(state).dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        return float(tolerance)
    return max(float(tolerance), 10.0 * float(jnp.finfo(dtype).eps))


def _newton_point(
    residual: ResidualCallback,
    state: Array,
    parameter: float,
    *,
    tolerance: float,
    max_iterations: int,
    jacobian: JacobianCallback | None,
) -> tuple[Array, float, bool]:
    value = jnp.asarray(state, dtype=float)
    for _ in range(max_iterations):
        error = residual(value, parameter)
        norm = float(jnp.linalg.norm(error))
        if norm <= tolerance:
            return value, norm, True
        matrix = (
            jax.jacfwd(lambda x: residual(x, parameter))(value)
            if jacobian is None
            else jacobian(value, parameter)
        )
        step = jnp.linalg.lstsq(matrix, -error, rcond=1.0e-12)[0]
        if not bool(jnp.all(jnp.isfinite(step))):
            return value, norm, False
        accepted = False
        scale = 1.0
        for _ in range(14):
            trial = value + scale * step
            trial_norm = float(jnp.linalg.norm(residual(trial, parameter)))
            if trial_norm < norm and jnp.isfinite(trial_norm):
                value = trial
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            return value, norm, False
    norm = float(jnp.linalg.norm(residual(value, parameter)))
    return value, norm, norm <= tolerance


def _stability(
    residual: ResidualCallback,
    state: Array,
    parameter: float,
    jacobian: JacobianCallback | None,
) -> tuple[bool | None, float | None, float | None]:
    try:
        matrix = (
            jax.jacfwd(lambda x: residual(x, parameter))(state)
            if jacobian is None
            else jacobian(state, parameter)
        )
        singular_values = jnp.linalg.svd(matrix, compute_uv=False)
        leading = stability_spectrum(matrix).alpha
        return leading < 0.0, leading, float(jnp.min(singular_values))
    except (TypeError, ValueError, FloatingPointError):
        return None, None, None


def _pseudo_arclength_point(
    residual: ResidualCallback,
    previous_state: Array,
    previous_parameter: float,
    current_state: Array,
    current_parameter: float,
    *,
    step_length: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[Array, float, float, bool]:
    """Advance one root with an augmented state/parameter corrector."""

    previous = jnp.concatenate(
        (jnp.asarray(previous_state, dtype=float), jnp.asarray([previous_parameter]))
    )
    current = jnp.concatenate(
        (jnp.asarray(current_state, dtype=float), jnp.asarray([current_parameter]))
    )
    secant = current - previous
    secant_norm = jnp.linalg.norm(secant)
    if not bool(jnp.isfinite(secant_norm)) or float(secant_norm) == 0.0:
        norm = float(jnp.linalg.norm(residual(current_state, current_parameter)))
        return current_state, current_parameter, norm, False
    tangent = secant / secant_norm
    predicted = current + max(float(step_length), 1.0e-12) * tangent
    value = predicted

    def augmented(vector: Array) -> Array:
        state = vector[:-1]
        parameter = vector[-1]
        return jnp.concatenate(
            (
                jnp.ravel(residual(state, parameter)),
                jnp.asarray([jnp.dot(tangent, vector - predicted)]),
            )
        )

    for _ in range(max_iterations):
        error = augmented(value)
        norm = float(jnp.linalg.norm(error))
        if norm <= tolerance:
            state = value[:-1]
            parameter = float(value[-1])
            return state, parameter, float(jnp.linalg.norm(residual(state, parameter))), True
        matrix = jax.jacfwd(augmented)(value)
        step = jnp.linalg.lstsq(matrix, -error, rcond=1.0e-12)[0]
        if not bool(jnp.all(jnp.isfinite(step))):
            break
        accepted = False
        scale = 1.0
        for _ in range(14):
            trial = value + scale * step
            trial_norm = float(jnp.linalg.norm(augmented(trial)))
            if trial_norm < norm and jnp.isfinite(trial_norm):
                value = trial
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    state = value[:-1]
    parameter = float(value[-1])
    norm = float(jnp.linalg.norm(residual(state, parameter)))
    return state, parameter, norm, norm <= tolerance


def _deduplicate(values: list[float]) -> tuple[float, ...]:
    return tuple(dict.fromkeys(values))


def _turning_point_candidates(
    points: list[BranchPoint],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Classify converged parameter-direction reversals on the branch."""

    ignition: list[float] = []
    extinction: list[float] = []
    for before, middle, after in zip(points, points[1:], points[2:], strict=False):
        if not (before.converged and middle.converged and after.converged):
            continue
        incoming = middle.parameter - before.parameter
        outgoing = after.parameter - middle.parameter
        if incoming > 0.0 and outgoing < 0.0:
            ignition.append(middle.parameter)
        elif incoming < 0.0 and outgoing > 0.0:
            extinction.append(middle.parameter)
    return _deduplicate(ignition), _deduplicate(extinction)


def continue_branch(
    residual: ResidualCallback,
    parameter_values: Array | list[float] | tuple[float, ...],
    initial_state: Array,
    *,
    jacobian: JacobianCallback | None = None,
    tolerance: float = 1.0e-8,
    max_iterations: int = 100,
    turning_singular_value: float = 1.0e-6,
    pseudo_arclength: bool = True,
) -> ContinuationResult:
    """Continue roots of ``residual(state, parameter) == 0``.

    Damped Newton follows the supplied parameter grid while the branch is
    regular.  Near a singular Jacobian, or after a fixed-parameter correction
    fails, continuation switches to a true pseudo-arclength predictor-corrector
    over the augmented ``(state, parameter)`` vector.  Once activated, the
    augmented continuation remains active so the parameter is free to reverse
    direction through a fold.
    """

    parameters = tuple(float(value) for value in parameter_values)
    if not parameters:
        raise ValueError("parameter_values must not be empty")
    current = jnp.asarray(initial_state, dtype=float)
    solve_tolerance = _effective_tolerance(current, tolerance)
    points: list[BranchPoint] = []
    used_arc = False
    arc_active = False
    for parameter in parameters:
        use_arc = False
        converged = False
        norm = float("inf")
        resolved_parameter = parameter

        can_use_arc = pseudo_arclength and len(points) >= 2 and points[-1].converged
        previous_is_singular = (
            points
            and points[-1].minimum_singular_value is not None
            and points[-1].minimum_singular_value < turning_singular_value
        )
        if can_use_arc and (arc_active or previous_is_singular):
            use_arc = True
        else:
            current, norm, converged = _newton_point(
                residual,
                current,
                parameter,
                tolerance=solve_tolerance,
                max_iterations=max_iterations,
                jacobian=jacobian,
            )
            use_arc = can_use_arc and not converged

        if use_arc:
            previous_point = points[-2]
            current_point = points[-1]
            secant_length = float(
                jnp.linalg.norm(
                    jnp.concatenate(
                        (
                            current_point.state - previous_point.state,
                            jnp.asarray([current_point.parameter - previous_point.parameter]),
                        )
                    )
                )
            )
            current, resolved_parameter, norm, converged = _pseudo_arclength_point(
                residual,
                previous_point.state,
                previous_point.parameter,
                current_point.state,
                current_point.parameter,
                step_length=secant_length,
                tolerance=solve_tolerance,
                max_iterations=max_iterations,
            )
            arc_active = converged
            used_arc = True

        stable, leading, minimum_singular = _stability(
            residual, current, resolved_parameter, jacobian
        )
        points.append(
            BranchPoint(
                parameter=resolved_parameter,
                state=current,
                residual_norm=norm,
                converged=converged,
                dynamically_stable=stable,
                leading_eigenvalue=leading,
                minimum_singular_value=minimum_singular,
                used_pseudo_arclength=use_arc,
            )
        )

    ignition, extinction = _turning_point_candidates(points)
    candidates = sorted(set(ignition + extinction))
    intervals = tuple(
        (left, right) for left, right in zip(candidates[::2], candidates[1::2], strict=False)
    )
    return ContinuationResult(
        points=tuple(points),
        ignition_candidates=ignition,
        extinction_candidates=extinction,
        hysteresis_intervals=intervals,
        used_pseudo_arclength=used_arc,
    )


def normalized_cycle_difference(
    previous: Array, current: Array, *, epsilon: float = 1.0e-30
) -> Array:
    """Return ``||current - previous|| / max(||previous||, epsilon)``."""

    previous = jnp.asarray(previous)
    current = jnp.asarray(current)
    if previous.shape != current.shape:
        raise ValueError("cycle states must have matching shapes")
    return cast(
        Array,
        jnp.linalg.norm(current - previous) / jnp.maximum(jnp.linalg.norm(previous), epsilon),
    )


def cycles_converged(
    previous: Array, current: Array, *, tolerance: float = 1.0e-8, epsilon: float = 1.0e-30
) -> bool | Array:
    """Whether two successive cycle initial states have converged."""

    return cast(Array, normalized_cycle_difference(previous, current, epsilon=epsilon) <= tolerance)


def periodic_cycle_converged(
    cycle_initial_states: Array, *, tolerance: float = 1.0e-8, epsilon: float = 1.0e-30
) -> bool:
    """Check convergence using the final two saved cycle initial states."""

    values = jnp.asarray(cycle_initial_states)
    if values.ndim < 2 or values.shape[0] < 2:
        raise ValueError("cycle_initial_states must contain at least two states")
    return bool(cycles_converged(values[-2], values[-1], tolerance=tolerance, epsilon=epsilon))


__all__ = [
    "BranchPoint",
    "ContinuationResult",
    "continue_branch",
    "cycles_converged",
    "normalized_cycle_difference",
    "periodic_cycle_converged",
]
