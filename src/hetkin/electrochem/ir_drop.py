"""Scalar uncompensated-resistance (iR-drop) coupling.

The area-specific resistance convention is used throughout: ``R_u`` has units
``ohm m^2`` when current density is in ``A m^-2``. The solved interfacial
potential therefore satisfies ``U_surface = U_applied - R_u j_total(U_surface)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class IRDropResult:
    """Result and diagnostics for one scalar iR-drop solve."""

    surface_potential_v: float
    applied_potential_v: float
    total_current_density_a_m2: float
    uncompensated_resistance_ohm_m2: float
    residual_v: float
    converged: bool
    iterations: int
    method: str


def _finite_difference_derivative(
    function: Callable[[float], float],
    value: float,
    relative_step: float,
) -> float:
    step = relative_step * max(1.0, abs(value))
    plus = float(function(value + step))
    minus = float(function(value - step))
    if not math.isfinite(plus) or not math.isfinite(minus):
        return math.nan
    return (plus - minus) / (2.0 * step)


def _find_bracket(
    residual: Callable[[float], float],
    center: float,
    initial_width: float,
    max_expansions: int,
) -> tuple[float, float] | None:
    width = max(initial_width, 1.0e-6)
    for _ in range(max_expansions):
        lower = center - width
        upper = center + width
        f_lower = residual(lower)
        f_upper = residual(upper)
        if math.isfinite(f_lower) and f_lower == 0.0:
            return lower, lower
        if math.isfinite(f_upper) and f_upper == 0.0:
            return upper, upper
        if math.isfinite(f_lower) and math.isfinite(f_upper) and f_lower * f_upper < 0.0:
            return lower, upper
        width *= 2.0
    return None


def solve_ir_drop(
    applied_potential_v: float,
    uncompensated_resistance_ohm_m2: float,
    total_current_density: Callable[[float], float],
    *,
    current_derivative: Callable[[float], float] | None = None,
    initial_surface_potential_v: float | None = None,
    bracket_v: tuple[float, float] | None = None,
    tolerance_v: float = 1.0e-10,
    max_iterations: int = 50,
    finite_difference_relative_step: float = 1.0e-6,
    max_bracket_expansions: int = 24,
) -> IRDropResult:
    """Solve the scalar iR equation with safeguarded Newton and bisection.

    Newton is attempted first. Non-finite currents/derivatives, a derivative
    that is too small, or a step leaving an available bracket trigger a finite
    bracket fallback. If no bracket is supplied, a symmetric one is expanded
    around the applied potential before iteration.
    """

    applied = float(applied_potential_v)
    resistance = float(uncompensated_resistance_ohm_m2)
    if resistance < 0.0:
        raise ValueError("uncompensated_resistance_ohm_m2 must be non-negative")
    if tolerance_v <= 0.0:
        raise ValueError("tolerance_v must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    def current(surface_potential: float) -> float:
        return float(total_current_density(float(surface_potential)))

    def residual(surface_potential: float) -> float:
        current_value = current(surface_potential)
        return surface_potential - applied + resistance * current_value

    if resistance == 0.0:
        current_value = current(applied)
        return IRDropResult(
            surface_potential_v=applied,
            applied_potential_v=applied,
            total_current_density_a_m2=current_value,
            uncompensated_resistance_ohm_m2=0.0,
            residual_v=0.0,
            converged=math.isfinite(current_value),
            iterations=0,
            method="zero_resistance",
        )

    normalized_bracket: tuple[float, float] | None = None
    if bracket_v is not None:
        lower, upper = sorted((float(bracket_v[0]), float(bracket_v[1])))
        f_lower = residual(lower)
        f_upper = residual(upper)
        if not math.isfinite(f_lower) or not math.isfinite(f_upper):
            raise ValueError("bracket endpoints must produce finite residuals")
        if abs(f_lower) <= tolerance_v:
            return IRDropResult(
                surface_potential_v=lower,
                applied_potential_v=applied,
                total_current_density_a_m2=current(lower),
                uncompensated_resistance_ohm_m2=resistance,
                residual_v=f_lower,
                converged=True,
                iterations=0,
                method="bracket_endpoint",
            )
        if abs(f_upper) <= tolerance_v:
            return IRDropResult(
                surface_potential_v=upper,
                applied_potential_v=applied,
                total_current_density_a_m2=current(upper),
                uncompensated_resistance_ohm_m2=resistance,
                residual_v=f_upper,
                converged=True,
                iterations=0,
                method="bracket_endpoint",
            )
        if f_lower * f_upper > 0.0:
            raise ValueError("bracket_v must straddle a root")
        normalized_bracket = (lower, upper)
    else:
        current_at_applied = current(applied)
        ir_drop_at_applied = resistance * current_at_applied
        width = (
            max(0.1, 2.0 * abs(ir_drop_at_applied) + 0.01)
            if math.isfinite(ir_drop_at_applied)
            else 0.1
        )
        normalized_bracket = _find_bracket(
            residual,
            applied,
            width,
            max_bracket_expansions,
        )

    surface = applied if initial_surface_potential_v is None else float(initial_surface_potential_v)
    if normalized_bracket is not None:
        lower, upper = normalized_bracket
        surface = min(max(surface, lower), upper)
    else:
        lower = upper = math.nan

    method = "newton"
    last_finite_surface = surface
    last_finite_residual = residual(surface)
    for iteration in range(1, max_iterations + 1):
        value = residual(surface)
        if math.isfinite(value):
            last_finite_surface = surface
            last_finite_residual = value
        if math.isfinite(value) and abs(value) <= tolerance_v:
            current_value = current(surface)
            return IRDropResult(
                surface_potential_v=surface,
                applied_potential_v=applied,
                total_current_density_a_m2=current_value,
                uncompensated_resistance_ohm_m2=resistance,
                residual_v=value,
                converged=True,
                iterations=iteration,
                method=method,
            )

        if normalized_bracket is not None and math.isfinite(value):
            f_lower = residual(lower)
            if f_lower * value <= 0.0:
                upper = surface
            else:
                lower = surface

        derivative_current = (
            float(current_derivative(surface))
            if current_derivative is not None
            else _finite_difference_derivative(
                current,
                surface,
                finite_difference_relative_step,
            )
        )
        derivative_residual = 1.0 + resistance * derivative_current
        use_newton = math.isfinite(value) and math.isfinite(derivative_residual)
        use_newton = use_newton and abs(derivative_residual) > 1.0e-14
        candidate = surface - value / derivative_residual if use_newton else math.nan
        if normalized_bracket is not None and (
            not math.isfinite(candidate) or candidate <= lower or candidate >= upper
        ):
            candidate = 0.5 * (lower + upper)
            method = "safeguarded_newton_bisection"
        elif not math.isfinite(candidate):
            method = "finite_fallback"
            break
        surface = candidate

    if normalized_bracket is not None:
        method = "bisection_fallback"
        for fallback_iteration in range(1, max_iterations + 1):
            surface = 0.5 * (lower + upper)
            value = residual(surface)
            if math.isfinite(value) and abs(value) <= tolerance_v:
                current_value = current(surface)
                return IRDropResult(
                    surface_potential_v=surface,
                    applied_potential_v=applied,
                    total_current_density_a_m2=current_value,
                    uncompensated_resistance_ohm_m2=resistance,
                    residual_v=value,
                    converged=True,
                    iterations=max_iterations + fallback_iteration,
                    method=method,
                )
            f_lower = residual(lower)
            if math.isfinite(value) and math.isfinite(f_lower) and f_lower * value <= 0.0:
                upper = surface
            else:
                lower = surface
            if abs(upper - lower) <= tolerance_v:
                break
        last_finite_surface = surface
        last_finite_residual = residual(surface)

    final_current = current(last_finite_surface)
    return IRDropResult(
        surface_potential_v=last_finite_surface,
        applied_potential_v=applied,
        total_current_density_a_m2=final_current,
        uncompensated_resistance_ohm_m2=resistance,
        residual_v=last_finite_residual,
        converged=math.isfinite(last_finite_residual) and abs(last_finite_residual) <= tolerance_v,
        iterations=max_iterations,
        method=method,
    )


def implicit_ir_drop_derivative(
    uncompensated_resistance_ohm_m2: float | jax.Array,
    current_derivative_wrt_surface: float | jax.Array,
    *,
    current_derivative_wrt_parameter: float | jax.Array = 0.0,
    applied_derivative_wrt_parameter: float | jax.Array = 1.0,
) -> jax.Array:
    """Differentiate the converged iR equation by the implicit function theorem.

    For a parameter ``p`` and residual
    ``F = U_s - U_a(p) + R_u j(U_s, p) = 0``, this returns
    ``dU_s/dp = (dU_a/dp - R_u partial_j/partial_p) /
    (1 + R_u partial_j/partial_U_s)``. The default is ``dU_s/dU_a``.
    The implementation uses only JAX array operations and can be used inside
    ``jit``, ``jvp``, or ``vjp`` code.
    """

    resistance = jnp.asarray(uncompensated_resistance_ohm_m2, dtype=float)
    dj_du = jnp.asarray(current_derivative_wrt_surface, dtype=float)
    dj_dp = jnp.asarray(current_derivative_wrt_parameter, dtype=float)
    dua_dp = jnp.asarray(applied_derivative_wrt_parameter, dtype=float)
    return (dua_dp - resistance * dj_dp) / (1.0 + resistance * dj_du)
