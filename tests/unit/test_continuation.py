import jax.numpy as jnp
import pytest

from hetkin.meanfield.continuation import (
    continue_branch,
    cycles_converged,
    normalized_cycle_difference,
    periodic_cycle_converged,
)


def test_continuation_tracks_roots_and_stability() -> None:
    def residual(state: jnp.ndarray, parameter: float) -> jnp.ndarray:
        return state**3 - state + parameter

    result = continue_branch(
        residual,
        jnp.linspace(-0.2, 0.2, 9),
        jnp.asarray([0.2]),
        tolerance=1.0e-9,
    )
    assert len(result.points) == 9
    assert all(point.converged for point in result.points)
    assert all(point.minimum_singular_value is not None for point in result.points)
    assert any(point.dynamically_stable is True for point in result.points)


def test_continuation_crosses_fold_with_augmented_pseudo_arclength() -> None:
    def residual(state: jnp.ndarray, parameter: float) -> jnp.ndarray:
        return state**3 - state + parameter

    result = continue_branch(
        residual,
        jnp.linspace(0.30, 0.46, 17),
        jnp.asarray([0.8]),
        turning_singular_value=0.15,
        pseudo_arclength=True,
    )

    assert result.used_pseudo_arclength
    assert all(point.converged for point in result.points)
    arc_points = [point for point in result.points if point.used_pseudo_arclength]
    assert arc_points
    assert any(
        after.parameter < before.parameter
        for before, after in zip(arc_points, arc_points[1:], strict=False)
    )
    assert len(result.ignition_candidates) == len(set(result.ignition_candidates))
    assert len(result.extinction_candidates) == len(set(result.extinction_candidates))
    assert result.hysteresis_intervals == ()


def test_failed_continuation_points_are_not_classified_as_turning_points() -> None:
    def residual(state: jnp.ndarray, parameter: float) -> jnp.ndarray:
        return state**2 + parameter

    result = continue_branch(
        residual,
        (0.1, 0.2, 0.3),
        jnp.asarray([0.0]),
        max_iterations=1,
        pseudo_arclength=False,
    )

    assert not any(point.converged for point in result.points)
    assert result.ignition_candidates == ()
    assert result.extinction_candidates == ()
    assert result.hysteresis_intervals == ()


def test_periodic_cycle_convergence_uses_normalized_difference() -> None:
    previous = jnp.asarray([2.0, 1.0])
    current = jnp.asarray([2.0 + 1.0e-10, 1.0])
    assert float(normalized_cycle_difference(previous, current)) < 1.0e-8
    assert cycles_converged(previous, current)
    assert periodic_cycle_converged(jnp.stack([previous, current]))
    with pytest.raises(ValueError):
        normalized_cycle_difference(jnp.ones(2), jnp.ones(3))
