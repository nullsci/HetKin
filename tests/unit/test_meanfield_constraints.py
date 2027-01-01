import jax.numpy as jnp
import pytest

from hetkin.meanfield.constraints import (
    MultiSiteConstraintMap,
    inverse_softmax_coverages,
    softmax_coverages,
)


def test_softmax_round_trip() -> None:
    logits = jnp.asarray([2.0, -1.0, 0.5])
    coverages = softmax_coverages(logits)
    assert float(jnp.sum(coverages)) == pytest.approx(1.0)
    assert bool(jnp.all(coverages > 0.0))
    recovered = inverse_softmax_coverages(coverages)
    assert jnp.allclose(recovered, logits, atol=1.0e-5)


def test_multisite_map_is_feasible_and_reports_conservation() -> None:
    occupancy = jnp.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    constraint = MultiSiteConstraintMap(occupancy)
    coverages = constraint(jnp.asarray([-2.0, 0.5, 1.5]))
    diagnostics = constraint.diagnostics(coverages)
    assert constraint.feasible(coverages)
    assert bool(jnp.all(diagnostics.occupancy <= 1.0))
    assert diagnostics.residual.shape == (2,)
    assert constraint.nullspace_basis.shape == (3, 1)

    interior = jnp.asarray([0.2, 0.3, 0.1])
    coordinates = constraint.inverse(interior)
    assert bool(jnp.all(jnp.isfinite(coordinates)))
    assert jnp.allclose(constraint(coordinates), interior, rtol=1.0e-10, atol=1.0e-10)


def test_robust_steady_state_reports_dynamic_stability() -> None:
    from helpers import build_langmuir_model

    model = build_langmuir_model(
        prefactor=1.0e3,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.1,
        temperature_k=500.0,
        p_a_bar=0.2,
    )
    result = model.solve_steady_state(solver_method="robust", max_iterations=50)
    assert result.converged
    assert result.dynamically_stable is True
    assert result.leading_jacobian_eigenvalue is not None
    assert result.jacobian_rank == 1
