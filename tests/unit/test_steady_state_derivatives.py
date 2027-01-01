"""Numerical tests of dual stopping, residual projection, stability and implicit derivatives."""

from __future__ import annotations

import dataclasses

from helpers import (
    arrhenius,
    build_catalytic_cycle_model,
    build_langmuir_model,
    reverse_arrhenius,
)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hetkin.analysis import (
    adjoint_corrected_fd,
    degree_rate_control,
    kinetic_stability_analysis,
    kinetic_stability_eigenvalues,
    leading_stability_rate,
    project_displaced_residual,
)
from hetkin.core.units import K_B_EV
from hetkin.inference import (
    ChannelObservationModel,
    ExperimentProtocol,
    InferenceProblem,
    ObservableSpec,
    implicit_residual_jacobian,
)
from hetkin.meanfield._log_ratio_solver import (
    equilibrated_linear_solve,
    make_log_ratio_core,
    z_to_coverages,
)
from hetkin.meanfield._steady_solvers import _log_ratio_site_groups

# ---------------------------------------------------------------------------
# Dual stopping
# ---------------------------------------------------------------------------


def _langmuir_kwargs(**overrides: float) -> dict[str, float]:
    kwargs = dict(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    kwargs.update(overrides)
    return kwargs


def test_dual_stopping_status_fields_and_legacy_toggle() -> None:
    """Default status exposes both stopping quantities; None restores legacy."""
    model = build_langmuir_model(**_langmuir_kwargs())
    theta, status = model.solve_steady_state_coverages_with_status()
    assert bool(status.converged)
    assert float(status.scaled_residual) <= 1.0
    assert status.newton_step_norm is not None
    assert float(status.newton_step_norm) <= 1.0e-8
    assert status.vacant_coverages is not None
    assert status.log_ratios is not None

    theta_legacy, status_legacy = model.solve_steady_state_coverages_with_status(
        step_tolerance=None
    )
    assert bool(status_legacy.converged)
    assert status_legacy.newton_step_norm is not None
    assert float(status_legacy.newton_step_norm) <= 1.0e-8
    np.testing.assert_allclose(np.asarray(theta), np.asarray(theta_legacy), rtol=0.0, atol=1e-12)

    # A loose step tolerance stops on the flux test exactly as the legacy rule.
    _, status_loose = model.solve_steady_state_coverages_with_status(step_tolerance=1.0e6)
    assert int(status_loose.iterations) == int(status_legacy.iterations)
    assert float(status_loose.newton_step_norm) == pytest.approx(
        float(status_legacy.newton_step_norm), rel=1e-9, abs=1e-30
    )

    # The status-less variant accepts the keyword too, and the internal
    # 5-tuple stays a 5-tuple.
    theta_plain = model.solve_steady_state_coverages(step_tolerance=None)
    np.testing.assert_allclose(np.asarray(theta_plain), np.asarray(theta), rtol=0.0, atol=1e-12)
    internal = model._solve_steady_state_coverages_with_iterations()
    assert isinstance(internal, tuple) and len(internal) == 5

    # newton_step_norm is a normal pytree field of the traced status.
    theta_t, status_t = jax.jit(
        lambda temp: model.solve_steady_state_coverages_with_status(temperature=temp)
    )(jnp.asarray(500.0))
    assert bool(status_t.converged)
    assert float(status_t.newton_step_norm) <= 1.0e-8
    np.testing.assert_allclose(np.asarray(theta_t), np.asarray(theta), atol=1e-12)


def test_dual_stopping_continues_past_flux_only_certified_state() -> None:
    """A near-saturated slow-mode state passes the flux test but has a unit Newton step.

    The synthetic balance has constant gross flux ``S = 1`` and a slow linear
    drift ``F = 1e-10 (z - z_target)`` at a near-saturated surface
    (``theta_* ~ 2.8e-10``): at ``z = z_target + 1`` the flux-scaled residual
    is 0.31 (<= 1) while the undamped Newton step is exactly 1.  This is the
    False convergence (flux test passes, state not yet
    relaxed); the legacy flux-only rule accepts it, the dual rule steps to the
    root and certifies that.
    """
    group_ids = jnp.zeros((2,), dtype=jnp.int32)
    z_target = jnp.asarray([21.0, 14.0])
    eps = 1.0e-10
    gross = jnp.asarray([1.0, 1.0])

    def rate_terms(theta_ads, theta_vac, temperature, gas_pressures, parameters):
        del temperature, gas_pressures, parameters
        z = jnp.log(jnp.maximum(theta_ads, 1e-300) / jnp.maximum(theta_vac, 1e-300))
        return eps * (z - z_target), gross

    def active_fn(gas_pressures):
        del gas_pressures
        return jnp.ones((2,), dtype=bool)

    z0 = (z_target + 1.0)[None, :]
    kwargs = dict(
        rate_terms_fn=rate_terms,
        active_fn=active_fn,
        group_ids=group_ids,
        n_groups=1,
        row_term_counts=jnp.asarray([2.0, 2.0]),
        tolerance=1.0e-10,
    )

    legacy = make_log_ratio_core(**kwargs, step_tolerance=None)(
        z0, jnp.asarray(750.0), jnp.asarray([1.0]), None
    )
    assert bool(legacy.converged)  # flux-only false positive
    assert float(legacy.rho) <= 1.0
    assert float(legacy.newton_step_norm) == pytest.approx(1.0, rel=1e-5)
    np.testing.assert_allclose(np.asarray(legacy.z), np.asarray(z0[0]), atol=1e-9)
    assert int(legacy.iterations) == 0

    dual = make_log_ratio_core(**kwargs, step_tolerance=1.0e-8)(
        z0, jnp.asarray(750.0), jnp.asarray([1.0]), None
    )
    assert bool(dual.converged)
    assert float(dual.rho) <= 1.0
    assert float(dual.newton_step_norm) <= 1.0e-8
    np.testing.assert_allclose(np.asarray(dual.z), np.asarray(z_target), atol=1e-9)
    assert int(dual.iterations) == 1
    assert float(dual.theta_vac[0]) < 1.0e-8  # the state is genuinely near-saturated


def test_dual_stopping_near_saturated_langmuir_solution() -> None:
    """Strongly-bound Langmuir surface (vacancy ~1e-9) converges under dual test."""
    kwargs = _langmuir_kwargs(prefactor=1.0e13, reverse_prefactor=1.0e3)
    model = build_langmuir_model(**kwargs)
    theta, status = model.solve_steady_state_coverages_with_status()
    assert bool(status.converged)
    assert float(status.scaled_residual) <= 1.0
    assert float(status.newton_step_norm) <= 1.0e-8
    vacancy = float(np.asarray(status.vacant_coverages)[0])
    assert vacancy < 1.0e-8
    k_f_p = arrhenius(1.0e13, 0.0, 500.0) * 0.1
    k_r = reverse_arrhenius(1.0e3, 0.0, 500.0)
    assert vacancy == pytest.approx(k_r / (k_f_p + k_r), rel=1e-6)
    assert float(theta[0]) == pytest.approx(1.0 - vacancy, rel=1e-9)

    legacy_theta, legacy_status = model.solve_steady_state_coverages_with_status(
        step_tolerance=None
    )
    assert bool(legacy_status.converged)
    np.testing.assert_allclose(np.asarray(theta), np.asarray(legacy_theta), rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Residual projection in logarithmic vacancy coordinates
# ---------------------------------------------------------------------------


def _cycle_problem():
    return build_catalytic_cycle_model()


def test_project_displaced_residual_first_order_identity() -> None:
    """R equals the first-order observable change of one undamped Newton step."""
    model = _cycle_problem()
    theta, status = model.solve_steady_state_coverages_with_status()
    assert bool(status.converged)
    active = jnp.asarray(status.active_mask)
    group_ids, n_groups = _log_ratio_site_groups(model)
    group_ids_j = jnp.asarray(group_ids)

    # A displaced state moderately off the root (|dz| = 0.02 in the first
    # coordinate): R is the leading term of L(z) - L(z - J^{-1} F).
    z = jnp.asarray(status.log_ratios).at[0].add(0.02)

    projection = project_displaced_residual(
        model,
        log_ratios=z,
        parameters=model.parameters,
        temperature=500.0,
        target_reaction="A_rxn",
        active_mask=active,
    )
    assert isinstance(float(projection), float)
    assert float(projection) == projection.projection
    assert projection.adjoint_residual < 1.0e-10
    assert np.all(np.isfinite(projection.theta_ads))
    assert projection.vacant_coverages.shape == (model.n_adsorbates,)
    assert np.asarray(projection.active_mask).tolist() == np.asarray(active).tolist()

    def _state(zz):
        return z_to_coverages(zz, active, group_ids_j, n_groups, closed=False)

    def _flux(zz):
        th, tv = _state(zz)
        return model.surface_source_terms(th, theta_vacant=tv)

    def _log_rate(zz):
        th, tv = _state(zz)
        rate = model.net_rates_array(th, theta_vacant=tv)[1]
        return jnp.log(jnp.abs(rate) + 1.0e-300)

    jacobian = jax.jacfwd(_flux)(z)
    residual = _flux(z)
    step, _cond = equilibrated_linear_solve(jacobian, -residual, active)
    z_new = z + step
    one_newton_change = float(_log_rate(z) - _log_rate(z_new))
    # Leading-order identity: R = L(z) - L(z - J^{-1}F) + O(||F||^2).
    assert one_newton_change == pytest.approx(projection.projection, rel=2.0e-3)
    assert projection.newton_step_norm == pytest.approx(float(jnp.max(jnp.abs(step))), rel=1e-9)

    # At the root itself the residual (and hence R) vanishes.
    at_root = project_displaced_residual(
        model,
        log_ratios=status.log_ratios,
        parameters=model.parameters,
        temperature=500.0,
        target_reaction="A_rxn",
        active_mask=active,
    )
    assert abs(at_root.projection) < 1.0e-10


def test_project_displaced_residual_corrects_finite_difference() -> None:
    """g_FD - d(R) recovers the implicit adjoint derivative."""
    model = _cycle_problem()
    theta, status = model.solve_steady_state_coverages_with_status()
    assert bool(status.converged)
    h = 1.0e-5
    pairs = []
    for sign in (1.0, -1.0):
        perturbed = dataclasses.replace(
            model.parameters,
            base_activation_energy=model.parameters.base_activation_energy.at[1].add(sign * h),
        )
        theta_p, status_p = model.solve_steady_state_coverages_with_status(
            initial_guess=theta, parameters=perturbed
        )
        assert bool(status_p.converged)
        rate_p = model.net_rates_array(
            theta_p,
            parameters=perturbed,
            temperature=500.0,
            theta_vacant=status_p.vacant_coverages,
        )[1]
        projection = project_displaced_residual(
            model,
            log_ratios=status_p.log_ratios,
            parameters=perturbed,
            temperature=500.0,
            target_reaction="A_rxn",
            active_mask=status_p.active_mask,
        )
        pairs.append((float(jnp.log(jnp.abs(rate_p))), projection))

    fd = adjoint_corrected_fd(pairs[0][0], pairs[1][0], pairs[0][1], pairs[1][1], step=h)
    assert fd.corrected == pytest.approx(fd.raw - fd.defect, rel=1e-14, abs=1e-30)
    drc = degree_rate_control(model, target_reaction="A_rxn")
    implicit = -drc["A_rxn"] / (K_B_EV * 500.0)
    assert fd.corrected == pytest.approx(implicit, rel=1.0e-6)

    with pytest.raises(ValueError):
        adjoint_corrected_fd(1.0, 1.0, 0.0, 0.0, step=0.0)


# ---------------------------------------------------------------------------
# Site-conserving kinetic stability
# ---------------------------------------------------------------------------


def test_kinetic_stability_analytic_langmuir_rate() -> None:
    """For Langmuir adsorption alpha = -(k_f p + k_r) exactly."""
    kwargs = _langmuir_kwargs()
    model = build_langmuir_model(**kwargs)
    theta, status = model.solve_steady_state_coverages_with_status()
    alpha = leading_stability_rate(model, theta=theta, theta_vacant=status.vacant_coverages)
    k_f_p = arrhenius(1.0e4, 0.0, 500.0) * 0.1
    k_r = reverse_arrhenius(1.0e3, 0.0, 500.0)
    assert alpha == pytest.approx(-(k_f_p + k_r), rel=1e-12)

    eigenvalues = kinetic_stability_eigenvalues(
        model, log_ratios=status.log_ratios, active_mask=status.active_mask
    )
    assert eigenvalues.shape == (1,)
    assert eigenvalues[0].real == pytest.approx(alpha, rel=1e-14)
    assert abs(eigenvalues[0].imag) < 1e-30


def test_kinetic_stability_matches_coverage_coordinate_jacobian() -> None:
    """H equals dF_i/dtheta_j - dF_i/dtheta_* (the pt_spectra definition)."""
    model = _cycle_problem()
    theta, status = model.solve_steady_state_coverages_with_status()
    theta0 = np.asarray(theta, dtype=float)
    vac0 = float(np.asarray(status.vacant_coverages)[0])

    analysis = kinetic_stability_analysis(
        model, log_ratios=status.log_ratios, active_mask=status.active_mask
    )

    # Independent coverage-coordinate Jacobian at the same state.
    def _flux(theta_ads, vac):
        return model.surface_source_terms(theta_ads, theta_vacant=jnp.asarray([vac]))

    jac_theta = jax.jacfwd(_flux, argnums=0)(jnp.asarray(theta0), vac0)
    jac_vac = jax.jacfwd(lambda v: _flux(jnp.asarray(theta0), v))(vac0)
    h_direct = np.asarray(jac_theta) - np.asarray(jac_vac)[:, None]
    np.testing.assert_allclose(analysis.jacobian, h_direct, rtol=1e-7, atol=1e-8)
    assert analysis.alpha == pytest.approx(float(np.max(h_direct)), rel=1e-7)
    assert analysis.stable == bool(analysis.alpha < 0.0)
    assert analysis.theta_ads.shape == (model.n_adsorbates,)
    assert analysis.vacant_coverages.shape == (1,)

    # A finite-difference coverage Jacobian (vacancy adjusted through the
    # site balance) reproduces the same H.
    delta = 1.0e-6
    f_plus = np.asarray(
        model.surface_source_terms(
            jnp.asarray([theta0[0] + delta]), theta_vacant=jnp.asarray([vac0 - delta])
        )
    )
    f_minus = np.asarray(
        model.surface_source_terms(
            jnp.asarray([theta0[0] - delta]), theta_vacant=jnp.asarray([vac0 + delta])
        )
    )
    h_fd = (f_plus - f_minus) / (2.0 * delta)
    np.testing.assert_allclose(analysis.jacobian[:, 0], h_fd, rtol=1e-6, atol=1e-4)


def test_kinetic_stability_eigenvalues_are_sorted_and_stable() -> None:
    """Eigenvalues are complex, sorted by descending real part; alpha < 0."""
    model = _cycle_problem()
    theta, status = model.solve_steady_state_coverages_with_status()
    eigenvalues = kinetic_stability_eigenvalues(
        model, theta=theta, theta_vacant=status.vacant_coverages
    )
    assert np.iscomplexobj(eigenvalues)
    assert np.all(np.diff(eigenvalues.real) <= 1e-9)
    alpha = leading_stability_rate(model, theta=theta, theta_vacant=status.vacant_coverages)
    assert alpha == pytest.approx(float(np.max(eigenvalues.real)), rel=1e-14)
    assert alpha < 0.0


# ---------------------------------------------------------------------------
# Forward-mode implicit residual Jacobian
# ---------------------------------------------------------------------------


def _inference_problem() -> InferenceProblem:
    model = build_catalytic_cycle_model(
        k_ads=1.0e4, k_des=1.0e3, k_rxn=5.0e3, temperature_k=500.0, p_a_bar=0.1
    )
    theta = model.solve_steady_state_coverages(gas_partial_pressures={"A": 0.1, "B": 0.0})
    rates = model.net_rates_array(theta, gas_partial_pressures={"A": 0.1, "B": 0.0})
    observation = ChannelObservationModel(
        observables=(
            ObservableSpec(name="theta_A", kind="coverage", target="A*"),
            ObservableSpec(name="TOF", kind="rate", target="A_rxn"),
        )
    )
    data = {"theta_A": float(theta[0]), "TOF": float(rates[1])}
    noise = {"theta_A": 1.0e-3, "TOF": 1.0e-3 * abs(float(rates[1])) + 1.0e-9}
    return InferenceProblem(
        model=model,
        protocol=ExperimentProtocol(
            temperature_k=500.0, gas_partial_pressures={"A": 0.1, "B": 0.0}
        ),
        observation=observation,
        data=data,
        noise_std=noise,
        parameter_slots=("prefactor_log[0]", "prefactor_log[1]"),
    )


def test_implicit_residual_jacobian_matches_finite_differences() -> None:
    """N_res x N_p Jacobian of the standardized residual vector vs FD."""
    problem = _inference_problem()
    vector = problem.reference_vector() + np.array([0.05, -0.05])
    jacobian = implicit_residual_jacobian(problem, vector)
    assert jacobian.shape == (2, 2)
    assert np.all(np.isfinite(jacobian))

    observed = np.array([problem.data[name] for name in problem.observation.names()])
    noise = np.array([problem.noise_std[name] for name in problem.observation.names()])

    def _residual(v: np.ndarray) -> np.ndarray:
        prediction = np.asarray(problem.predict_observables(jnp.asarray(v)), dtype=float)
        return (prediction - observed) / noise

    step = 1.0e-5
    finite = np.zeros_like(jacobian)
    for i in range(vector.shape[0]):
        plus = vector.copy()
        plus[i] += step
        minus = vector.copy()
        minus[i] -= step
        finite[:, i] = (_residual(plus) - _residual(minus)) / (2.0 * step)
    np.testing.assert_allclose(jacobian, finite, rtol=1e-5, atol=1e-6)

    # Gaussian gradient identity: dL/dp = -J_r^T r.
    r = _residual(vector)
    gradient = problem.log_likelihood_gradient(vector)
    np.testing.assert_allclose(gradient, -(jacobian.T @ r), rtol=1e-8, atol=1e-10)

    # The method wrapper returns the same Jacobian.
    np.testing.assert_array_equal(problem.implicit_residual_jacobian(vector), jacobian)


def test_implicit_residual_jacobian_accepts_custom_residual_vector() -> None:
    """A non-default residual vector (coverage residual) is chained correctly."""
    problem = _inference_problem()
    vector = problem.reference_vector() + np.array([0.03, -0.02])

    def _coverage_residual(theta_ads, theta_vacant, prediction, parameters):
        del theta_vacant, prediction, parameters
        return jnp.asarray([theta_ads[0] - 0.3, (theta_ads[0] - 0.3) ** 2])

    jacobian = implicit_residual_jacobian(problem, vector, residual_fn=_coverage_residual)
    assert jacobian.shape == (2, 2)
    step = 1.0e-5
    finite = np.zeros_like(jacobian)
    for i in range(vector.shape[0]):
        for sign in (1.0, -1.0):
            vv = vector.copy()
            vv[i] += sign * step
            theta_v = np.asarray(problem._solve_steady_state_root(jnp.asarray(vv))[0])
            value = np.array([theta_v[0] - 0.3, (theta_v[0] - 0.3) ** 2])
            finite[:, i] += sign * value / (2.0 * step)
    np.testing.assert_allclose(jacobian, finite, rtol=1e-6, atol=1e-9)
