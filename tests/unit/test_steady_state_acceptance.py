"""Test scaled residuals, convergence and sensitivity to initial conditions."""

from __future__ import annotations

import math
from typing import Any

from helpers import build_langmuir_model
import jax
import jax.numpy as jnp
import pytest

from hetkin.core import (
    Reaction,
    ReactionEquation,
    ReactionTerm,
    Species,
    SpeciesRole,
    ThermoKineticParameters,
    build_reaction_network,
)
from hetkin.core._cache import BoundedIdentityCache
from hetkin.meanfield import MicrokineticModel
import hetkin.meanfield._batch_solvers as _batch_solvers
import hetkin.meanfield._steady_solvers as _steady_solvers
from hetkin.meanfield._steady_solvers import _scaled_residual_rho
from hetkin.meanfield.implicit_diff import implicit_root, implicit_root_with_diagnostics
from hetkin.meanfield.isotopes import IsotopeSwitchExperiment


def _trace_species_model() -> MicrokineticModel:
    """Langmuir adsorption whose steady coverage (~1e-11) has ~1e-17 flux.

    ``k_f * p_A = 1e-17`` and ``k_r = 1e-6`` give ``theta* = 1e-11`` with a
    gross flux ``S ~ 1e-17``: every rate term of the surface equation lies
    far below the default absolute tolerance, which is exactly the regime
    where the old absolute test accepted any coverage at all.
    """
    return build_langmuir_model(
        prefactor=1.0e-15,
        barrier_ev=0.0,
        reverse_prefactor=1.0e-6,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.01,
    )


def test_scaled_residual_rejects_false_root_and_accepts_true_root() -> None:
    """A trace-species coverage off by 1e3 fails rho; the true root passes.

    At the false point the absolute residual (~1e-17) is far below the old
    1e-10 tolerance — the state the old test would have accepted while the
    coverage is 1e3 times too large.
    """
    model = _trace_species_model()
    theta_true, status = model.solve_steady_state_coverages_with_status(max_iterations=200)
    reference = 1.0e-15 * 0.01 / 1.0e-6
    assert bool(status.converged), status.message
    assert abs(float(theta_true[0]) - reference) <= 0.5 * reference
    assert float(status.scaled_residual) <= 1.0

    theta_false = jnp.asarray([1.0e3 * reference])
    residual_false = model.surface_source_terms(theta_false)
    absolute_norm_false = float(jnp.linalg.norm(residual_false))
    rho_false = float(_scaled_residual_rho(model, theta_false, residual_false, tolerance=1.0e-10))
    residual_true = model.surface_source_terms(theta_true)
    rho_true = float(_scaled_residual_rho(model, theta_true, residual_true, tolerance=1.0e-10))
    # The old absolute criterion accepts the false root (this is the
    # regression being pinned); rho rejects it and accepts the true root.
    assert absolute_norm_false < 1.0e-10
    assert rho_false > 1.0
    assert rho_true <= 1.0


def test_high_flux_floor_solve_is_deterministic_eager_and_traced() -> None:
    """At the round-off floor the converged flag is deterministic, not luck.

    The 1e13-prefactor Langmuir model stalls at an absolute residual far
    above 1e-10 (the float64 floor), so the old absolute flag flipped with
    rounding; rho accepts it deterministically, identically on repeated
    eager calls and under ``jax.jit``.
    """
    model = build_langmuir_model(
        prefactor=1.0e13,
        barrier_ev=0.4,
        reverse_prefactor=1.0e13,
        reverse_barrier_ev=0.7,
        temperature_k=500.0,
        p_a_bar=1.0,
    )
    theta_a, status_a = model.solve_steady_state_coverages_with_status(initial_guess={"A*": 0.9})
    theta_b, status_b = model.solve_steady_state_coverages_with_status(initial_guess={"A*": 0.9})
    assert bool(status_a.converged)
    assert float(status_a.scaled_residual) <= 1.0
    assert float(status_a.residual_norm) > 1.0e-10  # genuinely at the floor
    assert jnp.array_equal(theta_a, theta_b)
    assert status_a.method == status_b.method

    def _jitted_solve(temp: jax.Array) -> tuple[jax.Array, jax.Array]:
        theta, _iterations, converged, _norm, _method = (
            model._solve_steady_state_coverages_with_iterations(temperature=temp)
        )
        return theta, converged

    solve_jit = jax.jit(_jitted_solve)
    theta_j1, conv_j1 = solve_jit(jnp.asarray(500.0))
    theta_j2, conv_j2 = solve_jit(jnp.asarray(500.0))
    assert bool(conv_j1) and bool(conv_j2)
    assert jnp.array_equal(theta_j1, theta_j2)


def test_auto_runs_log_ratio_core_without_ode_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``auto`` = the log-ratio core + homotopy; the ODE fallback is never consulted.

    The legacy ``auto`` chain (Newton -> PTC -> log-space -> wall-clock Diffrax
    ODE relaxation -> Newton polish) was removed: its wall-clock budget made
    results platform-dependent and it cannot run under ``jit``/``vmap``.  This
    pins the new contract: even with every legacy fallback stage rigged to
    fail, ``auto`` still converges through the log-ratio core, reports
    ``log_ptc_newton``, and never touches the ODE path.
    """
    model = build_langmuir_model(
        prefactor=1.0e13,
        barrier_ev=0.4,
        reverse_prefactor=1.0e13,
        reverse_barrier_ev=0.7,
        temperature_k=500.0,
        p_a_bar=1.0,
    )
    calls = {"newton": 0, "ptc": 0, "log": 0, "ode": 0}

    def fake_kernel_builder(m: MicrokineticModel, **_kwargs: Any) -> Any:
        calls["newton"] += 1

        def fake_kernel(
            th_init: jax.Array, p_in: Any, t_in: jax.Array, g_in: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            residual = float(jnp.linalg.norm(m.surface_source_terms(th_init)))
            return (
                jnp.asarray(th_init, dtype=float),
                jnp.asarray(3, dtype=jnp.int32),
                jnp.asarray(False),
                jnp.asarray(False),
                jnp.asarray(residual),
            )

        return fake_kernel

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("auto must not consult the legacy fallback machinery")

    original_ode = _batch_solvers._ode_steady_state_fallback

    def spy_ode(m: MicrokineticModel, theta_ads: jax.Array, **kwargs: Any):
        calls["ode"] += 1
        return original_ode(m, theta_ads, **kwargs)

    monkeypatch.setattr(_steady_solvers, "_build_eager_theta_newton_kernel", fake_kernel_builder)
    monkeypatch.setattr(_steady_solvers, "_run_jitted_ptc", forbidden)
    monkeypatch.setattr(_steady_solvers, "_solve_log_space_steady_state", forbidden)
    monkeypatch.setattr(_batch_solvers, "_ode_steady_state_fallback", spy_ode)

    theta, status = model.solve_steady_state_coverages_with_status(
        initial_guess={"A*": 0.9}, solver_method="auto", max_iterations=64
    )
    # The legacy theta-newton builder is only wired into the legacy
    # "newton" path, so it is never invoked here either.
    assert calls["newton"] == 0
    assert calls["ode"] == 0, "the default path must not use the wall-clock ODE fallback"
    assert bool(status.converged)
    assert status.method in {"log_ptc_newton", "log_ptc_newton_homotopy"}
    assert float(status.scaled_residual) <= 1.0
    assert 0.98 < float(theta[0]) < 1.0


def test_scaled_residual_eager_and_jit() -> None:
    model = build_langmuir_model(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    theta, status = model.solve_steady_state_coverages_with_status()
    assert bool(status.converged)
    # The log-ratio core races several structured cold starts; one of them
    # may already sit at the root, so a converged solve legitimately reports
    # zero iterations (the old theta-space Newton always spent >= 1).
    assert status.iterations >= 0
    assert isinstance(status.message, str) and status.message == ""
    assert status.residual_norm is not None and status.scaled_residual is not None
    # The log-ratio core fills its diagnostic fields.
    assert status.vacant_coverages is not None
    assert status.log_ratios is not None
    assert status.active_mask is not None
    assert status.equilibrated_condition_number is not None
    assert status.strict_scaled_residual is not None

    # rho on the status matches the standalone acceptance helper up to the
    # cancellation-floor jitter: F is a difference of nearly equal fluxes
    # (~500 vs ~500 here), so its last-ulp rounding -- and therefore rho,
    # which normalises that noise -- depends on the XLA instruction
    # scheduling of the jitted log-ratio core vs this eager re-evaluation.
    # Both are noise-level evaluations of the same state; pin them to a
    # 1e-5 absolute window (values themselves are ~1e-6).
    residual = model.surface_source_terms(theta)
    expected_rho = float(_scaled_residual_rho(model, theta, residual, tolerance=1.0e-10))
    assert float(status.scaled_residual) <= 1.0
    assert abs(float(status.scaled_residual) - expected_rho) <= 1.0e-5

    theta_t, status_t = jax.jit(
        lambda temp: model.solve_steady_state_coverages_with_status(temperature=temp)
    )(jnp.asarray(500.0))
    assert bool(status_t.converged)
    assert float(status_t.residual_norm) <= 1.0e-10
    assert float(status_t.scaled_residual) <= 1.0
    assert status_t.method == "log_ptc_newton"
    assert status_t.vacant_coverages is not None
    assert status_t.active_mask is not None
    assert jnp.allclose(jnp.asarray(theta_t), jnp.asarray(theta), atol=1.0e-12)


def test_statusless_solve_warns_only_when_unconverged() -> None:
    """solve_steady_state_coverages warns with both norms; silence when fine."""
    model = build_langmuir_model(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    with pytest.warns(RuntimeWarning, match="scaled residual rho"):
        theta = model.solve_steady_state_coverages(
            max_iterations=0, solver_method="newton", initial_guess={"A*": 0.9}
        )
    assert float(theta[0]) == pytest.approx(0.9)  # returned unchanged (compat)

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theta_ok = model.solve_steady_state_coverages()
    assert 0.0 < float(theta_ok[0]) < 1.0


def test_isotopes_freeze_refuses_unconverged_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SSITKA pre-switch steady state raises on an unconverged solve."""
    model = build_langmuir_model(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    experiment = IsotopeSwitchExperiment(
        model,
        label_species="A",
        label_element="A",
        composition={"A": {"A": 1}, "A*": {"A": 1}, "*": {}},
    )
    steady = experiment.steady_state()  # converged: no error
    assert float(jnp.sum(steady.adsorbate_coverages)) <= 1.0 + 1.0e-9

    from hetkin.meanfield._steady_solvers import ScaledSteadyStateSolveStatus

    def fake_solve(**_kwargs: Any) -> tuple[jax.Array, ScaledSteadyStateSolveStatus]:
        return (
            jnp.asarray([0.5]),
            ScaledSteadyStateSolveStatus(
                converged=False,
                residual_norm=1.0e-4,
                iterations=3,
                method="newton",
                scaled_residual=1.0e6,
            ),
        )

    monkeypatch.setattr(model, "solve_steady_state_coverages_with_status", fake_solve)
    with pytest.raises(RuntimeError, match="did not converge"):
        experiment.steady_state()


def test_implicit_root_gradient_is_exact_on_stiff_jacobian() -> None:
    """No unconditional Tikhonov shift: a stiff exact gradient stays exact.

    ``F(x, p) = 1e12 (x - p)`` has ``dx/dp = 1``; the old default 1e-8
    scale-regularization would bias the gradient by ~1e-8 relative.
    """

    def residual(state: jax.Array, parameter: jax.Array) -> jax.Array:
        return 1.0e12 * (state - parameter)

    def solved(parameter: jax.Array) -> jax.Array:
        return implicit_root(residual, jnp.asarray([0.0]), parameter)[0]

    gradient = jax.grad(solved)(jnp.asarray(3.0))
    assert float(gradient) == pytest.approx(1.0, abs=1.0e-10)


def test_implicit_root_pytree_parameters_under_jit_and_vmap() -> None:
    """Parameters may be pytrees; the primitive runs under jit and vmap."""

    def residual(state: jax.Array, parameter: jax.Array) -> jax.Array:
        return state**2 - parameter

    def solved(parameter: jax.Array) -> jax.Array:
        return implicit_root(residual, jnp.asarray([1.5]), parameter)[0]

    parameter = jnp.asarray(2.25)
    assert abs(float(solved(parameter)) - 1.5) < 1.0e-6
    assert float(jax.jit(jax.grad(solved))(parameter)) == pytest.approx(1.0 / 3.0, rel=1.0e-8)

    parameters = jnp.asarray([1.0, 2.25, 4.0])
    roots = jax.vmap(solved)(parameters)
    assert jnp.allclose(roots, jnp.sqrt(parameters), atol=1.0e-6)
    gradients = jax.vmap(jax.grad(solved))(parameters)
    assert jnp.allclose(gradients, 0.5 / jnp.sqrt(parameters), atol=1.0e-5)

    def residual_dict(state: jax.Array, prm: dict[str, jax.Array]) -> jax.Array:
        return prm["a"] * state + prm["b"]

    def loss(prm: dict[str, jax.Array]) -> jax.Array:
        root = implicit_root(residual_dict, jnp.asarray([1.0]), prm)[0]
        return jnp.sum(root**2)

    prm = {"a": jnp.asarray(2.0), "b": jnp.asarray(-6.0)}
    root = implicit_root(residual_dict, jnp.asarray([1.0]), prm)[0]
    assert abs(float(root) - 3.0) < 1.0e-6
    gradient_dict = jax.grad(loss)(prm)
    assert float(gradient_dict["a"]) == pytest.approx(-9.0, rel=1.0e-8)
    assert float(gradient_dict["b"]) == pytest.approx(-3.0, rel=1.0e-8)

    # jit over a pytree-parameter call as well
    jitted_root = jax.jit(lambda p: implicit_root(residual_dict, jnp.asarray([1.0]), p)[0])
    assert abs(float(jitted_root(prm)) - 3.0) < 1.0e-6


def test_implicit_root_singular_jacobian_is_damped_and_reported() -> None:
    """solve_ift_linear damps only at singularity; diagnostics report it.

    The rank-deficient residual ``F(s, p) = (s0 - s1 + p, s0 - s1 + p)``
    has an exactly singular Jacobian everywhere, so the Newton steps and
    the implicit gradient run through solve_ift_linear's damped branch and
    stay finite; the solution manifold ``s0 = s1 = -p`` is still reached.
    """

    def residual(state: jax.Array, parameter: jax.Array) -> jax.Array:
        delta = state[0] - state[1] + parameter[0]
        return jnp.asarray([delta, delta])

    state, diagnostics = implicit_root_with_diagnostics(
        residual, jnp.asarray([2.0, 0.0]), jnp.asarray([0.0])
    )
    assert bool(jnp.all(jnp.isfinite(state)))
    assert diagnostics.regularized  # Jacobian is exactly rank-deficient
    assert diagnostics.converged
    assert abs(float(state[0]) - float(state[1])) < 1.0e-6

    def solved(p: jax.Array) -> jax.Array:
        return implicit_root(residual, jnp.asarray([2.0, 0.0]), p)

    gradient = jax.grad(lambda p: jnp.sum(solved(p) ** 2))(jnp.asarray([0.0]))
    assert bool(jnp.all(jnp.isfinite(gradient)))
    # On the manifold s0 = s1 = -p the loss is 2 p^2, so dL/dp = 4 p -> 0 at p = 0.
    assert float(jnp.linalg.norm(gradient)) < 1.0e-4


def _closed_conservation_stub(closed: bool) -> Any:
    class _Stub:
        pass

    stub = _Stub()
    stub.n_adsorbates = 2
    stub._closed_site_conservation = closed
    stub._site_group_site_indices = () if closed else ((0,),)
    stub._adsorbate_group_ids = jnp.asarray([0, 0], dtype=jnp.int32)
    stub._numbers_x_to_theta = lambda x, mode: _steady_solvers._numbers_x_to_theta(
        stub, x, mode=mode
    )
    return stub


@pytest.mark.parametrize("mode", ["squared", "exponential"])
@pytest.mark.parametrize("closed", [True, False])
def test_numbers_dtheta_dx_matches_ad_including_closed_conservation(
    mode: str, closed: bool
) -> None:
    """The analytic numbers Jacobian equals AD of the parameterisation.

    ``_numbers_dtheta_dx`` previously ignored ``_closed_site_conservation``,
    whose squared map divides by ``sum x**2`` without the vacant ``+1``.
    """
    stub = _closed_conservation_stub(closed)
    x = jnp.asarray([0.7, -0.3])
    analytic = _steady_solvers._numbers_dtheta_dx(stub, x, mode=mode)
    reference = jax.jacfwd(lambda xv: _steady_solvers._numbers_x_to_theta(stub, xv, mode=mode))(x)
    assert jnp.allclose(analytic, reference, atol=1.0e-12)


def _two_site_model() -> MicrokineticModel:
    """Two independent site groups with one adsorption each (closed form)."""
    species = {
        "RU(top)": Species(name="RU(top)", role=SpeciesRole.SITE),
        "RU(bot)": Species(name="RU(bot)", role=SpeciesRole.SITE),
        "A_g": Species(name="A_g", role=SpeciesRole.GAS),
        "B_g": Species(name="B_g", role=SpeciesRole.GAS),
        "A(top)": Species(name="A(top)", role=SpeciesRole.SURFACE),
        "B(bot)": Species(name="B(bot)", role=SpeciesRole.SURFACE),
    }
    reactions = [
        Reaction(
            label="A_ads",
            reactants=("A_g", "RU(top)"),
            products=("A(top)",),
            activation_energy=0.0,
            pre_exponential=5.0e3,
            reversible=True,
            reverse_activation_energy=0.0,
            reverse_pre_exponential=5.0e3,
        ),
        Reaction(
            label="B_ads",
            reactants=("B_g", "RU(bot)"),
            products=("B(bot)",),
            activation_energy=0.0,
            pre_exponential=5.0e3,
            reversible=True,
            reverse_activation_energy=0.0,
            reverse_pre_exponential=5.0e3,
        ),
    ]

    def _equation(label: str, r: Any, p: Any) -> ReactionEquation:
        return ReactionEquation(
            label=label,
            reactants=tuple(ReactionTerm(species=s, coefficient=c) for s, c in r),
            products=tuple(ReactionTerm(species=s, coefficient=c) for s, c in p),
            reversible=True,
        )

    network = build_reaction_network(
        (
            _equation("A_ads", (("A_g", 1.0), ("RU(top)", 1.0)), (("A(top)", 1.0),)),
            _equation("B_ads", (("B_g", 1.0), ("RU(bot)", 1.0)), (("B(bot)", 1.0),)),
        ),
        species_order=("RU(top)", "RU(bot)", "A_g", "B_g", "A(top)", "B(bot)"),
    )
    params = ThermoKineticParameters(
        species_energies=jnp.zeros(6),
        prefactor_log=jnp.array([math.log(5.0e3), math.log(5.0e3)]),
        base_activation_energy=jnp.zeros(2),
        bep_alpha=jnp.zeros(2),
        coverage_interactions=jnp.zeros((2, 6)),
        reverse_prefactor_log=jnp.array([math.log(5.0e3), math.log(5.0e3)]),
        reverse_activation_energy=jnp.zeros(2),
    )
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        network=network,
        parameters=params,
        temperature=450.0,
        pressure_bar=1.0,
        gas_composition={"A_g": 0.3, "B_g": 0.7},
    )


@pytest.mark.parametrize("mode", ["squared", "exponential"])
def test_numbers_solver_multi_site_guess_respects_group_balances(mode: str) -> None:
    """A guess violating both site groups is feasibilised per group.

    The old global rescaling compressed both families by the total
    occupancy (0.8 + 0.8 -> per-group sums 0.45); the solve must still
    converge to the exact Langmuir root of each independent group.
    """
    model = _two_site_model()
    theta, _iterations, converged, _norm, method = model._solve_numbers_steady_state(
        initial_guess=jnp.asarray([0.8, 0.8]),
        max_iterations=200,
        mode=mode,
    )
    assert bool(converged), method
    assert float(theta[0]) == pytest.approx(0.3 / 1.3, abs=1.0e-6)
    assert float(theta[1]) == pytest.approx(0.7 / 1.7, abs=1.0e-6)


def test_newton_update_singular_two_by_two_step_is_finite() -> None:
    """A rank-deficient 2x2 theta system yields a finite guarded step."""

    class _SingularModel:
        n_adsorbates = 2

        def surface_source_terms(self, theta_ads: jax.Array, **_kwargs: Any) -> jax.Array:
            return jnp.asarray([theta_ads[0] - theta_ads[1], theta_ads[0] - theta_ads[1]])

        def _project_adsorbates(self, theta_ads: jax.Array) -> jax.Array:
            return jnp.asarray(theta_ads, dtype=float)

    theta = jnp.asarray([0.4, 0.2])
    _next_theta, residual = _steady_solvers._newton_update(_SingularModel(), theta)
    assert bool(jnp.all(jnp.isfinite(residual)))
    next_theta, _residual = _steady_solvers._newton_update(_SingularModel(), theta)
    assert bool(jnp.all(jnp.isfinite(next_theta)))


def test_batch_cache_key_distinguishes_thermo_and_pressure_mode() -> None:
    """Cached batch kernels key on thermo_models and pressure_mode."""
    model = build_langmuir_model(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    temperatures = [450.0, 500.0]
    pressures = [{"A": 0.2}, {"A": 0.5}]
    model.solve_steady_state_condition_batch(
        temperatures=temperatures,
        gas_partial_pressures=pressures,
        solver_method="newton",
    )
    cache = model._condition_batch_jit_cache
    assert isinstance(cache, BoundedIdentityCache)
    keys = list(cache._entries.keys())
    assert keys
    for key in keys:
        assert len(key) == 10
        assert key[-2:] == (False, model.pressure_mode)
        assert key[0] == "newton"
