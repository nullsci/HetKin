"""Analytical benchmark: transient relaxation of single-site Langmuir adsorption.

For ``A + * <-> A*`` the coverage ODE is linear::

    dtheta/dt = k_f p_A (1 - theta) - k_r theta
               = k_f p_A - (k_f p_A + k_r) theta

with the exact solution::

    theta(t) = theta_eq + (theta_0 - theta_eq) * exp(-(k_f p_A + k_r) t)
    theta_eq = k_f p_A / (k_f p_A + k_r)

This validates the Diffrax transient integrator against a closed-form
exponential, including the relaxation rate constant (the sum of the forward and
reverse first-order rates), not just the endpoint.

Parameters are chosen to be *non-stiff* (relaxation time comparable to the
integration window) so the explicit integrator tracks the exponential accurately
without hitting its step budget. The suite runs in float64 (see ``conftest.py``),
which the solver's ``_EPS`` activity floor requires.
"""

from __future__ import annotations

from helpers import arrhenius, build_langmuir_model, reverse_arrhenius
import jax.numpy as jnp
import pytest

# Non-stiff parameter set: rate = k_f p_A + k_r ~ 1.5e4, relaxation ~ 6.7e-5 s.
_KF = 5.0e4  # forward prefactor (barrier 0)
_KR = 1.0e4  # reverse prefactor (barrier 0)
_TEMPERATURE = 500.0
_P_A = 0.1


def _rate_constants() -> tuple[float, float]:
    k_f = arrhenius(_KF, 0.0, _TEMPERATURE)
    k_r = reverse_arrhenius(_KR, 0.0, _TEMPERATURE)
    return k_f, k_r


def _model() -> object:
    return build_langmuir_model(
        prefactor=_KF,
        barrier_ev=0.0,
        reverse_prefactor=_KR,
        reverse_barrier_ev=0.0,
        temperature_k=_TEMPERATURE,
        p_a_bar=_P_A,
    )


def _exact(theta_0: float, t: float, k_f: float, k_r: float) -> float:
    theta_eq = (k_f * _P_A) / (k_r + k_f * _P_A)
    rate = k_f * _P_A + k_r
    return theta_eq + (theta_0 - theta_eq) * float(jnp.exp(-rate * t))


@pytest.mark.parametrize("theta_0", (0.0, 0.5))
@pytest.mark.parametrize("final_time", (1.0e-5, 1.0e-4))
def test_transient_matches_closed_form_exponential(theta_0: float, final_time: float) -> None:
    k_f, k_r = _rate_constants()
    model = _model()
    solution = model.integrate_transient(
        final_time=final_time,
        num_points=64,
        initial_coverages={"A*": theta_0},
        max_steps=65536,
    )
    times = jnp.asarray(solution.times)
    thetas = jnp.asarray(solution.adsorbate_coverages)[:, 0]

    # Compare the whole trajectory to the closed form (max abs error over time).
    exact = jnp.asarray([_exact(theta_0, float(t), k_f, k_r) for t in times])
    max_abs_err = float(jnp.max(jnp.abs(thetas - exact)))
    # The ODE is linear and non-stiff in this window; the integrator should track
    # the exponential to well within 0.1% of the coverage range.
    assert max_abs_err < 1.0e-4, f"max |theta - exact| = {max_abs_err:.3e}"

    # Endpoint must land on the closed form to tight tolerance.
    assert float(thetas[-1]) == pytest.approx(float(exact[-1]), abs=1.0e-6, rel=1.0e-5)


def test_transient_relaxation_rate_constant() -> None:
    """The decay constant must equal k_f p_A + k_r (not just the endpoint)."""
    k_f, k_r = _rate_constants()
    model = _model()
    theta_0 = 0.0
    final_time = 1.0e-4
    solution = model.integrate_transient(
        final_time=final_time,
        num_points=32,
        initial_coverages={"A*": theta_0},
        max_steps=65536,
    )
    theta_end = float(solution.adsorbate_coverages[-1, 0])
    theta_eq = (k_f * _P_A) / (k_r + k_f * _P_A)
    # From theta_0 = 0: theta(t) = theta_eq * (1 - exp(-rate t)).
    expected = theta_eq * (1.0 - float(jnp.exp(-(k_f * _P_A + k_r) * final_time)))
    assert theta_end == pytest.approx(expected, abs=1.0e-6, rel=1.0e-5)


def test_transient_converges_to_steady_state() -> None:
    """A long transient must relax to the same value as the steady-state solve."""
    k_f, k_r = _rate_constants()
    model = _model()
    # Relaxation time ~ 1/(k_f p_A + k_r); integrate ~15x that to reach steady.
    rate = k_f * _P_A + k_r
    final_time = 15.0 / rate
    solution = model.integrate_transient(
        final_time=final_time,
        num_points=128,
        initial_coverages={"A*": 0.0},
        max_steps=1_000_000,
    )
    theta_transient = float(solution.adsorbate_coverages[-1, 0])
    theta_steady = float(model.solve_steady_state_coverages()[0])
    assert theta_transient == pytest.approx(theta_steady, abs=1.0e-6, rel=1.0e-5)
