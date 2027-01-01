"""Guard real slow modes against false positive and false negative classifications."""

from __future__ import annotations

import itertools

from helpers import build_langmuir_model
import jax
import jax.numpy as jnp
from mpmath import mp
import numpy as np
import pytest

from hetkin.analysis import (
    kinetic_stability_analysis,
    kinetic_stability_eigenvalues,
    leading_stability_rate,
)
from hetkin.meanfield._spectrum import stability_spectrum
from hetkin.meanfield._transient_solvers import stability_diagnostics
from hetkin.meanfield.continuation import _stability


@pytest.mark.parametrize("power", [-500, 0, 500])
@pytest.mark.parametrize("sign", [-1, 1])
def test_nonnormal_pair_with_exact_dyadic_roots(power: int, sign: int) -> None:
    # Trace = -4h, determinant = 3h^2. Some binary64 builds spuriously
    # return +4.59e-8 for the stable pair at power zero.
    h = sign * 2.0**-33
    a = np.ldexp(np.array([[5 - h, -1], [25 + 10 * h, -5 - 3 * h]]), power)
    expected = np.ldexp(max(-h, -3 * h), power)
    for matrix in (a, a.T, a[::-1, ::-1]):
        result = stability_spectrum(matrix)
        assert result.precision_dps is not None
        assert result.alpha == pytest.approx(expected, rel=1e-12, abs=0.0)
        assert abs(result.alpha_binary64) <= result.screen_threshold


def test_nonnormal_pair_inside_a_larger_system() -> None:
    h = 2.0**-33
    a = np.diag([-3.0, -4.0, -1.0, -2.0])
    a[:2, :2] = [[5 - h, -1], [25 + 10 * h, -5 - 3 * h]]
    a[1, 2] = 2.0
    report = stability_spectrum(a)
    assert report.alpha == pytest.approx(-h, rel=1e-12, abs=0.0)
    assert report.precision_dps is not None


def test_regular_modes_keep_fast_path() -> None:
    for s in (-1, 1):
        result = stability_spectrum([[s, -2.0], [2.0, s]])
        assert result.precision_dps is None
        assert result.alpha == pytest.approx(s)


def test_balancing_amplifies_the_roundoff_scale() -> None:
    # Reduced S8 Fe-zeolite outlet matrix (698.4 K), rounded and sparsified.
    # Independent 70-digit reference for this 7x7 fixture. Some LAPACK builds
    # give +6.73 even though the original-matrix roundoff scale is only 0.0201.
    h = np.array(
        [
            [-7.87054e11, 0, 0, 0, 0, 619092, 0],
            [0, -6.21177e11, 0, 0, 0, 1007230, 0],
            [0, 0, -4.93491e10, 5.47333e8, 0, 0, 0],
            [0, 0, 4.93491e10, -7.68387e10, 0, 4204.82, 0],
            [0, -4.03823e11, 0, 0, -4.03824e11, -4.03823e11, -4.03823e11],
            [7.87054e11, 6.21176e11, 0, 7.62914e10, 0, -1630530, 0],
            [0, 0, 0, 0, 12.6443, 0, -0.162075],
        ]
    )
    original = h.copy()
    spectrum = stability_spectrum(h)
    assert spectrum.alpha == pytest.approx(-4.7996556778164265, rel=1e-12)
    assert spectrum.screen_threshold > 8 * len(h) * np.finfo(float).eps * np.linalg.norm(h, np.inf)
    assert spectrum.precision_dps == 90
    np.testing.assert_array_equal(h, original)


@pytest.mark.parametrize("alpha", [-1e-8, 1e-8])
def test_stiff_real_mode_in_both_directions(alpha: float) -> None:
    # The 2x2 block has trace = -1e17 - 1e-5 + alpha, determinant = -1e17 alpha.
    # The third mode accounts for a faster, but still slow, decay.
    matrix = np.array([[-1e17, 1e-5, 0.0], [1e17, -1e-5 + alpha, 0.0], [0.0, 0.0, -1.0]])
    with mp.workdps(23):
        for order in itertools.permutations(range(3)):
            result = stability_spectrum(matrix[np.ix_(order, order)])
            assert result.precision_dps == 90
            assert result.alpha == pytest.approx(alpha, rel=1e-10, abs=0.0)
            assert (result.eigenvalues.real == np.sort(result.eigenvalues.real)[::-1]).all()
            assert mp.dps == 23


@pytest.mark.parametrize("alpha", [-1e-8, 0.0, 1e-8])
def test_complex_pair_and_neutral_mode(alpha: float) -> None:
    matrix = np.array([[-1e17, 0, 0], [0, alpha, -2], [0, 2, alpha]])
    result = stability_spectrum(matrix)
    assert result.alpha == pytest.approx(alpha, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(np.sort(result.eigenvalues.imag), [-2, 0, 2])
    assert result.precision_dps is not None


def test_reject_nonfinite_or_unknown_precision() -> None:
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        stability_spectrum([[np.nan]])
    with pytest.raises(ValueError, match="precision"):
        stability_spectrum([[-1.0]], precision="not-a-mode")  # type: ignore[arg-type]
    assert stability_spectrum(np.empty((0, 0))).alpha == -np.inf


def test_raw_spectrum_keeps_double_precision_inside_jax_override() -> None:
    # A float32 conversion would round this value to exactly -1.
    target = -1 - 2.0**-37
    initial = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", False)
        result = stability_spectrum([[target]])
        assert not jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", initial)
    assert result.alpha_binary64 == target
    assert result.alpha == target
    assert result.precision_dps is None


def test_unresolved_sign_is_never_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    context = mp.clone()
    monkeypatch.setattr(mp, "clone", lambda: context)
    monkeypatch.setattr(context, "eig", lambda *args, **kwargs: [1 if context.dps == 90 else -1])
    with pytest.raises(FloatingPointError, match="unresolved"):
        stability_spectrum([[0.0]])


def test_public_auto_and_high_paths_agree_for_langmuir() -> None:
    model = build_langmuir_model(
        prefactor=1.0e4,
        barrier_ev=0.0,
        reverse_prefactor=1.0e3,
        reverse_barrier_ev=0.0,
        temperature_k=500.0,
        p_a_bar=0.1,
    )
    auto = kinetic_stability_analysis(model, theta=[0.5])
    high = kinetic_stability_analysis(model, theta=[0.5], precision="high")
    assert auto.precision_dps is None and high.precision_dps == 90
    assert auto.stable and high.stable
    assert auto.alpha_binary64 == auto.alpha == high.alpha
    assert auto.alpha == pytest.approx(-2000.0)
    assert leading_stability_rate(model, theta=[0.5], precision="high") == high.alpha
    np.testing.assert_allclose(
        kinetic_stability_eigenvalues(model, theta=[0.5], precision="high"), high.eigenvalues
    )


@pytest.mark.parametrize("alpha", [-1e-8, 1e-8])
def test_diagnostics_and_continuation_share_screen(alpha: float) -> None:
    matrix = jnp.array([[-1e17, 1e-5], [1e17, -1e-5 + alpha]])

    class LinearModel:
        n_adsorbates = 2

        def surface_source_terms(self, theta: jnp.ndarray, **kwargs: object) -> jnp.ndarray:
            return matrix @ theta

    state = jnp.zeros(2)
    diagnostics = stability_diagnostics(LinearModel(), state)  # type: ignore[arg-type]
    stable, rate, _ = _stability(lambda x, p: matrix @ x, state, 0.0, None)
    assert diagnostics["dynamically_stable"] is stable is (alpha < 0)
    assert rate == diagnostics["leading_jacobian_eigenvalue"]
    assert rate == pytest.approx(alpha, rel=1e-10, abs=0.0)
