#!/usr/bin/env python3
"""Time-autocorrelation and mean-squared-displacement analysis for lattice KMC.

**Experimental** post-processing utilities for KMC measurement analysis
(kmos/MonteCoffee-style correlation analysis).  These functions are pure
data analysis: they never touch the KMC event loop and only consume arrays
that have already been recorded (see :mod:`hetkin.lattice.traces`).

Implemented:

- :func:`time_autocorrelation` / :func:`time_autocorrelations` — normalized
  time autocorrelation function computed with the Wiener-Khinchin FFT trick
  (jit- and vmap-friendly).
- :func:`mean_squared_displacement` — MSD of tracer positions vs. lag, used
  for diffusion analysis.
- :func:`diffusion_coefficient` — linear fit ``MSD(t) = 2 * ndim * D * t``.

The physical checks this module is designed to support:

- On a 1D ring of ``L`` sites with a single tracer hopping at rate ``r`` per
  direction, the site-occupancy autocorrelation of a fixed site decays as
  ``C(t) = (P(t) - 1/L) / (1 - 1/L)`` with the finite-ring return probability

  .. math:: P(t) = \\frac{1}{L}\\sum_k \\exp\\left(-2r\\left(1-\\cos\\frac{2\\pi k}{L}\\right)t\\right)

- The tracer MSD grows as ``MSD(t) = 2 * r * a^2 * t`` (``a`` = lattice
  spacing), i.e. ``D = r * a^2`` in 1D.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "CorrelationResult",
    "DiffusionFit",
    "diffusion_coefficient",
    "mean_squared_displacement",
    "time_autocorrelation",
    "time_autocorrelations",
]


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    """Normalized time autocorrelation function of a single signal.

    Attributes
    ----------
    lags:
        1-D array of integer lags (0, 1, ..., max_lag).
    acf:
        Centered, variance-normalized autocorrelation, ``acf[0] == 1``.
    n_samples:
        Length of the input signal.
    """

    lags: jax.Array
    acf: jax.Array
    n_samples: int


@dataclass(frozen=True, slots=True)
class DiffusionFit:
    """Diffusion coefficient extracted from an MSD curve.

    Attributes
    ----------
    diffusion_coefficient:
        ``D = slope / (2 * ndim)`` in units of ``spacing^2 / time``.
    slope:
        Least-squares slope of MSD vs. time over the fitted lag window.
    intercept:
        Least-squares intercept (should be near zero for diffusive motion).
    r_squared:
        Coefficient of determination of the linear fit.
    n_points:
        Number of points used in the fit.
    """

    diffusion_coefficient: float
    slope: float
    intercept: float
    r_squared: float
    n_points: int


@jax.jit
def _acf_core(signal: jax.Array) -> jax.Array:
    """Wiener-Khinchin FFT autocorrelation (biased estimator, normalized).

    Pads the signal with zeros to length ``2N`` so the circular
    autocorrelation of the padded signal equals the linear autocorrelation of
    the original for lags ``0..N-1``.  The centered signal is used and the
    result is normalized so that ``acf[0] == 1``.
    """
    centered = signal - jnp.mean(signal)
    n = centered.shape[0]
    padded = jnp.concatenate([centered, jnp.zeros(n)])
    spectrum = jnp.fft.rfft(padded)
    corr = jnp.fft.irfft(spectrum * jnp.conj(spectrum))[:n]
    acf = corr / n
    return jnp.where(acf[0] > 0.0, acf / acf[0], jnp.full_like(acf, jnp.nan))


def time_autocorrelation(signal: Any, *, max_lag: int | None = None) -> CorrelationResult:
    """Normalized time autocorrelation of a 1-D signal via FFT.

    Parameters
    ----------
    signal:
        1-D real-valued array; the signal is centered internally.
    max_lag:
        Maximum lag to return (inclusive).  ``None`` returns all ``N - 1``
        lags.

    Returns
    -------
    CorrelationResult with ``acf[0] == 1``.  For a (near-)constant signal the
    ACF is undefined and filled with NaN.

    Notes
    -----
    The core is ``jax.jit``-ed and is ``jax.vmap``-friendly; use
    :func:`time_autocorrelations` for batched signals.  This is pure
    post-processing and never touches a KMC event loop.
    """
    x = jnp.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {x.shape}")
    n = x.shape[0]
    if n < 2:
        raise ValueError(f"signal needs at least 2 samples, got {n}")
    acf = _acf_core(x)
    max_lag = n - 1 if max_lag is None else int(max_lag)
    max_lag = max(0, min(max_lag, n - 1))
    return CorrelationResult(
        lags=jnp.arange(0, max_lag + 1, dtype=jnp.int32),
        acf=acf[: max_lag + 1],
        n_samples=n,
    )


def time_autocorrelations(signals: Any, *, max_lag: int | None = None) -> CorrelationResult:
    """Time autocorrelation for a batch of signals (``jax.vmap`` over rows).

    Parameters
    ----------
    signals:
        2-D array of shape ``(n_signals, n_samples)``.
    max_lag:
        Maximum lag to return (inclusive); ``None`` returns all lags.

    Returns
    -------
    CorrelationResult whose ``acf`` field has shape ``(n_signals, max_lag + 1)``.
    """
    batch = jnp.asarray(signals, dtype=float)
    if batch.ndim != 2:
        raise ValueError(f"signals must be 2-D, got shape {batch.shape}")
    n = batch.shape[1]
    if n < 2:
        raise ValueError(f"signals need at least 2 samples, got {n}")
    acf_batch = jax.vmap(_acf_core)(batch)
    max_lag = n - 1 if max_lag is None else int(max_lag)
    max_lag = max(0, min(max_lag, n - 1))
    return CorrelationResult(
        lags=jnp.arange(0, max_lag + 1, dtype=jnp.int32),
        acf=acf_batch[:, : max_lag + 1],
        n_samples=n,
    )


def _msd_single_tracer(traj: jax.Array, max_lag: int) -> jax.Array:
    """MSD of one tracer trajectory as a function of index lag."""
    return jnp.stack(
        [
            jnp.mean(jnp.sum((traj[tau:] - traj[:-tau]) ** 2, axis=1))
            for tau in range(1, max_lag + 1)
        ]
    )


def mean_squared_displacement(
    positions: Any, *, spacing: float = 1.0, max_lag: int | None = None
) -> tuple[jax.Array, jax.Array]:
    """Mean squared displacement of tracer positions vs. index lag.

    Parameters
    ----------
    positions:
        Tracer positions as ``(n_tracers, n_samples, ndim)`` (a plain
        ``(n_samples, ndim)`` array is treated as a single tracer; a 1-D
        array is treated as a single tracer in 1-D).
    spacing:
        Lattice spacing in physical units (positions are multiplied by it).
    max_lag:
        Maximum lag (inclusive); ``None`` returns all ``n_samples - 1`` lags.

    Returns
    -------
    msd : jax.Array
        Mean squared displacement, shape ``(n_tracers, max_lag)`` (or
        ``(max_lag,)`` for a single tracer).
    lags : jax.Array
        Index lags, shape ``(max_lag,)``.

    Notes
    -----
    The per-tracer computation is vectorized/vmap-parallel over tracers.
    For a 1D ring of ``L`` sites with a tracer hopping at rate ``r`` per
    direction and spacing ``a``, the MSD grows as ``2 * r * a^2 * t``;
    keep ``max_lag`` small enough that the RMS displacement stays below the
    periodic image distance (``L * a / 2``) to avoid wrap-around bias.
    """
    arr = jnp.asarray(positions, dtype=float) * float(spacing)
    if arr.ndim == 1:
        arr = arr[:, None]  # single tracer in 1-D
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"positions must be 1-D, 2-D or 3-D, got shape {arr.shape}")
    n_tracers, n_samples, _ndim = arr.shape
    if n_samples < 2:
        raise ValueError(f"positions need at least 2 samples, got {n_samples}")
    max_lag = n_samples - 1 if max_lag is None else int(max_lag)
    max_lag = max(1, min(max_lag, n_samples - 1))
    msd = jax.vmap(lambda traj: _msd_single_tracer(traj, max_lag))(arr)
    if n_tracers == 1:
        return msd[0], jnp.arange(1, max_lag + 1, dtype=jnp.int32)
    return msd, jnp.arange(1, max_lag + 1, dtype=jnp.int32)


def diffusion_coefficient(
    msd: Any,
    times: Any,
    *,
    ndim: int,
    lag_start: int = 1,
    lag_end: int | None = None,
) -> DiffusionFit:
    """Diffusion coefficient from the linear regime of an MSD curve.

    Fits ``MSD(t) = 2 * ndim * D * t`` by least squares over the lag window
    ``[lag_start, lag_end)``.

    Parameters
    ----------
    msd:
        1-D MSD array indexed by lag (``msd[0]`` is the MSD at lag 1).
    times:
        1-D array of the mean time elapsed at each lag (same length as
        ``msd``); e.g. the mean of ``t_{k+lag} - t_k`` over the trajectory.
    ndim:
        Spatial dimensionality of the tracer motion.
    lag_start, lag_end:
        Lag window (inclusive start, exclusive end) for the linear fit.
    """
    msd_arr = np.asarray(msd, dtype=float).ravel()
    times_arr = np.asarray(times, dtype=float).ravel()
    if msd_arr.shape != times_arr.shape:
        raise ValueError("msd and times must have the same length")
    lag_end = len(msd_arr) if lag_end is None else int(lag_end)
    y = msd_arr[lag_start:lag_end]
    x = times_arr[lag_start:lag_end]
    if len(y) < 2:
        raise ValueError("linear fit needs at least 2 points in the lag window")
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return DiffusionFit(
        diffusion_coefficient=float(slope / (2.0 * int(ndim))),
        slope=float(slope),
        intercept=float(intercept),
        r_squared=r_squared,
        n_points=len(y),
    )
