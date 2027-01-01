"""Mechanism-discrimination objectives."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np


def _probabilities(values: np.ndarray, axis: int = -1, eps: float = 1e-15) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)):
        raise ValueError("probabilities must be finite")
    if np.any(array < 0.0):
        raise ValueError("probabilities must be non-negative")
    total = array.sum(axis=axis, keepdims=True)
    if np.any(total <= eps):
        raise ValueError("probability distributions must have positive support")
    return cast(np.ndarray, array / total)


def js_divergence(
    first: np.ndarray,
    second: np.ndarray,
    *,
    axis: int = -1,
    base: float = np.e,
    eps: float = 1e-15,
) -> float | np.ndarray:
    """Jensen-Shannon divergence for categorical distributions.

    Inputs are normalized along ``axis`` and zero-probability entries are
    handled without evaluating ``log(0)``.  The result is bounded by
    ``log(2)`` (natural logs) or one (base two).
    """
    p = _probabilities(first, axis, eps)
    q = _probabilities(second, axis, eps)
    if p.shape != q.shape:
        raise ValueError("categorical distributions must have matching shapes")
    midpoint = 0.5 * (p + q)

    def entropy(values: np.ndarray) -> np.ndarray:
        safe = np.where(values > eps, values, 1.0)
        return cast(
            np.ndarray,
            -np.sum(np.where(values > eps, values * np.log(safe), 0.0), axis=axis),
        )

    result = entropy(midpoint) - 0.5 * entropy(p) - 0.5 * entropy(q)
    if base != np.e:
        if base <= 0.0 or base == 1.0:
            raise ValueError("log base must be positive and different from one")
        result = result / np.log(base)
    result = np.maximum(result, 0.0)
    upper = np.log(2.0) if base == np.e else np.log(2.0) / np.log(base)
    result = np.minimum(result, upper)
    return float(result) if np.ndim(result) == 0 else result


def _log_normal(samples: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    dimension = mean.size
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, 1e-12)
    delta = samples - mean
    whitened = delta @ vectors
    quadratic = np.sum(whitened**2 / values, axis=-1)
    return cast(
        np.ndarray,
        -0.5 * (dimension * np.log(2.0 * np.pi) + np.log(values).sum() + quadratic),
    )


def gaussian_js_divergence(
    mean_first: np.ndarray,
    covariance_first: np.ndarray,
    mean_second: np.ndarray,
    covariance_second: np.ndarray,
    *,
    n_samples: int = 4096,
    seed: int = 0,
    base: float = np.e,
) -> float:
    """Estimate JS divergence between two Gaussian predictive distributions.

    JS for distinct Gaussians has no generally useful closed form.  Samples
    are drawn from both models and scored with a log-sum-exp mixture density;
    the seed makes the estimate reproducible.
    """
    mean_a = np.atleast_1d(np.asarray(mean_first, dtype=float))
    mean_b = np.atleast_1d(np.asarray(mean_second, dtype=float))
    cov_a = np.atleast_2d(np.asarray(covariance_first, dtype=float))
    cov_b = np.atleast_2d(np.asarray(covariance_second, dtype=float))
    if mean_a.shape != mean_b.shape or cov_a.shape != cov_b.shape:
        raise ValueError("Gaussian predictive distributions must have matching dimensions")
    if cov_a.shape != (mean_a.size, mean_a.size):
        raise ValueError("Gaussian covariance shape does not match mean")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(seed)
    samples_a = rng.multivariate_normal(mean_a, cov_a + 1e-12 * np.eye(mean_a.size), n_samples)
    samples_b = rng.multivariate_normal(mean_b, cov_b + 1e-12 * np.eye(mean_a.size), n_samples)
    log_a_a = _log_normal(samples_a, mean_a, cov_a)
    log_b_a = _log_normal(samples_a, mean_b, cov_b)
    log_a_b = _log_normal(samples_b, mean_a, cov_a)
    log_b_b = _log_normal(samples_b, mean_b, cov_b)
    mix_a = np.logaddexp(log_a_a, log_b_a) - np.log(2.0)
    mix_b = np.logaddexp(log_a_b, log_b_b) - np.log(2.0)
    result = 0.5 * np.mean(log_a_a - mix_a + log_b_b - mix_b)
    if base != np.e:
        if base <= 0.0 or base == 1.0:
            raise ValueError("log base must be positive and different from one")
        result /= np.log(base)
    return float(min(np.log(2.0) / (1.0 if base == np.e else np.log(base)), max(0.0, result)))


def predictive_js_divergence(
    predictive_first: Callable[..., np.ndarray],
    predictive_second: Callable[..., np.ndarray],
    candidate: object,
    *,
    distribution: str = "categorical",
    seed: int = 0,
    n_samples: int = 4096,
) -> float:
    """Compare two predictors returning categorical probabilities or samples.

    For ``distribution='categorical'`` predictors return probability vectors.
    For ``'samples'`` they return Monte-Carlo samples, which are compared with
    a histogram on a common finite support.  Empty histogram bins are safe.
    """
    raw_first = predictive_first(candidate)
    raw_second = predictive_second(candidate)
    if distribution == "gaussian":
        if not isinstance(raw_first, (tuple, list)) or not isinstance(raw_second, (tuple, list)):
            raise ValueError("gaussian predictors must return (mean, covariance)")
        if len(raw_first) != 2 or len(raw_second) != 2:
            raise ValueError("gaussian predictors must return (mean, covariance)")
        return gaussian_js_divergence(
            np.asarray(raw_first[0], dtype=float),
            np.asarray(raw_first[1], dtype=float),
            np.asarray(raw_second[0], dtype=float),
            np.asarray(raw_second[1], dtype=float),
            seed=seed,
            n_samples=n_samples,
        )
    first = np.asarray(raw_first, dtype=float)
    second = np.asarray(raw_second, dtype=float)
    if distribution == "categorical":
        return float(js_divergence(first, second))
    if distribution not in {"samples", "gaussian"}:
        raise ValueError("distribution must be categorical, samples, or gaussian")
    if first.size == 0 or second.size == 0:
        return 0.0
    combined = np.concatenate((first.ravel(), second.ravel()))
    bins = np.histogram_bin_edges(combined, bins=max(8, int(np.sqrt(combined.size))))
    if bins.size < 2:
        return 0.0
    p, _ = np.histogram(first.ravel(), bins=bins)
    q, _ = np.histogram(second.ravel(), bins=bins)
    return float(js_divergence(p.astype(float), q.astype(float)))


def mechanism_discrimination(
    predictor_first: Callable[..., np.ndarray],
    predictor_second: Callable[..., np.ndarray],
    candidate: object,
    *,
    distribution: str = "categorical",
    seed: int = 0,
    n_samples: int = 4096,
) -> float:
    """Return the predictive JS objective for a candidate experiment."""
    return predictive_js_divergence(
        predictor_first,
        predictor_second,
        candidate,
        distribution=distribution,
        seed=seed,
        n_samples=n_samples,
    )


__all__ = [
    "gaussian_js_divergence",
    "js_divergence",
    "mechanism_discrimination",
    "predictive_js_divergence",
]
