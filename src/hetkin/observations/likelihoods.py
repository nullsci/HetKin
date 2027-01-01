"""Differentiable likelihood functions shared by observation operators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

Array = jax.Array


def _aligned(observed: Any, predicted: Any) -> tuple[Array, Array]:
    obs = jnp.asarray(observed, dtype=float)
    pred = jnp.asarray(predicted, dtype=float)
    if obs.shape != pred.shape:
        raise ValueError(
            f"observed and predicted must have identical shapes, got {obs.shape} and {pred.shape}"
        )
    return obs, pred


def _validate_scale(scale: Array, shape: tuple[int, ...]) -> Array:
    if scale.shape not in ((), shape):
        try:
            scale = jnp.broadcast_to(scale, shape)
        except ValueError as exc:
            raise ValueError(f"noise scale cannot broadcast to data shape {shape}") from exc
    if not isinstance(scale, jax.core.Tracer) and bool(jnp.any(scale <= 0)):
        raise ValueError("noise scale must be positive")
    return scale


def gaussian_log_likelihood(observed: Any, predicted: Any, standard_deviation: Any = 1.0) -> Array:
    obs, pred = _aligned(observed, predicted)
    sigma = _validate_scale(jnp.asarray(standard_deviation, dtype=float), obs.shape)
    residual = (obs - pred) / sigma
    return jnp.sum(-0.5 * (residual * residual + jnp.log(2.0 * jnp.pi * sigma * sigma)))


def relative_gaussian_log_likelihood(
    observed: Any, predicted: Any, relative_standard_deviation: Any = 0.05
) -> Array:
    obs, pred = _aligned(observed, predicted)
    relative = jnp.asarray(relative_standard_deviation, dtype=float)
    sigma = _validate_scale(relative * jnp.maximum(jnp.abs(pred), 1.0e-12), obs.shape)
    return gaussian_log_likelihood(obs, pred, sigma)


def student_t_log_likelihood(
    observed: Any, predicted: Any, scale: Any = 1.0, degrees_of_freedom: float = 4.0
) -> Array:
    obs, pred = _aligned(observed, predicted)
    if degrees_of_freedom <= 0.0:
        raise ValueError("degrees_of_freedom must be positive")
    scale_array = _validate_scale(jnp.asarray(scale, dtype=float), obs.shape)
    standardized = (obs - pred) / scale_array
    nu = jnp.asarray(degrees_of_freedom, dtype=float)
    constant = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)
    constant -= 0.5 * jnp.log(nu * jnp.pi) + jnp.log(scale_array)
    return jnp.sum(constant - (nu + 1.0) / 2.0 * jnp.log1p(standardized**2 / nu))


def lognormal_log_likelihood(observed: Any, predicted: Any, standard_deviation: Any = 0.1) -> Array:
    obs, pred = _aligned(observed, predicted)
    if not isinstance(obs, jax.core.Tracer) and bool(jnp.any(obs <= 0)):
        raise ValueError("lognormal observations must be positive")
    if not isinstance(pred, jax.core.Tracer) and bool(jnp.any(pred <= 0)):
        raise ValueError("lognormal predictions must be positive")
    sigma = _validate_scale(jnp.asarray(standard_deviation, dtype=float), obs.shape)
    log_obs = jnp.log(obs)
    log_pred = jnp.log(pred)
    return jnp.sum(
        -0.5 * (((log_obs - log_pred) / sigma) ** 2 + jnp.log(2.0 * jnp.pi * sigma**2)) - log_obs
    )


def poisson_log_likelihood(observed: Any, predicted: Any) -> Array:
    obs, pred = _aligned(observed, predicted)
    if not isinstance(obs, jax.core.Tracer):
        if bool(jnp.any(obs < 0)):
            raise ValueError("Poisson observations must be non-negative")
        if not bool(jnp.all(obs == jnp.round(obs))):
            raise ValueError("Poisson observations must be integer counts")
    if not isinstance(pred, jax.core.Tracer) and bool(jnp.any(pred <= 0)):
        raise ValueError("Poisson predictions must be positive")
    return jnp.sum(obs * jnp.log(pred) - pred - gammaln(obs + 1.0))


def calibrated_covariance_log_likelihood(observed: Any, predicted: Any, covariance: Any) -> Array:
    obs, pred = _aligned(observed, predicted)
    residual = (obs - pred).reshape(-1)
    matrix = jnp.asarray(covariance, dtype=float)
    if matrix.shape != (residual.size, residual.size):
        raise ValueError(
            "calibrated covariance must have shape "
            f"({residual.size}, {residual.size}), got {matrix.shape}"
        )
    _, logdet = jnp.linalg.slogdet(matrix)
    if not isinstance(matrix, jax.core.Tracer) and (
        not bool(jnp.allclose(matrix, matrix.T)) or bool(jnp.any(jnp.linalg.eigvalsh(matrix) <= 0))
    ):
        raise ValueError("calibrated covariance must be symmetric positive definite")
    quadratic = residual @ jnp.linalg.solve(matrix, residual)
    return jnp.asarray(-0.5 * (quadratic + logdet + residual.size * jnp.log(2.0 * jnp.pi)))


def no_noise_log_likelihood(observed: Any, predicted: Any) -> Array:
    obs, pred = _aligned(observed, predicted)
    if (
        not isinstance(obs, jax.core.Tracer)
        and not isinstance(pred, jax.core.Tracer)
        and not bool(jnp.array_equal(obs, pred))
    ):
        raise ValueError("no-noise observations must exactly match predictions")
    return jnp.asarray(0.0)


def log_likelihood(observed: Any, predicted: Any, noise: Any = "gaussian") -> Array:
    """Dispatch a likelihood by name, mapping, or schema-like noise object."""
    if isinstance(noise, str):
        kind, config = noise.lower(), {}
    elif isinstance(noise, Mapping):
        config = dict(noise)
        kind = str(config.pop("kind", config.pop("type", "gaussian"))).lower()
    else:
        kind = str(getattr(noise, "kind", "gaussian")).lower().split(".")[-1]
        config = {
            key: getattr(noise, key)
            for key in (
                "standard_deviation",
                "relative_standard_deviation",
                "degrees_of_freedom",
                "covariance",
            )
            if hasattr(noise, key) and getattr(noise, key) is not None
        }
    if kind in {"gaussian", "normal"}:
        return gaussian_log_likelihood(
            observed, predicted, config.get("standard_deviation", config.get("scale", 1.0))
        )
    if kind in {"relative_gaussian", "relative"}:
        return relative_gaussian_log_likelihood(
            observed,
            predicted,
            config.get("relative_standard_deviation", config.get("scale", 0.05)),
        )
    if kind in {"student_t", "student-t", "studentt"}:
        return student_t_log_likelihood(
            observed,
            predicted,
            config.get("scale", config.get("standard_deviation", 1.0)),
            config.get("degrees_of_freedom", config.get("df", 4.0)),
        )
    if kind == "lognormal":
        return lognormal_log_likelihood(
            observed, predicted, config.get("standard_deviation", config.get("scale", 0.1))
        )
    if kind == "poisson":
        return poisson_log_likelihood(observed, predicted)
    if kind in {"calibrated", "covariance"}:
        covariance = config.get("covariance")
        if covariance is None:
            raise ValueError("calibrated noise requires covariance")
        return calibrated_covariance_log_likelihood(observed, predicted, covariance)
    if kind in {"none", "no_noise", "exact"}:
        return no_noise_log_likelihood(observed, predicted)
    raise ValueError(f"unsupported observation noise kind {kind!r}")


__all__ = [
    "calibrated_covariance_log_likelihood",
    "gaussian_log_likelihood",
    "log_likelihood",
    "lognormal_log_likelihood",
    "no_noise_log_likelihood",
    "poisson_log_likelihood",
    "relative_gaussian_log_likelihood",
    "student_t_log_likelihood",
]
