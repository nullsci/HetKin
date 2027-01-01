"""Stable linear-Gaussian expected information gain objectives."""

from __future__ import annotations

from typing import cast

import numpy as np


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, 0.5 * (matrix + matrix.T))


def _logdet_psd(matrix: np.ndarray, jitter: float = 1e-12) -> float:
    """Return a finite log determinant for a symmetric PSD matrix."""
    matrix = _symmetrize(np.asarray(matrix, dtype=float))
    try:
        chol = np.linalg.cholesky(matrix)
        return float(2.0 * np.log(np.diag(chol)).sum())
    except np.linalg.LinAlgError:
        values = np.linalg.eigvalsh(matrix)
        return float(np.log(np.maximum(values, jitter)).sum())


def _precision(noise_covariance: np.ndarray, jitter: float) -> np.ndarray:
    covariance = _symmetrize(np.asarray(noise_covariance, dtype=float))
    if covariance.ndim == 0:
        covariance = covariance.reshape(1, 1)
    # Keep regularization scale-aware so small-TOF observables (noise_std < 1e-6)
    # are not flattened by an absolute 1e-12 variance floor.
    diag_scale = float(np.max(np.abs(np.diag(covariance)))) if covariance.size else 0.0
    eff_jitter = min(float(jitter), 1.0e-12 * diag_scale) if diag_scale > 0.0 else float(jitter)
    try:
        chol = np.linalg.cholesky(covariance + eff_jitter * np.eye(covariance.shape[0]))
        identity = np.eye(covariance.shape[0])
        solved = np.linalg.solve(chol, identity)
        return cast(np.ndarray, solved.T @ solved)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        inverse = np.where(values > eff_jitter, 1.0 / values, 0.0)
        return cast(np.ndarray, (vectors * inverse) @ vectors.T)


def linear_gaussian_eig(
    parameter_covariance: np.ndarray,
    jacobian: np.ndarray,
    noise_covariance: np.ndarray | None = None,
    *,
    noise_std: np.ndarray | float | None = None,
    jitter: float = 1e-12,
) -> float:
    """Compute ``0.5 logdet(I + Sigma_p J.T Sigma_eps^-1 J)``.

    Cholesky solves are used for positive-definite noise; eigenvalue clipping
    provides a deterministic fallback for singular or semidefinite inputs.
    The returned value is always finite for finite inputs.
    """
    prior = _symmetrize(np.asarray(parameter_covariance, dtype=float))
    jac = np.asarray(jacobian, dtype=float)
    if prior.ndim != 2 or prior.shape[0] != prior.shape[1]:
        raise ValueError("parameter_covariance must be square")
    if jac.ndim == 1:
        jac = jac[None, :]
    if jac.ndim != 2 or jac.shape[1] != prior.shape[0]:
        raise ValueError("jacobian must have one column per parameter")
    if noise_covariance is not None and noise_std is not None:
        raise ValueError("provide noise_covariance or noise_std, not both")
    if noise_covariance is None:
        if noise_std is None:
            noise_covariance = np.eye(jac.shape[0])
        else:
            std = np.asarray(noise_std, dtype=float)
            if std.ndim == 0:
                std = np.full(jac.shape[0], float(std))
            if std.shape != (jac.shape[0],):
                raise ValueError("noise_std must have one entry per observation")
            max_std = float(np.max(np.abs(std))) if std.size else 0.0
            std_floor = (
                min(float(np.sqrt(jitter)), 1.0e-6 * max_std)
                if max_std > 0.0
                else float(np.sqrt(jitter))
            )
            noise_covariance = np.diag(np.maximum(std, std_floor) ** 2)
    noise = np.asarray(noise_covariance, dtype=float)
    if noise.ndim == 0:
        noise = noise.reshape(1, 1)
    if noise.shape != (jac.shape[0], jac.shape[0]):
        raise ValueError("noise_covariance must be square with one row per observation")
    precision = _precision(noise, jitter)
    information = _symmetrize(jac.T @ precision @ jac)
    # det(I + Sigma_p F) = det(I + L.T F L) for Sigma_p = L L.T.
    try:
        root = np.linalg.cholesky(prior)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(prior)
        root = vectors @ np.diag(np.sqrt(np.maximum(values, 0.0)))
    argument = np.eye(prior.shape[0]) + root.T @ information @ root
    return max(0.0, 0.5 * _logdet_psd(argument, jitter))


def batch_information_gain(
    parameter_covariance: np.ndarray,
    jacobians: list[np.ndarray] | tuple[np.ndarray, ...],
    noise_covariances: list[np.ndarray] | tuple[np.ndarray, ...] | None = None,
    *,
    noise_std: list[np.ndarray | float] | None = None,
    additive: bool = False,
) -> float:
    """Evaluate EIG for a batch, optionally treating experiments jointly.

    ``additive=True`` returns the sum of individual EIG values.  The default
    uses the stacked likelihood and therefore accounts for correlated
    parameter directions across experiments.
    """
    if not jacobians:
        return 0.0
    if additive:
        values = []
        for index, jacobian in enumerate(jacobians):
            covariance = None if noise_covariances is None else noise_covariances[index]
            std = None if noise_std is None else noise_std[index]
            values.append(
                linear_gaussian_eig(parameter_covariance, jacobian, covariance, noise_std=std)
            )
        return float(np.sum(values))
    stacked = np.vstack([np.atleast_2d(value) for value in jacobians])
    if noise_covariances is None:
        noise = None
    else:
        sizes = [np.atleast_2d(value).shape[0] for value in jacobians]
        noise = np.zeros((sum(sizes), sum(sizes)), dtype=float)
        start = 0
        for size, covariance in zip(sizes, noise_covariances, strict=True):
            noise[start : start + size, start : start + size] = covariance
            start += size
    if noise_std is None:
        return linear_gaussian_eig(parameter_covariance, stacked, noise)
    std = np.concatenate(
        [
            np.broadcast_to(value, (size,))
            for value, size in zip(
                noise_std, [np.atleast_2d(v).shape[0] for v in jacobians], strict=True
            )
        ]
    )
    return linear_gaussian_eig(parameter_covariance, stacked, noise_std=std)


# Descriptive alias used by design notebooks.
expected_information_gain = linear_gaussian_eig

__all__ = ["batch_information_gain", "expected_information_gain", "linear_gaussian_eig"]
