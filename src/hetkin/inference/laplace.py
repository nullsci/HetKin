"""Robust Laplace posterior construction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class LaplaceResult:
    """Gaussian approximation and diagnostics around a mode."""

    mean: np.ndarray
    covariance: np.ndarray
    precision: np.ndarray
    eigenvalues: np.ndarray
    regularization: float
    diagnostics: dict[str, object] = field(default_factory=dict)

    @property
    def marginal_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self.covariance), 0.0))


def laplace_posterior(
    map_point: np.ndarray,
    hessian: np.ndarray | Callable[[np.ndarray], np.ndarray],
    *,
    regularization: float | None = None,
    min_eigenvalue: float | None = None,
) -> LaplaceResult:
    """Invert a symmetrized, regularized negative-log-posterior Hessian.

    Eigenvalue clipping is explicit in the returned diagnostics, avoiding a
    silent pseudo-inverse that could report non-PSD uncertainty. When
    ``regularization`` and ``min_eigenvalue`` are omitted, the floor scales
    with the matrix magnitude so slow-TOF systems are never swamped.
    """

    mean = np.asarray(map_point, dtype=float)
    raw = np.asarray(hessian(mean) if callable(hessian) else hessian, dtype=float)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] != mean.size:
        raise ValueError("hessian must be a square matrix matching map_point")
    symmetric = 0.5 * (raw + raw.T)
    raw_eigenvalues = np.linalg.eigvalsh(symmetric)
    matrix_scale = max(float(np.max(np.abs(symmetric))) if symmetric.size else 1.0, 1.0e-30)
    resolved_reg = matrix_scale * 1.0e-10 if regularization is None else float(regularization)
    resolved_min_ev = matrix_scale * 1.0e-10 if min_eigenvalue is None else float(min_eigenvalue)
    floor = max(resolved_reg, resolved_min_ev)
    values, vectors = np.linalg.eigh(symmetric)
    clipped = np.maximum(values, floor)
    precision = (vectors * clipped) @ vectors.T
    covariance = (vectors * (1.0 / clipped)) @ vectors.T
    covariance = 0.5 * (covariance + covariance.T)
    diagnostics = {
        "raw_eigenvalues": raw_eigenvalues.tolist(),
        "regularized_eigenvalues": clipped.tolist(),
        "n_clipped": int(np.sum(values < floor)),
        "condition_number": float(np.max(clipped) / np.min(clipped)),
        "hessian_psd": bool(np.all(raw_eigenvalues >= -1.0e-10 * matrix_scale)),
    }
    return LaplaceResult(
        mean=mean,
        covariance=covariance,
        precision=precision,
        eigenvalues=clipped,
        regularization=floor,
        diagnostics=diagnostics,
    )


__all__ = ["LaplaceResult", "laplace_posterior"]
