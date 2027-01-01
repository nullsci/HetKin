"""Small dependency-free Gaussian-process Bayesian optimization tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import erf, pi, sqrt
from typing import cast

import numpy as np


def _normal_cdf(value: np.ndarray | float) -> np.ndarray | float:
    array = np.asarray(value, dtype=float)
    result = np.vectorize(lambda x: 0.5 * (1.0 + erf(float(x) / sqrt(2.0))))(array)
    return float(result) if result.ndim == 0 else result


def _normal_pdf(value: np.ndarray | float) -> np.ndarray | float:
    result = np.exp(-0.5 * np.asarray(value, dtype=float) ** 2) / sqrt(2.0 * pi)
    return float(result) if np.ndim(result) == 0 else result


class GaussianProcessRegressor:
    """A compact RBF GP supporting noisy observations and stable prediction."""

    def __init__(
        self,
        *,
        length_scale: float | Sequence[float] = 1.0,
        signal_variance: float = 1.0,
        noise: float = 1e-6,
        jitter: float = 1e-10,
    ) -> None:
        if signal_variance <= 0.0 or noise < 0.0 or jitter <= 0.0:
            raise ValueError(
                "signal_variance must be positive; noise and jitter must be non-negative"
            )
        self.length_scale = np.asarray(length_scale, dtype=float)
        self.signal_variance = float(signal_variance)
        self.noise = float(noise)
        self.jitter = float(jitter)
        self.X = np.empty((0, 0), dtype=float)
        self.y = np.empty(0, dtype=float)
        self._alpha = np.empty(0, dtype=float)
        self._chol = np.empty((0, 0), dtype=float)

    def _kernel(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        scales = self.length_scale
        if scales.ndim == 0:
            scales = np.full(first.shape[1], float(scales))
        if scales.shape != (first.shape[1],) or np.any(scales <= 0.0):
            raise ValueError("length_scale must be positive and match feature dimension")
        distance = (first[:, None, :] - second[None, :, :]) / scales
        return cast(
            np.ndarray,
            self.signal_variance * np.exp(-0.5 * np.sum(distance**2, axis=-1)),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y must contain the same number of observations")
        if X.size == 0:
            raise ValueError("at least one training point is required")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("training data must be finite")
        self.X, self.y = X, y
        covariance = self._kernel(X, X) + (self.noise + self.jitter) * np.eye(X.shape[0])
        try:
            self._chol = np.linalg.cholesky(covariance)
            self._alpha = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, y))
        except np.linalg.LinAlgError:
            self._alpha = np.linalg.pinv(covariance) @ y
            self._chol = np.empty((0, 0))
        return self

    def predict(
        self, X: np.ndarray, *, return_std: bool = False, return_cov: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if self.X.size == 0:
            raise RuntimeError("fit must be called before predict")
        points = np.atleast_2d(np.asarray(X, dtype=float))
        cross = self._kernel(points, self.X)
        mean = cross @ self._alpha
        covariance = self._kernel(points, points)
        if self._chol.size:
            solved = np.linalg.solve(self._chol, cross.T)
            covariance = covariance - solved.T @ solved
        else:
            training_cov = self._kernel(self.X, self.X) + (self.noise + self.jitter) * np.eye(
                self.X.shape[0]
            )
            covariance = covariance - cross @ np.linalg.pinv(training_cov) @ cross.T
        covariance = 0.5 * (covariance + covariance.T)
        if return_cov:
            return mean, covariance
        if return_std:
            return mean, np.sqrt(np.maximum(np.diag(covariance), 0.0))
        return mean

    def add_observations(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
        points = np.atleast_2d(np.asarray(X, dtype=float))
        values = np.asarray(y, dtype=float).ravel()
        if self.X.size == 0:
            return self.fit(points, values)
        return self.fit(np.vstack((self.X, points)), np.concatenate((self.y, values)))


def expected_improvement(
    mean: np.ndarray, std: np.ndarray, best: float, *, xi: float = 0.01
) -> np.ndarray:
    """Expected improvement for maximization."""
    mean, std = np.asarray(mean, dtype=float), np.asarray(std, dtype=float)
    improvement = mean - best - xi
    standardized = np.divide(improvement, std, out=np.zeros_like(improvement), where=std > 0.0)
    result = improvement * _normal_cdf(standardized) + std * _normal_pdf(standardized)
    return np.where(std > 1e-14, result, np.maximum(improvement, 0.0))


def constrained_expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    best: float,
    *,
    constraints: np.ndarray | Sequence[np.ndarray] | None = None,
    constraint_probabilities: np.ndarray | Sequence[np.ndarray] | None = None,
    xi: float = 0.01,
) -> np.ndarray:
    """EI multiplied by constraint feasibility (margins or probabilities).

    ``constraints`` holds non-negative feasibility margins (or boolean masks):
    all rows must be ``>= 0`` (or ``True``).  Optional
    ``constraint_probabilities`` holds explicit feasibility probabilities in
    ``[0, 1]`` multiplied across constraints.
    """
    acquisition = expected_improvement(mean, std, best, xi=xi)
    if constraints is not None:
        raw = np.asarray(constraints)
        if raw.dtype == np.bool_:
            values = raw.astype(float)
            if values.ndim > 1:
                values = np.all(values, axis=0).astype(float)
        else:
            numeric = np.asarray(constraints, dtype=float)
            if numeric.ndim == 1:
                numeric = numeric[None, :]
            if numeric.shape[-1] != acquisition.size:
                raise ValueError("constraint predictions must match candidate count")
            values = np.all(numeric >= 0.0, axis=0).astype(float)
        acquisition = cast(np.ndarray, acquisition * values)
    if constraint_probabilities is not None:
        probs = np.asarray(constraint_probabilities, dtype=float)
        if probs.ndim == 1:
            probs = probs[None, :]
        if probs.shape[-1] != acquisition.size:
            raise ValueError("constraint probabilities must match candidate count")
        if not np.all(np.isfinite(probs) & (probs >= 0.0) & (probs <= 1.0)):
            raise ValueError("constraint probabilities must lie within [0, 1]")
        acquisition = cast(np.ndarray, acquisition * np.prod(probs, axis=0))
    return acquisition


def pareto_mask(values: np.ndarray, *, maximize: Sequence[bool] | None = None) -> np.ndarray:
    """Return non-dominated rows of an objective matrix."""
    array = np.atleast_2d(np.asarray(values, dtype=float))
    signs = (
        np.ones(array.shape[1]) if maximize is None else np.where(np.asarray(maximize), 1.0, -1.0)
    )
    transformed = array * signs
    dominated = np.zeros(array.shape[0], dtype=bool)
    for i in range(array.shape[0]):
        dominates = np.all(transformed >= transformed[i], axis=1) & np.any(
            transformed > transformed[i], axis=1
        )
        dominated[i] = bool(np.any(dominates))
    return ~dominated


def pareto_front(values: np.ndarray, *, maximize: Sequence[bool] | None = None) -> np.ndarray:
    """Return the non-dominated objective rows."""
    array = np.atleast_2d(np.asarray(values, dtype=float))
    return cast(np.ndarray, array[pareto_mask(array, maximize=maximize)])


def batch_bayesian_optimization(
    candidates: np.ndarray,
    X_observed: np.ndarray,
    y_observed: np.ndarray,
    *,
    batch_size: int = 1,
    constraints: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    pending: np.ndarray | None = None,
    seed: int = 0,
    gp: GaussianProcessRegressor | None = None,
    xi: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a deterministic, nonduplicate batch by constrained EI.

    Pending points are handled by local penalization in input space.  The
    returned tuple contains selected candidate rows and their acquisition
    values, in selection order.
    """
    del seed  # Selection is deterministic by contract; seed remains API metadata.
    points = np.atleast_2d(np.asarray(candidates, dtype=float))
    if batch_size <= 0 or batch_size > len(points):
        raise ValueError("batch_size must be between one and candidate count")
    model = gp or GaussianProcessRegressor(noise=1e-6)
    model.fit(X_observed, y_observed)
    mean, std = model.predict(points, return_std=True)
    best = float(np.max(y_observed))
    if constraints is None:
        margins = None
    elif callable(constraints):
        margins = np.asarray(constraints(points), dtype=float)
    else:
        margins = np.asarray(constraints, dtype=float)
    acquisition = constrained_expected_improvement(mean, std, best, constraints=margins, xi=xi)
    blocked = np.zeros(len(points), dtype=bool)
    for source in (pending,):
        if source is not None:
            pending_points = np.atleast_2d(source)
            matches = np.all(
                np.isclose(points[:, None, :], pending_points[None, :, :], atol=1e-12), axis=2
            )
            blocked |= np.any(matches, axis=1)
    selected: list[int] = []
    selected_scores: list[float] = []
    for _ in range(batch_size):
        score = acquisition.copy()
        score[blocked] = -np.inf
        index = int(np.argmax(score))
        if not np.isfinite(score[index]):
            raise ValueError("not enough feasible nonduplicate candidates")
        selected.append(index)
        selected_scores.append(float(score[index]))
        blocked[index] = True
        distance = np.linalg.norm(points - points[index], axis=1)
        acquisition *= 1.0 - np.exp(
            -0.5 * (distance / max(np.median(distance[distance > 0]), 1e-12)) ** 2
        )
    return points[selected], np.asarray(selected_scores)


select_batch = batch_bayesian_optimization

__all__ = [
    "GaussianProcessRegressor",
    "batch_bayesian_optimization",
    "constrained_expected_improvement",
    "expected_improvement",
    "pareto_front",
    "pareto_mask",
    "select_batch",
]
