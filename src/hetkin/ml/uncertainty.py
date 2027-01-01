#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Domain, ensemble, and interval uncertainty helpers for ML predictions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def domain_score_and_warnings(
    features: Mapping[str, float],
    feature_ranges: Mapping[str, tuple[float, float]],
) -> tuple[float, list[str]]:
    """Return a simple in-range score and feature-level OOD warnings."""

    if not feature_ranges:
        return 0.0, ["model artifact has no training feature ranges"]
    in_range = 0
    checked = 0
    warnings: list[str] = []
    for name, bounds in feature_ranges.items():
        checked += 1
        if name not in features:
            warnings.append(f"missing feature {name!r}; using model default 0.0")
            continue
        value = float(features[name])
        lower, upper = bounds
        if lower <= value <= upper:
            in_range += 1
            continue
        warnings.append(f"feature {name!r}={value:g} outside training range [{lower:g}, {upper:g}]")
    return (in_range / checked if checked else 0.0), warnings


def normalized_distance_domain_score(
    features: Mapping[str, float],
    *,
    feature_names: Sequence[str],
    feature_means: Sequence[float],
    feature_scales: Sequence[float],
    threshold: float = 3.0,
) -> tuple[float, dict[str, float], list[str]]:
    """Return a smooth distance-to-training-domain score based on normalized features."""

    if threshold <= 0.0:
        raise ValueError("threshold must be positive")
    if not (len(feature_names) == len(feature_means) == len(feature_scales)):
        raise ValueError("feature_names, feature_means, and feature_scales must have equal length")
    distances: dict[str, float] = {}
    warnings: list[str] = []
    for name, mean, scale in zip(feature_names, feature_means, feature_scales, strict=True):
        safe_scale = float(scale) if float(scale) != 0.0 else 1.0
        if name not in features:
            warnings.append(f"missing feature {name!r}; using model default 0.0")
        value = float(features.get(name, 0.0))
        distance = abs((value - float(mean)) / safe_scale)
        distances[str(name)] = float(distance)
        if distance > threshold:
            warnings.append(
                f"feature {name!r} normalized distance {distance:g} exceeds threshold {threshold:g}"
            )
    max_distance = max(distances.values()) if distances else float("inf")
    score = 1.0 / (1.0 + max_distance / float(threshold))
    return float(score), distances, warnings


def ensemble_mean_and_std(
    predictions: Sequence[Mapping[str, float]],
    *,
    target_names: Sequence[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Return target-wise ensemble mean and standard deviation."""

    if not predictions:
        raise ValueError("ensemble predictions cannot be empty")
    matrix = np.asarray(
        [[float(prediction[name]) for name in target_names] for prediction in predictions],
        dtype=float,
    )
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    return (
        {str(name): float(value) for name, value in zip(target_names, mean.tolist(), strict=True)},
        {str(name): float(value) for name, value in zip(target_names, std.tolist(), strict=True)},
    )


def quantile_intervals(
    samples: Sequence[Mapping[str, float]],
    *,
    target_names: Sequence[str],
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Return empirical target intervals from sampled predictions."""

    _validate_quantiles(lower_quantile, upper_quantile)
    if not samples:
        raise ValueError("quantile interval samples cannot be empty")
    matrix = np.asarray(
        [[float(sample[name]) for name in target_names] for sample in samples],
        dtype=float,
    )
    lower = np.quantile(matrix, lower_quantile, axis=0)
    upper = np.quantile(matrix, upper_quantile, axis=0)
    return {
        str(name): (float(lo), float(hi))
        for name, lo, hi in zip(target_names, lower.tolist(), upper.tolist(), strict=True)
    }


def conformal_residual_quantiles(
    residuals: Sequence[Mapping[str, float]],
    *,
    target_names: Sequence[str],
    alpha: float = 0.1,
) -> dict[str, float]:
    """Return split-conformal absolute residual radii for each target."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not residuals:
        raise ValueError("conformal residuals cannot be empty")
    matrix = np.asarray(
        [[abs(float(residual[name])) for name in target_names] for residual in residuals],
        dtype=float,
    )
    n_rows = matrix.shape[0]
    quantile = min(math_ceil((n_rows + 1) * (1.0 - alpha)) / n_rows, 1.0)
    values = np.quantile(matrix, quantile, axis=0, method="higher")
    return {
        str(name): float(value) for name, value in zip(target_names, values.tolist(), strict=True)
    }


def conformal_prediction_intervals(
    predictions: Mapping[str, float],
    residual_radii: Mapping[str, float],
    *,
    target_names: Iterable[str] | None = None,
) -> dict[str, tuple[float, float]]:
    """Return prediction intervals from conformal residual radii."""

    names = tuple(str(name) for name in (target_names or predictions.keys()))
    intervals: dict[str, tuple[float, float]] = {}
    for name in names:
        center = float(predictions[name])
        radius = float(residual_radii.get(name, 0.0))
        intervals[name] = (center - radius, center + radius)
    return intervals


def math_ceil(value: float) -> int:
    """Small wrapper to keep the module NumPy-light outside interval computations."""

    return int(np.ceil(float(value)))


def _validate_quantiles(lower_quantile: float, upper_quantile: float) -> None:
    if not 0.0 <= lower_quantile <= 1.0:
        raise ValueError("lower_quantile must be between 0 and 1")
    if not 0.0 <= upper_quantile <= 1.0:
        raise ValueError("upper_quantile must be between 0 and 1")
    if lower_quantile > upper_quantile:
        raise ValueError("lower_quantile cannot exceed upper_quantile")


__all__ = [
    "conformal_prediction_intervals",
    "conformal_residual_quantiles",
    "domain_score_and_warnings",
    "ensemble_mean_and_std",
    "normalized_distance_domain_score",
    "quantile_intervals",
]
