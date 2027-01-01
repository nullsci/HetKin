#!/usr/bin/env python3
"""Small deterministic metrics for HetKin ML reports."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np


def regression_metrics(
    predictions: list[Mapping[str, float]],
    targets: list[Mapping[str, float]],
    *,
    target_names: tuple[str, ...],
) -> dict[str, float]:
    """Compute MAE/RMSE over shared target names."""

    errors: list[float] = []
    for prediction, target in zip(predictions, targets, strict=True):
        for name in target_names:
            if name in prediction and name in target:
                errors.append(float(prediction[name]) - float(target[name]))
    if not errors:
        return {"mae": math.nan, "rmse": math.nan, "count": 0.0}
    abs_errors = [abs(value) for value in errors]
    squared = [value * value for value in errors]
    return {
        "mae": float(sum(abs_errors) / len(abs_errors)),
        "rmse": float(math.sqrt(sum(squared) / len(squared))),
        "count": float(len(errors)),
    }


def regression_metric_report(
    predictions: list[Mapping[str, float]],
    targets: list[Mapping[str, float]],
    *,
    target_names: tuple[str, ...],
) -> dict[str, object]:
    """Compute aggregate and per-target deterministic regression metrics."""

    aggregate = regression_metrics(predictions, targets, target_names=target_names)
    per_target: dict[str, dict[str, float]] = {}
    for name in target_names:
        y_pred: list[float] = []
        y_true: list[float] = []
        for prediction, target in zip(predictions, targets, strict=True):
            if name in prediction and name in target:
                y_pred.append(float(prediction[name]))
                y_true.append(float(target[name]))
        per_target[name] = _target_metrics(y_pred, y_true)
    return {
        "aggregate": aggregate,
        "per_target": per_target,
        "target_count": float(len(target_names)),
    }


def interval_coverage_metrics(
    intervals: list[Mapping[str, tuple[float, float]]],
    targets: list[Mapping[str, float]],
    *,
    target_names: tuple[str, ...],
) -> dict[str, object]:
    """Compute empirical coverage and mean interval width for target intervals."""

    per_target: dict[str, dict[str, float]] = {}
    total_hits = 0
    total_count = 0
    widths: list[float] = []
    for name in target_names:
        hits = 0
        count = 0
        target_widths: list[float] = []
        for interval, target in zip(intervals, targets, strict=True):
            if name not in interval or name not in target:
                continue
            lower, upper = interval[name]
            value = float(target[name])
            count += 1
            if float(lower) <= value <= float(upper):
                hits += 1
            target_widths.append(float(upper) - float(lower))
        total_hits += hits
        total_count += count
        widths.extend(target_widths)
        per_target[name] = {
            "coverage": float(hits / count) if count else math.nan,
            "mean_width": (
                float(sum(target_widths) / len(target_widths)) if target_widths else math.nan
            ),
            "count": float(count),
        }
    return {
        "coverage": float(total_hits / total_count) if total_count else math.nan,
        "mean_width": float(sum(widths) / len(widths)) if widths else math.nan,
        "count": float(total_count),
        "per_target": per_target,
    }


def _target_metrics(predictions: list[float], targets: list[float]) -> dict[str, float]:
    if not predictions:
        return {
            "mae": math.nan,
            "rmse": math.nan,
            "bias": math.nan,
            "max_abs_error": math.nan,
            "r2": math.nan,
            "count": 0.0,
        }
    y_pred = np.asarray(predictions, dtype=float)
    y_true = np.asarray(targets, dtype=float)
    errors = y_pred - y_true
    ss_res = float(np.sum(errors * errors))
    centered = y_true - float(np.mean(y_true))
    ss_tot = float(np.sum(centered * centered))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else math.nan
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(math.sqrt(np.mean(errors * errors))),
        "bias": float(np.mean(errors)),
        "max_abs_error": float(np.max(np.abs(errors))),
        "r2": float(r2),
        "count": float(len(predictions)),
    }


__all__ = [
    "interval_coverage_metrics",
    "regression_metric_report",
    "regression_metrics",
]
