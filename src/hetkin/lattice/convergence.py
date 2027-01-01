#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Batch-means convergence analysis for KMC trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class BatchMeansResult:
    """Student-t confidence interval for a KMC observable."""

    species: str
    mean: float
    std_err: float
    ci_low: float
    ci_high: float
    n_batches: int
    converged: bool
    relative_error: float


def batch_means_coverage(
    times: np.ndarray,
    coverages: np.ndarray,
    species_index: int,
    species_name: str,
    *,
    n_batches: int = 20,
    confidence: float = 0.95,
    ignore_batches: int = 1,
    rel_tol: float = 0.05,
) -> BatchMeansResult:
    """Student-t batch-means analysis for a single coverage species.

    Divides the trajectory into ``n_batches`` equal-time windows, computes
    a time-averaged coverage in each, then applies Student-t statistics to
    obtain a confidence interval and convergence verdict.

    Parameters
    ----------
    times:
        1-D array of KMC simulation times (s).
    coverages:
        2-D array of shape ``(n_points, n_species)``; each row is a coverage
        snapshot at the corresponding time.
    species_index:
        Column index in ``coverages`` for the species of interest.
    species_name:
        Human-readable label returned in the result.
    n_batches:
        Number of equal-time windows.  ``ignore_batches`` leading windows are
        discarded as equilibration.
    confidence:
        Confidence level for the interval (e.g. 0.95).
    ignore_batches:
        Number of leading batches to discard (burn-in).
    rel_tol:
        Maximum relative half-width for the series to be considered converged.
    """
    times = np.asarray(times, dtype=float).ravel()
    cov_col = np.asarray(coverages, dtype=float)[:, species_index]

    t_min, t_max = float(times[0]), float(times[-1])
    edges = np.linspace(t_min, t_max, n_batches + 1)

    batch_means: list[float] = []
    for k in range(n_batches):
        mask = (times >= edges[k]) & (times < edges[k + 1])
        if mask.sum() == 0:
            batch_means.append(float(cov_col[np.searchsorted(times, edges[k])]))
        else:
            batch_means.append(float(np.mean(cov_col[mask])))

    batch_means = batch_means[ignore_batches:]
    n_eff = len(batch_means)
    if n_eff < 2:
        mean_val = float(np.mean(batch_means)) if batch_means else 0.0
        return BatchMeansResult(
            species=species_name,
            mean=mean_val,
            std_err=float("nan"),
            ci_low=mean_val,
            ci_high=mean_val,
            n_batches=n_eff,
            converged=False,
            relative_error=float("nan"),
        )

    arr = np.asarray(batch_means, dtype=float)
    mean_val = float(np.mean(arr))
    std_err = float(np.std(arr, ddof=1) / math.sqrt(n_eff))

    # Student-t critical value (two-tailed)
    alpha = 1.0 - confidence
    df = n_eff - 1
    t_crit = _student_t_quantile(1.0 - alpha / 2.0, df)

    half_width = t_crit * std_err
    ci_low = mean_val - half_width
    ci_high = mean_val + half_width

    rel_err = (half_width / abs(mean_val)) if abs(mean_val) > 1e-12 else float("inf")
    converged = rel_err <= rel_tol

    return BatchMeansResult(
        species=species_name,
        mean=mean_val,
        std_err=std_err,
        ci_low=ci_low,
        ci_high=ci_high,
        n_batches=n_eff,
        converged=converged,
        relative_error=rel_err,
    )


def batch_means_tof(
    times: np.ndarray,
    event_counts: dict[str, np.ndarray],
    *,
    n_batches: int = 20,
    confidence: float = 0.95,
    ignore_batches: int = 1,
    rel_tol: float = 0.05,
) -> dict[str, BatchMeansResult]:
    """Batch-means TOF analysis for all tracked reaction channels.

    Parameters
    ----------
    times:
        1-D time array (s).
    event_counts:
        Dict mapping reaction label → 1-D cumulative event count array.
    """
    times = np.asarray(times, dtype=float).ravel()
    results: dict[str, BatchMeansResult] = {}

    for label, counts in event_counts.items():
        counts = np.asarray(counts, dtype=float).ravel()
        t_min, t_max = float(times[0]), float(times[-1])
        edges = np.linspace(t_min, t_max, n_batches + 1)

        batch_rates: list[float] = []
        for k in range(n_batches):
            mask_lo = np.searchsorted(times, edges[k])
            mask_hi = np.searchsorted(times, edges[k + 1])
            dt = edges[k + 1] - edges[k]
            if mask_hi > mask_lo and dt > 0:
                dn = float(counts[min(mask_hi, len(counts) - 1)] - counts[mask_lo])
                batch_rates.append(dn / dt)
            else:
                batch_rates.append(0.0)

        batch_rates = batch_rates[ignore_batches:]
        n_eff = len(batch_rates)
        if n_eff < 2:
            mean_val = float(np.mean(batch_rates)) if batch_rates else 0.0
            results[label] = BatchMeansResult(
                species=label,
                mean=mean_val,
                std_err=float("nan"),
                ci_low=mean_val,
                ci_high=mean_val,
                n_batches=n_eff,
                converged=False,
                relative_error=float("nan"),
            )
            continue

        arr = np.asarray(batch_rates, dtype=float)
        mean_val = float(np.mean(arr))
        std_err = float(np.std(arr, ddof=1) / math.sqrt(n_eff))
        alpha = 1.0 - confidence
        df = n_eff - 1
        t_crit = _student_t_quantile(1.0 - alpha / 2.0, df)
        half_width = t_crit * std_err
        ci_low = mean_val - half_width
        ci_high = mean_val + half_width
        rel_err = (half_width / abs(mean_val)) if abs(mean_val) > 1e-12 else float("inf")
        results[label] = BatchMeansResult(
            species=label,
            mean=mean_val,
            std_err=std_err,
            ci_low=ci_low,
            ci_high=ci_high,
            n_batches=n_eff,
            converged=rel_err <= rel_tol,
            relative_error=rel_err,
        )

    return results


def _student_t_quantile(p: float, df: int) -> float:
    """Student-t quantile via scipy (a declared runtime dependency)."""
    from scipy.special import stdtrit  # type: ignore[import-untyped]

    return float(stdtrit(df, p))
