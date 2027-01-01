"""Replica-level convergence and uncertainty statistics for lattice KMC."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import stdtrit  # type: ignore[import-untyped]

from .acceleration import AccelerationStrategy


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Mean, standard error, and two-sided confidence interval."""

    mean: float
    standard_error: float
    low: float
    high: float
    confidence: float
    sample_size: int


@dataclass(frozen=True, slots=True)
class ReplicaStatistics:
    """Convergence diagnostics for equally sampled replica observations."""

    mean: float
    batch_drift: float
    iact: float
    ess: float
    r_hat: float
    tof_confidence_interval: ConfidenceInterval | None
    n_replicas: int
    samples_per_replica: int


def batch_means_drift(values: np.ndarray, *, n_batches: int = 10) -> float:
    """Return end-to-start drift normalized by the series scale.

    The result is zero for a constant stationary signal.  It is a diagnostic,
    not a proof of steady state, and should be interpreted alongside IACT,
    ESS, and multiple-replica R-hat.
    """
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size < 2 or n_batches < 2:
        return float("nan")
    batches = [chunk for chunk in np.array_split(array, min(n_batches, array.size)) if chunk.size]
    means = np.asarray([np.mean(chunk) for chunk in batches], dtype=np.float64)
    scale = float(np.std(array, ddof=1))
    difference = abs(float(means[-1] - means[0]))
    return difference / scale if scale > 0.0 else 0.0


def integrated_autocorrelation_time(values: np.ndarray) -> float:
    """Estimate IACT by summing the initial positive autocorrelation sequence."""
    array = np.asarray(values, dtype=np.float64).ravel()
    n_samples = array.size
    if n_samples < 2:
        return 1.0
    centered = array - np.mean(array)
    variance = float(np.dot(centered, centered) / n_samples)
    if variance <= 0.0:
        return 1.0
    fft_size = 1 << (2 * n_samples - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocovariance = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[:n_samples]
    autocovariance /= np.arange(n_samples, 0, -1, dtype=np.float64)
    autocorrelation = autocovariance / autocovariance[0]

    total = 0.0
    lag = 1
    while lag < n_samples:
        if lag + 1 < n_samples:
            pair_sum = float(autocorrelation[lag] + autocorrelation[lag + 1])
            if pair_sum <= 0.0:
                break
            total += pair_sum
            lag += 2
        else:
            value = float(autocorrelation[lag])
            if value <= 0.0:
                break
            total += value
            lag += 1
    return max(1.0 + 2.0 * total, 1.0)


def effective_sample_size(values: np.ndarray) -> float:
    """Return effective independent sample count from the IACT estimate."""
    array = np.asarray(values)
    if array.size == 0:
        return 0.0
    return float(array.size) / integrated_autocorrelation_time(array)


def gelman_rubin_rhat(chains: np.ndarray, *, split: bool = True) -> float:
    """Return split or unsplit Gelman-Rubin R-hat for equal-length chains."""
    array = np.asarray(chains, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("chains must have shape (n_replicas, n_samples)")
    n_chains, n_samples = array.shape
    if n_chains < 2 or n_samples < 2:
        return float("nan")
    if split and n_samples >= 4:
        half = n_samples // 2
        array = np.concatenate((array[:, :half], array[:, -half:]), axis=0)
        n_chains, n_samples = array.shape
    chain_means = np.mean(array, axis=1)
    within = float(np.mean(np.var(array, axis=1, ddof=1)))
    between = float(n_samples * np.var(chain_means, ddof=1))
    if within == 0.0:
        return 1.0 if between == 0.0 else float("inf")
    variance = ((n_samples - 1.0) / n_samples) * within + between / n_samples
    return math.sqrt(max(variance / within, 0.0))


def tof_confidence_interval(
    tof_values: np.ndarray,
    *,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Return a Student-t interval over independent replica TOF estimates."""
    values = np.asarray(tof_values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("tof_values must not be empty")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    mean = float(np.mean(values))
    if values.size == 1:
        return ConfidenceInterval(mean, float("nan"), mean, mean, confidence, 1)
    standard_error = float(np.std(values, ddof=1) / math.sqrt(values.size))
    critical = float(stdtrit(values.size - 1, 0.5 + confidence / 2.0))
    half_width = critical * standard_error
    return ConfidenceInterval(
        mean,
        standard_error,
        mean - half_width,
        mean + half_width,
        confidence,
        int(values.size),
    )


def analyze_replicas(
    chains: np.ndarray,
    *,
    tof_values: np.ndarray | None = None,
    n_batches: int = 10,
    confidence: float = 0.95,
) -> ReplicaStatistics:
    """Compute batch drift, pooled IACT/ESS, R-hat, and optional TOF CI."""
    array = np.asarray(chains, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("chains must contain at least two replicas and two samples")
    iacts = np.asarray(
        [integrated_autocorrelation_time(chain) for chain in array], dtype=np.float64
    )
    drifts = np.asarray(
        [batch_means_drift(chain, n_batches=n_batches) for chain in array], dtype=np.float64
    )
    interval = (
        tof_confidence_interval(tof_values, confidence=confidence)
        if tof_values is not None
        else None
    )
    return ReplicaStatistics(
        mean=float(np.mean(array)),
        batch_drift=float(np.nanmax(drifts)),
        iact=float(np.mean(iacts)),
        ess=float(np.sum(array.shape[1] / iacts)),
        r_hat=gelman_rubin_rhat(array),
        tof_confidence_interval=interval,
        n_replicas=int(array.shape[0]),
        samples_per_replica=int(array.shape[1]),
    )


def gate_superbasin(
    forward_events: int,
    reverse_events: int,
    *,
    min_events: int = 50,
    imbalance_threshold: float = 0.05,
) -> AccelerationGate:
    """Gate superbasin acceleration on sufficient balanced traffic."""
    forward = int(forward_events)
    reverse = int(reverse_events)
    total = forward + reverse
    imbalance = abs(forward - reverse) / total if total else float("inf")
    reasons: list[str] = []
    if min(forward, reverse) < min_events:
        reasons.append("insufficient forward/reverse event counts")
    if imbalance >= imbalance_threshold:
        reasons.append("event pair is not quasi-equilibrated")
    return AccelerationGate(
        AccelerationStrategy.SUPERBASIN,
        not reasons,
        tuple(reasons),
        {"total_events": float(total), "relative_imbalance": float(imbalance)},
    )


def gate_rate_rescaling(
    forward_events: int,
    reverse_events: int,
    *,
    reversible_pair: bool,
    min_events: int = 50,
    imbalance_threshold: float = 0.05,
) -> AccelerationGate:
    """Allow rate rescaling only for an identified quasi-equilibrium pair."""
    base = gate_superbasin(
        forward_events,
        reverse_events,
        min_events=min_events,
        imbalance_threshold=imbalance_threshold,
    )
    reasons = list(base.reasons)
    if not reversible_pair:
        reasons.append("rate rescaling requires an explicit reversible event pair")
    return AccelerationGate(
        AccelerationStrategy.RATE_RESCALING,
        not reasons,
        tuple(reasons),
        dict(base.metrics),
    )


def reference_comparison_metrics(
    reference_samples: np.ndarray,
    accelerated_samples: np.ndarray,
) -> dict[str, float]:
    """Return descriptive comparison metrics without declaring scientific parity."""
    reference = np.asarray(reference_samples, dtype=np.float64).ravel()
    candidate = np.asarray(accelerated_samples, dtype=np.float64).ravel()
    if reference.size < 2 or candidate.size < 2:
        raise ValueError("comparison requires at least two samples from each method")
    reference_mean = float(np.mean(reference))
    candidate_mean = float(np.mean(candidate))
    reference_variance = float(np.var(reference, ddof=1))
    candidate_variance = float(np.var(candidate, ddof=1))
    pooled_standard_error = np.sqrt(
        reference_variance / reference.size + candidate_variance / candidate.size
    )
    standardized_difference = (
        abs(candidate_mean - reference_mean) / pooled_standard_error
        if pooled_standard_error > 0.0
        else (0.0 if candidate_mean == reference_mean else float("inf"))
    )
    return {
        "reference_mean": reference_mean,
        "candidate_mean": candidate_mean,
        "absolute_mean_difference": abs(candidate_mean - reference_mean),
        "standardized_mean_difference": float(standardized_difference),
        "variance_ratio": (
            candidate_variance / reference_variance if reference_variance > 0.0 else float("nan")
        ),
    }


@dataclass(frozen=True, slots=True)
class AccelerationGate:
    """Applicability decision with auditable, non-parity-claiming metrics."""

    strategy: AccelerationStrategy
    applicable: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float]


batch_drift = batch_means_drift
iact = integrated_autocorrelation_time
ess = effective_sample_size
r_hat = gelman_rubin_rhat
tof_ci = tof_confidence_interval

__all__ = [
    "ConfidenceInterval",
    "AccelerationGate",
    "ReplicaStatistics",
    "analyze_replicas",
    "batch_drift",
    "batch_means_drift",
    "effective_sample_size",
    "ess",
    "gelman_rubin_rhat",
    "gate_rate_rescaling",
    "gate_superbasin",
    "iact",
    "integrated_autocorrelation_time",
    "r_hat",
    "reference_comparison_metrics",
    "tof_ci",
    "tof_confidence_interval",
]
