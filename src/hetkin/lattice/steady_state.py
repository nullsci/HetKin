#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Online KMC steady-state detection with production-phase statistics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from hetkin.lattice.convergence import BatchMeansResult
    from hetkin.lattice.engine import EventDrivenKMC
    from hetkin.lattice.restart import KMCRestartBudgetDef, KMCRunBudget
    from hetkin.lattice.traces import EventHistory


_EPS = 1.0e-12


@dataclass(frozen=True, slots=True)
class SteadyStateDetectionConfig:
    """Parameters for online KMC steady-state detection.

    The detection windows work as follows (see :func:`run_to_steady_state`):
    the trajectory is executed in windows of ``window_events`` events; after
    each window the mean observable is stored in a ring buffer of
    ``n_windows`` slots, and steady state is declared once the mean of the
    most recent ``n_windows / 2`` windows agrees with the mean of the
    preceding ``n_windows / 2`` windows to within the relative ``tolerance``
    for every tracked species.

    Parameters
    ----------
    window_events: int
        Number of KMC events per detection window (one ring-buffer row).
    n_windows: int
        Ring-buffer depth in windows; keep it even so each half-buffer holds
        ``n_windows / 2`` windows.  Detection starts only after the buffer
        has been filled once.
    tolerance: float
        Maximum relative difference between the two half-buffer means.
    min_warmup_events: int
        Minimum number of events executed before detection is trusted;
        windows before this threshold never declare steady state.
    max_total_events: int
        Hard event budget for the warmup phase; when it is exhausted without
        detection the run returns ``converged=False``.
    observable: str
        Window observable compared between half-buffers (``"coverage"``).
    """

    window_events: int = 5000
    n_windows: int = 10
    tolerance: float = 0.05
    min_warmup_events: int = 10000
    max_total_events: int = 10_000_000
    observable: str = "coverage"


@dataclass(slots=True)
class SteadyStateKMCResult:
    """Result of a steady-state KMC run."""

    converged: bool
    warmup_events: int
    warmup_time_s: float
    production_events: int
    production_time_s: float
    total_time_s: float
    mean_coverages: dict[str, float]
    coverage_stats: dict[str, BatchMeansResult] | None = None
    tof_stats: dict[str, float] | None = None
    final_snapshot: np.ndarray | None = None


def _compute_coverages(kmc: EventDrivenKMC) -> np.ndarray:
    """Return per-surface-species fractional coverages as a numpy array."""
    cov_vec = kmc._coverage_vector(kmc._state)
    return np.asarray(cov_vec[: len(kmc.surface_species)], dtype=np.float64)


def _is_steady_state(ring: np.ndarray, n_filled: int, n_windows: int, tolerance: float) -> bool:
    """Compare first and second halves of the ring buffer for convergence."""
    if n_filled < n_windows:
        return False
    half = n_windows // 2
    start = n_filled % n_windows
    indices = [(start + i) % n_windows for i in range(n_windows)]
    first_half = ring[indices[:half]]
    second_half = ring[indices[half:]]
    mean_first = np.mean(first_half, axis=0)
    mean_second = np.mean(second_half, axis=0)
    denom = np.abs(mean_first) + _EPS
    rel_diff = np.abs(mean_second - mean_first) / denom
    return bool(np.all(rel_diff < tolerance))


def run_to_steady_state(
    kmc: EventDrivenKMC,
    *,
    detection: SteadyStateDetectionConfig | None = None,
    production_events: int = 100_000,
    production_samples: int = 200,
) -> SteadyStateKMCResult:
    """Run KMC until steady state is detected, then collect production statistics.

    Algorithm:
    1. Run in windows of ``window_events`` steps.
    2. After each window, compute mean coverage (or TOF).
    3. Keep a ring buffer of ``n_windows`` window means.
    4. Compare the mean of the last n_windows/2 windows vs the first n_windows/2.
    5. If relative difference < tolerance for all species, declare steady state.
    6. After steady state, run ``production_events`` more steps collecting statistics.
    """
    from hetkin.lattice.convergence import batch_means_coverage

    cfg = detection or SteadyStateDetectionConfig()
    n_species = len(kmc.surface_species)
    ring = np.zeros((cfg.n_windows, n_species), dtype=np.float64)
    n_filled = 0
    total_events = 0
    converged = False
    warmup_time = 0.0

    # --- warmup phase: run windows until steady state is detected ---
    while total_events < cfg.max_total_events:
        executed = kmc.run(steps=cfg.window_events)
        if executed <= 0:
            break
        total_events += executed

        window_cov = _compute_coverages(kmc)
        slot = n_filled % cfg.n_windows
        ring[slot] = window_cov
        n_filled += 1

        if total_events < cfg.min_warmup_events:
            continue

        if _is_steady_state(ring, n_filled, cfg.n_windows, cfg.tolerance):
            converged = True
            break

    warmup_events = total_events
    warmup_time = kmc.time

    if not converged:
        return SteadyStateKMCResult(
            converged=False,
            warmup_events=warmup_events,
            warmup_time_s=warmup_time,
            production_events=0,
            production_time_s=0.0,
            total_time_s=kmc.time,
            mean_coverages=kmc.coverages(),
            final_snapshot=np.asarray(kmc._state, dtype=np.int32),
        )

    # --- production phase: collect trajectory samples ---
    snapshot_interval = max(1, production_events // production_samples)
    production_start_time = kmc.time

    times_list: list[float] = []
    cov_list: list[np.ndarray] = []

    remaining = production_events
    actual_production_events = 0
    process_counts = np.zeros(len(kmc.mechanism), dtype=np.int64)
    while remaining > 0:
        chunk = min(snapshot_interval, remaining)
        executed, chunk_counts = kmc.run_with_process_counts(steps=chunk)
        if executed <= 0:
            break
        remaining -= executed
        actual_production_events += executed
        process_counts += chunk_counts
        times_list.append(kmc.time)
        cov_list.append(_compute_coverages(kmc))

    production_time = kmc.time - production_start_time

    times_arr = np.asarray(times_list, dtype=np.float64)
    n_cov_species = n_species + 1  # surface species + empty
    cov_arr_full = np.zeros((len(cov_list), n_cov_species), dtype=np.float64)
    for i, cov in enumerate(cov_list):
        cov_arr_full[i, :n_species] = cov
        cov_arr_full[i, n_species] = 1.0 - np.sum(cov)

    # batch-means analysis on production data
    coverage_stats: dict[str, BatchMeansResult] = {}
    for idx, name in enumerate(kmc.surface_species):
        coverage_stats[name] = batch_means_coverage(
            times_arr,
            cov_arr_full,
            idx,
            name,
            n_batches=min(20, len(times_list)),
            ignore_batches=0,
        )

    mean_coverages: dict[str, float] = {}
    for name, stats in coverage_stats.items():
        mean_coverages[name] = stats.mean
    empty_vals = cov_arr_full[:, n_species]
    mean_coverages["empty"] = float(np.mean(empty_vals))

    # TOF: per-step gross event frequencies during production.
    tof_stats: dict[str, float] = {}
    if production_time > 0:
        for step_index, step in enumerate(kmc.mechanism):
            tof_stats[step.label] = float(process_counts[step_index]) / production_time

    return SteadyStateKMCResult(
        converged=True,
        warmup_events=warmup_events,
        warmup_time_s=warmup_time,
        production_events=actual_production_events,
        production_time_s=production_time,
        total_time_s=kmc.time,
        mean_coverages=mean_coverages,
        coverage_stats=coverage_stats,
        tof_stats=tof_stats,
        final_snapshot=np.asarray(kmc._state, dtype=np.int32),
    )


# ===========================================================================
# Production-phase process statistics, dual TOF estimation and EWMA warmup
# refinement (experimental; appended section — no existing code is modified).
# ===========================================================================


@dataclass(slots=True)
class ProcessStatisticsResult:
    """Per-process statistics over an event history.

    Attributes
    ----------
    label:
        Mechanism step label.
    step_index:
        Index into ``kmc.mechanism``.
    count:
        Number of executions of the process in the history window.
    frequency:
        Executions per unit simulation time (``count / history.duration``).
    mean_waiting_time:
        Mean time between consecutive executions of this process.
    waiting_time_std:
        Standard deviation of the inter-execution times.
    waiting_times:
        Raw inter-execution time array (empty for fewer than 2 executions).
    """

    label: str
    step_index: int
    count: int
    frequency: float
    mean_waiting_time: float
    waiting_time_std: float
    waiting_times: np.ndarray


@dataclass(slots=True)
class DualTOFEstimate:
    """Dual estimate of a process turnover frequency.

    ``tof_count`` counts executed events per unit time; ``tof_integrated``
    time-averages the step's instantaneous total rate over the same window.
    For an ergodic stationary process the two agree up to sampling error
    (their difference is a martingale whose variance is bounded by the event
    count); ``relative_difference`` is that gap relative to the mean.

    Attributes
    ----------
    label:
        Mechanism step label.
    step_index:
        Index into ``kmc.mechanism``.
    tof_count:
        ``n_events / window`` (events per second).
    tof_integrated:
        ``(1 / window) * integral of the step total rate`` (events/s).
    relative_difference:
        ``abs(tof_count - tof_integrated) / mean``.
    n_events:
        Number of executions of the process.
    """

    label: str
    step_index: int
    tof_count: float
    tof_integrated: float
    relative_difference: float
    n_events: int


@dataclass(slots=True)
class EWMAWarmupResult:
    """Warmup refinement from an EWMA control chart of an observable.

    The control band is calibrated on the terminal (presumed converged)
    segment of the series; ``warmup_events`` is the number of events before
    the EWMA first enters the band and stays inside it for the rest of the
    run.  Events before that point are treated as scrap (biased warmup).

    Attributes
    ----------
    warmup_events:
        Events considered part of the warmup transient.
    scrap_fraction:
        ``warmup_events / total_events``.
    stable:
        Whether the terminal EWMA sample lies inside the control band.
    ewma:
        The full EWMA series.
    control_low, control_high:
        Control band edges.
    reference_mean:
        Mean of the calibration (terminal) segment.
    n_samples:
        Number of observable samples.
    sample_every:
        Events between consecutive samples.
    """

    warmup_events: int
    scrap_fraction: float
    stable: bool
    ewma: np.ndarray
    control_low: float
    control_high: float
    reference_mean: float
    n_samples: int
    sample_every: int


def _site_type_labels(kmc: EventDrivenKMC) -> tuple[str, ...]:
    """Per-site site-type label (single token for plain lattices)."""
    lattice = kmc.lattice
    from hetkin.lattice.geometry import MultiSiteLattice

    if isinstance(lattice, MultiSiteLattice):
        return tuple(lattice.site_types)
    return (kmc.site_token,) * lattice.size


def process_statistics(kmc: EventDrivenKMC, history: EventHistory) -> list[ProcessStatisticsResult]:
    """Per-process counts, occurrence frequencies and waiting times.

    Parameters
    ----------
    kmc:
        The KMC instance the history was recorded from (mechanism order
        defines the process labels).
    history:
        :class:`~hetkin.lattice.traces.EventHistory` recorded from ``kmc``.

    Returns
    -------
    One :class:`ProcessStatisticsResult` per mechanism step, in mechanism
    order.  Waiting times are the intervals between consecutive executions
    of the same process.
    """
    n_steps = len(kmc.mechanism)
    if len(history.step_labels) != n_steps:
        raise ValueError("history was recorded from a mechanism with a different number of steps")
    if history.n_events == 0:
        return [
            ProcessStatisticsResult(
                label=step.label,
                step_index=j,
                count=0,
                frequency=float("nan"),
                mean_waiting_time=float("nan"),
                waiting_time_std=float("nan"),
                waiting_times=np.zeros(0, dtype=np.float64),
            )
            for j, step in enumerate(kmc.mechanism)
        ]
    counts = np.bincount(history.step_indices, minlength=n_steps)
    duration = history.duration
    results: list[ProcessStatisticsResult] = []
    for j, step in enumerate(kmc.mechanism):
        mask = history.step_indices == j
        times_j = history.times[mask]
        waiting_times = np.diff(times_j)
        if waiting_times.size:
            mean_wait = float(np.mean(waiting_times))
            wait_std = float(np.std(waiting_times)) if waiting_times.size > 1 else float("nan")
        else:
            mean_wait = float("nan")
            wait_std = float("nan")
        results.append(
            ProcessStatisticsResult(
                label=step.label,
                step_index=j,
                count=int(counts[j]),
                frequency=float(counts[j] / duration) if duration > 0 else float("nan"),
                mean_waiting_time=mean_wait,
                waiting_time_std=wait_std,
                waiting_times=waiting_times,
            )
        )
    return results


def site_event_waiting_times(
    kmc: EventDrivenKMC, history: EventHistory
) -> dict[tuple[str, str], np.ndarray]:
    """Per (site type, process) waiting times.

    Two-site events are attributed to the site of the first participant
    (``sites[:, 0]``).  Only site types with at least two executions of a
    process produce entries.

    Returns
    -------
    Dict mapping ``(site_type_label, step_label)`` to the array of times
    between consecutive executions of that process on that site type.
    """
    type_labels = _site_type_labels(kmc)
    buckets: dict[tuple[str, str], list[float]] = {}
    for j, step in enumerate(kmc.mechanism):
        mask = history.step_indices == j
        times_j = history.times[mask]
        sites_j = history.sites[mask, 0]
        for event_time, site in zip(times_j, sites_j, strict=True):
            if site < 0:
                continue
            key = (type_labels[int(site)], step.label)
            buckets.setdefault(key, []).append(float(event_time))
    result: dict[tuple[str, str], np.ndarray] = {}
    for key, event_times in buckets.items():
        waits = np.diff(np.asarray(event_times, dtype=np.float64))
        if waits.size:
            result[key] = waits
    return result


def dual_tof_estimate(kmc: EventDrivenKMC, history: EventHistory) -> list[DualTOFEstimate]:
    """Dual TOF estimation: event counting vs. time-integrated rates.

    ``tof_integrated`` integrates each step's total rate over the
    piecewise-constant segments between recorded events (the state changes
    only at event times, so the per-event post-event rate is exact on its
    segment).  The integration window is the first-to-last-event span
    ``history.duration``; the trailing segment after the last event is not
    observable and is excluded from both estimators.

    Parameters
    ----------
    kmc:
        The KMC instance the history was recorded from.
    history:
        Event history; must have been recorded with
        ``record_step_rates=True`` (its ``step_rates`` field is required).
    """
    if history.step_rates is None:
        raise ValueError(
            "dual_tof_estimate requires a history recorded with "
            "record_step_rates=True (history.step_rates is None)"
        )
    n_steps = len(kmc.mechanism)
    window = history.duration
    n = history.n_events
    estimates: list[DualTOFEstimate] = []
    if n < 2 or window <= 0.0:
        for j, step in enumerate(kmc.mechanism):
            estimates.append(
                DualTOFEstimate(
                    label=step.label,
                    step_index=j,
                    tof_count=float("nan"),
                    tof_integrated=float("nan"),
                    relative_difference=float("nan"),
                    n_events=0,
                )
            )
        return estimates

    counts = np.bincount(history.step_indices, minlength=n_steps)
    intervals = np.diff(history.times)  # (n - 1,), piecewise-constant segments
    # rates[k, j] is the total rate of step j on segment [t_k, t_{k+1})
    integrated = np.sum(history.step_rates[:-1] * intervals[:, None], axis=0)

    for j, step in enumerate(kmc.mechanism):
        tof_count = float(counts[j] / window)
        tof_integrated = float(integrated[j] / window)
        mean_est = 0.5 * (tof_count + tof_integrated)
        rel_diff = (
            float(abs(tof_count - tof_integrated) / mean_est) if mean_est > 0.0 else float("nan")
        )
        estimates.append(
            DualTOFEstimate(
                label=step.label,
                step_index=j,
                tof_count=tof_count,
                tof_integrated=tof_integrated,
                relative_difference=rel_diff,
                n_events=int(counts[j]),
            )
        )
    return estimates


def ewma_filter(series: Any, *, lambda_: float) -> np.ndarray:
    """Exponentially weighted moving average of a series.

    ``z_0 = x_0`` and ``z_k = lambda_ * x_k + (1 - lambda_) * z_{k-1}``.
    """
    series = np.asarray(series, dtype=float)
    if series.ndim != 1:
        raise ValueError("series must be 1-D")
    if not 0.0 < float(lambda_) <= 1.0:
        raise ValueError(f"lambda_ must be in (0, 1], got {lambda_}")
    z: np.ndarray = np.empty_like(series)
    if series.size:
        z[0] = series[0]
        for k in range(1, series.size):
            z[k] = lambda_ * series[k] + (1.0 - lambda_) * z[k - 1]
    return z


def ewma_control_warmup(
    series: Any,
    *,
    sample_every: int,
    lambda_: float = 0.05,
    control_sigma: float = 4.0,
    calibration_fraction: float = 0.25,
) -> EWMAWarmupResult:
    """Warmup refinement from an EWMA control chart (pure function).

    Control limits are calibrated on the terminal segment of the series
    (the last ``calibration_fraction`` samples, presumed converged): the band
    is ``reference_mean +/- control_sigma * sigma_ewma`` with
    ``sigma_ewma = std_tail * sqrt(lambda_ / (2 - lambda_))``.  The warmup
    ends at the first sample after which the EWMA stays inside the band for
    the remainder of the series.

    Parameters
    ----------
    series:
        Observable samples (one per ``sample_every`` events).
    sample_every:
        Events between consecutive samples (used to convert sample indices
        to event counts).
    """
    import math

    series = np.asarray(series, dtype=float)
    n = series.size
    if n < 2:
        raise ValueError("series needs at least 2 samples")
    sample_every = int(sample_every)
    if sample_every < 1:
        raise ValueError(f"sample_every must be >= 1, got {sample_every}")
    z = ewma_filter(series, lambda_=lambda_)

    cal_start = max(1, int(n * (1.0 - calibration_fraction)))
    tail = series[cal_start:]
    reference_mean = float(np.mean(tail))
    reference_std = float(np.std(tail))
    sigma_ewma = reference_std * math.sqrt(lambda_ / (2.0 - lambda_))
    half_band = float(control_sigma) * sigma_ewma
    control_low = reference_mean - half_band
    control_high = reference_mean + half_band

    if sigma_ewma <= 1.0e-15:
        return EWMAWarmupResult(
            warmup_events=n * sample_every,
            scrap_fraction=1.0,
            stable=False,
            ewma=z,
            control_low=control_low,
            control_high=control_high,
            reference_mean=reference_mean,
            n_samples=n,
            sample_every=sample_every,
        )

    in_band = (z >= control_low) & (z <= control_high)
    violations = np.flatnonzero(~in_band)
    warmup_index = int(violations[-1]) + 1 if violations.size else 0
    warmup_events = warmup_index * sample_every
    total_events = n * sample_every
    return EWMAWarmupResult(
        warmup_events=warmup_events,
        scrap_fraction=float(warmup_events / total_events),
        stable=bool(in_band[-1]),
        ewma=z,
        control_low=control_low,
        control_high=control_high,
        reference_mean=reference_mean,
        n_samples=n,
        sample_every=sample_every,
    )


def _observable_value(
    kmc: EventDrivenKMC, state: Any, observable: Any, species: str | None
) -> float:
    """Evaluate the warmup observable at a KMC state (as a JAX array)."""
    if callable(observable):
        callback = cast(Callable[[Any, Any], float], observable)
        return float(callback(state, kmc))
    if observable == "coverage":
        key = (
            species
            if species is not None
            else (kmc.surface_species[0] if kmc.surface_species else "empty")
        )
        n_species = len(kmc.surface_species)
        counts = np.asarray(
            np.bincount(np.asarray(state, dtype=np.int32).ravel(), minlength=n_species + 1),
            dtype=np.float64,
        )
        if key == "empty":
            return float(counts[0] / kmc.lattice.size)
        code = kmc._token_to_code.get(key, -1)
        if code < 1:
            raise ValueError(f"unknown coverage species {key!r}")
        return float(counts[code] / kmc.lattice.size)
    if observable == "total_rate":
        return float(np.asarray(kmc._event_rates(state), dtype=np.float64).sum())
    raise ValueError(
        f"unknown observable {observable!r}; use 'coverage', 'total_rate' or a callable"
    )


def ewma_warmup_refinement(
    kmc: EventDrivenKMC,
    *,
    steps: int,
    observable: Any = "coverage",
    species: str | None = None,
    sample_every: int = 10,
    lambda_: float = 0.05,
    control_sigma: float = 4.0,
    calibration_fraction: float = 0.25,
) -> EWMAWarmupResult:
    """Refine the warmup estimate of a KMC run with an EWMA control chart.

    Runs the KMC forward (advancing it in place) for up to ``steps`` events,
    sampling ``observable`` every ``sample_every`` events, then applies
    :func:`ewma_control_warmup`.  The scrap fraction is reported relative to
    the *actual* number of events executed (the run stops early if the KMC
    stalls).

    The sampling loop is a serial Python loop driven by the jitted per-event
    step function from :mod:`hetkin.lattice.traces` (single compilation, no
    repeated ``kmc.run`` recompilation; the KMC event loop stays serial).
    A run started far from steady state exhibits a biased early segment that
    the control chart flags as scrap (``scrap_fraction > 0``); a run started
    at steady state has no scrap.
    """
    from hetkin.lattice.traces import record_step_function

    record_step = record_step_function(kmc)
    state = kmc._state
    time = kmc.time
    current_key = kmc._key
    series: list[float] = []
    actual_events = 0
    target = int(steps)
    stalled = False
    while actual_events < target:
        for _ in range(sample_every):
            state, time, current_key, _event_index, active = record_step(state, time, current_key)
            if not bool(active):
                stalled = True
                break
            actual_events += 1
        series.append(_observable_value(kmc, state, observable, species))
        if stalled:
            break
    kmc._state = state
    kmc.time = float(time)
    kmc._key = current_key
    kmc.step_number += actual_events
    if not series:
        raise RuntimeError("the KMC run stalled before producing any observable samples")
    result = ewma_control_warmup(
        np.asarray(series, dtype=float),
        sample_every=sample_every,
        lambda_=lambda_,
        control_sigma=control_sigma,
        calibration_fraction=calibration_fraction,
    )
    # Re-normalize the scrap fraction against the actual executed events
    # (the final chunk may be shorter than sample_every).
    result.scrap_fraction = (
        float(result.warmup_events / actual_events) if actual_events > 0 else 1.0
    )
    return result


# ===========================================================================
# Budget-aware, checkpoint-backed steady-state driver (appended section).
# ===========================================================================


def run_to_steady_state_resumable(
    kmc: EventDrivenKMC,
    *,
    detection: SteadyStateDetectionConfig | None = None,
    production_events: int = 100_000,
    production_samples: int = 200,
    budget: KMCRunBudget | KMCRestartBudgetDef | None = None,
    checkpoint_path: str | None = None,
    wall_clock: Callable[[], float] | None = None,
) -> SteadyStateKMCResult:
    """Driver-side variant of :func:`run_to_steady_state` with restart support.

    Runs the same warmup-window algorithm (ring-buffer steady-state
    detection) but checks a :class:`~hetkin.lattice.restart.KMCRunBudget`
    between windows and, when ``checkpoint_path`` is given, restores the KMC
    state from it on entry and persists a fresh checkpoint after every
    window.  A budget stop during warmup returns a non-converged result; a
    later invocation with the same ``checkpoint_path`` resumes the warmup
    from the persisted state (exact RNG-key recovery).

    Parameters
    ----------
    kmc:
        The KMC instance to advance (restored from the checkpoint when one
        exists).
    detection:
        Steady-state detection configuration (see
        :class:`SteadyStateDetectionConfig`).
    production_events:
        Events collected in the production phase after convergence.
    production_samples:
        Number of trajectory samples collected during production.
    budget:
        Optional :class:`~hetkin.lattice.restart.KMCRunBudget` (or its
        canonical schema form).  The wall-time limit is checked between
        windows, so it is honored within one window of the budget.
    checkpoint_path:
        Optional checkpoint file; restored on entry when present and
        overwritten after every window.
    wall_clock:
        Callable returning wall-clock seconds (testability hook; defaults
        to ``time.perf_counter``).

    Returns
    -------
    :class:`SteadyStateKMCResult` with the same semantics as
    :func:`run_to_steady_state`.
    """
    import os as _os
    import time as _time

    from hetkin.lattice.convergence import batch_means_coverage
    from hetkin.lattice.restart import (
        KMCRestartBudgetDef,
        KMCRunBudget,
        load_checkpoint,
        resume_from_checkpoint,
        save_checkpoint,
    )

    cfg = detection or SteadyStateDetectionConfig()
    b = (
        KMCRunBudget.from_schema(budget)
        if isinstance(budget, KMCRestartBudgetDef)
        else (budget or KMCRunBudget())
    )
    clock = wall_clock if wall_clock is not None else _time.perf_counter

    path = str(checkpoint_path) if checkpoint_path is not None else None
    if path is not None and _os.path.exists(path):
        resume_from_checkpoint(kmc, load_checkpoint(path))
    wall_start = clock()

    def budget_stop(total_events: int) -> bool:
        elapsed = clock() - wall_start
        if b.max_wall_time_s is not None and elapsed >= float(b.max_wall_time_s):
            return True
        if b.max_events is not None and total_events >= int(b.max_events):
            return True
        return b.max_time is not None and kmc.time >= float(b.max_time) - 1e-12

    n_species = len(kmc.surface_species)
    ring = np.zeros((cfg.n_windows, n_species), dtype=np.float64)
    n_filled = 0
    total_events = 0
    converged = False

    # --- warmup phase: budget-checked windows until steady state ---
    while total_events < cfg.max_total_events:
        if budget_stop(total_events):
            break
        executed = kmc.run(steps=cfg.window_events)
        if executed <= 0:
            break
        total_events += executed
        window_cov = _compute_coverages(kmc)
        slot = n_filled % cfg.n_windows
        ring[slot] = window_cov
        n_filled += 1
        if path is not None:
            save_checkpoint(kmc, path)
        if total_events < cfg.min_warmup_events:
            continue
        if _is_steady_state(ring, n_filled, cfg.n_windows, cfg.tolerance):
            converged = True
            break

    warmup_events = total_events
    warmup_time = kmc.time

    if not converged:
        return SteadyStateKMCResult(
            converged=False,
            warmup_events=warmup_events,
            warmup_time_s=warmup_time,
            production_events=0,
            production_time_s=0.0,
            total_time_s=kmc.time,
            mean_coverages=kmc.coverages(),
            final_snapshot=np.asarray(kmc._state, dtype=np.int32),
        )

    # --- production phase: collect trajectory samples ---
    snapshot_interval = max(1, production_events // production_samples)
    production_start_time = kmc.time

    times_list: list[float] = []
    cov_list: list[np.ndarray] = []

    remaining = production_events
    actual_production_events = 0
    process_counts = np.zeros(len(kmc.mechanism), dtype=np.int64)
    while remaining > 0:
        chunk = min(snapshot_interval, remaining)
        executed, chunk_counts = kmc.run_with_process_counts(steps=chunk)
        if executed <= 0:
            break
        remaining -= executed
        actual_production_events += executed
        process_counts += chunk_counts
        times_list.append(kmc.time)
        cov_list.append(_compute_coverages(kmc))

    production_time = kmc.time - production_start_time

    times_arr = np.asarray(times_list, dtype=np.float64)
    n_cov_species = n_species + 1  # surface species + empty
    cov_arr_full = np.zeros((len(cov_list), n_cov_species), dtype=np.float64)
    for i, cov in enumerate(cov_list):
        cov_arr_full[i, :n_species] = cov
        cov_arr_full[i, n_species] = 1.0 - np.sum(cov)

    # batch-means analysis on production data
    coverage_stats: dict[str, BatchMeansResult] = {}
    for idx, name in enumerate(kmc.surface_species):
        coverage_stats[name] = batch_means_coverage(
            times_arr,
            cov_arr_full,
            idx,
            name,
            n_batches=min(20, len(times_list)),
            ignore_batches=0,
        )

    mean_coverages: dict[str, float] = {}
    for name, stats in coverage_stats.items():
        mean_coverages[name] = stats.mean
    empty_vals = cov_arr_full[:, n_species]
    mean_coverages["empty"] = float(np.mean(empty_vals))

    # TOF: per-step gross event frequencies during production.
    tof_stats: dict[str, float] = {}
    if production_time > 0:
        for step_index, step in enumerate(kmc.mechanism):
            tof_stats[step.label] = float(process_counts[step_index]) / production_time

    return SteadyStateKMCResult(
        converged=True,
        warmup_events=warmup_events,
        warmup_time_s=warmup_time,
        production_events=actual_production_events,
        production_time_s=production_time,
        total_time_s=kmc.time,
        mean_coverages=mean_coverages,
        coverage_stats=coverage_stats,
        tof_stats=tof_stats,
        final_snapshot=np.asarray(kmc._state, dtype=np.int32),
    )
