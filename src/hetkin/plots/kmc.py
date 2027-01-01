#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Static KMC diagnostics and publication-quality statistical plots: site-type TOF, event histograms,
occupancy time series, MSD / autocorrelation, and diffusion Arrhenius fits.

All functions are pure post-processing helpers over existing lattice-analysis
data (``EventHistory``, ``SiteResolvedTrace``, ``CorrelationResult``,
``DiffusionFit``, ``SiteTypeTOF``); they never re-run the KMC event loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.plots.style import add_empty_state, configure_matplotlib, place_legend

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure as MatplotlibFigure

    from hetkin.lattice.output import ReportedTrajectory
    from hetkin.lattice.traces import EventHistory


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="KMC plots")


def _save(fig: MatplotlibFigure, filepath: str | Path | None) -> MatplotlibFigure:
    return save_figure(fig, filepath)


def plot_site_type_tof(
    kmc: Any,
    history: EventHistory,
    *,
    time_span: float | None = None,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Grouped bar chart of per-site-type TOF with event-count labels.

    Uses :func:`hetkin.analysis.per_site_type_tof` on an
    :class:`~hetkin.lattice.traces.EventHistory`; each bar is a
    ``(site type, coordination)`` class, annotated with the number of events
    recorded in the window.
    """

    from hetkin.analysis.tof import per_site_type_tof

    theme = configure_matplotlib()
    tof_by_class = per_site_type_tof(kmc, history, time_span=time_span)
    if not tof_by_class:
        raise ValueError("no site-type classes found in the event history")
    entries = sorted(tof_by_class.values(), key=lambda e: (e.site_type, e.coordination))
    labels = [f"{entry.site_type} ({entry.coordination})" for entry in entries]
    values = [entry.tof for entry in entries]
    counts = [entry.n_events for entry in entries]

    fig, ax = _plt().subplots(
        figsize=(max(5.0, 0.65 * len(labels) + 1.8), 3.8),
        layout="constrained",
    )
    bars = ax.bar(
        labels,
        values,
        color=theme.positive_color,
        edgecolor=theme.spine_color,
        linewidth=0.55,
    )
    ax.axhline(0.0, color=theme.spine_color, lw=0.75)
    ax.set_ylabel("TOF (events / site / s)")
    ax.set_xlabel("Site type (coordination)")
    ax.set_title("Per-site-type turnover frequency")
    ax.tick_params(axis="x", rotation=30)
    for bar, count in zip(bars, counts, strict=True):
        ax.annotate(
            str(count),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=max(float(_plt().rcParams.get("font.size", 9.0)) - 1.5, 6.0),
        )
    return _save(fig, filepath)


def plot_event_histogram(
    history: EventHistory,
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Horizontal bar chart of event counts per mechanism step.

    Steps are ordered by descending event count so the dominant processes
    appear at the top.
    """

    theme = configure_matplotlib()
    if history.n_events == 0:
        raise ValueError("cannot plot an event histogram of an empty history")
    counts = np.bincount(
        np.asarray(history.step_indices, dtype=np.int64), minlength=len(history.step_labels)
    )
    order = np.argsort(counts)[::-1]
    labels = [history.step_labels[idx] for idx in order]
    values = [int(counts[idx]) for idx in order]

    fig, ax = _plt().subplots(
        figsize=(5.6, max(2.8, 0.34 * len(labels) + 1.3)),
        layout="constrained",
    )
    ax.barh(
        labels,
        values,
        color=theme.positive_color,
        edgecolor=theme.spine_color,
        linewidth=0.6,
    )
    ax.set_xlabel("Event count")
    ax.set_ylabel("Mechanism step")
    ax.set_title("Event histogram")
    ax.invert_yaxis()
    return _save(fig, filepath)


def plot_occupancy_timeseries(
    trajectory: ReportedTrajectory,
    *,
    species: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Occupancy (coverage) time series from a recorded KMC trajectory.

    Takes a :class:`~hetkin.lattice.output.ReportedTrajectory` (produced by
    ``KMCEventRecorder``) and plots each species' fractional occupancy against
    time; pass ``species`` to restrict the plotted columns.
    """

    configure_matplotlib()
    times = np.asarray(trajectory.times, dtype=float)
    coverages = np.asarray(trajectory.coverages, dtype=float)
    labels = list(trajectory.species)
    if coverages.ndim != 2 or coverages.shape[0] != times.shape[0]:
        raise ValueError("trajectory coverages must have shape (n_samples, n_species)")
    if species is not None:
        requested = list(species)
        missing = [s for s in requested if s not in labels]
        if missing:
            raise ValueError(f"unknown species in trajectory: {missing}")
        indices = [labels.index(s) for s in requested]
        plot_labels = requested
        data = coverages[:, indices]
    else:
        plot_labels = labels
        data = coverages

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    for idx, label in enumerate(plot_labels):
        ax.plot(times, data[:, idx], label=label, lw=1.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Occupancy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Occupancy time series")
    place_legend(ax)
    return _save(fig, filepath)


def plot_msd(
    msd: Any,
    lags: Any,
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Mean-squared displacement versus lag, one line per tracer.

    ``msd`` is the first output of
    :func:`hetkin.lattice.correlations.mean_squared_displacement`
    (``(n_tracers, max_lag)`` or ``(max_lag,)``); ``lags`` is its second
    output (1-based integer lags).
    """

    configure_matplotlib()
    msd_arr = np.asarray(msd, dtype=float)
    lags_arr = np.asarray(lags)
    if lags_arr.ndim != 1:
        raise ValueError("lags must be 1-D")
    if msd_arr.ndim == 1:
        if msd_arr.shape[0] != lags_arr.shape[0]:
            raise ValueError("msd and lags must have the same length")
        series = [msd_arr]
    elif msd_arr.ndim == 2:
        if msd_arr.shape[1] != lags_arr.shape[0]:
            raise ValueError("msd columns must align with lags")
        series = [msd_arr[i] for i in range(msd_arr.shape[0])]
    else:
        raise ValueError("msd must be 1-D or 2-D")

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    for values in series:
        ax.plot(lags_arr, values, lw=1.6)
    ax.set_xlabel("Lag (events)")
    ax.set_ylabel(r"MSD (spacing$^2$)")
    ax.set_title("Mean squared displacement")
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
    return _save(fig, filepath)


def plot_autocorrelation(
    acf: Any,
    lags: Any,
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Autocorrelation versus lag, one line per signal.

    ``acf`` is the ``acf`` field of
    :class:`hetkin.lattice.correlations.CorrelationResult`
    (``(max_lag + 1,)`` or ``(n_signals, max_lag + 1)``) and ``lags`` its
    ``lags`` field.
    """

    theme = configure_matplotlib()
    acf_arr = np.asarray(acf, dtype=float)
    lags_arr = np.asarray(lags)
    if lags_arr.ndim != 1:
        raise ValueError("lags must be 1-D")
    if acf_arr.ndim == 1:
        if acf_arr.shape[0] != lags_arr.shape[0]:
            raise ValueError("acf and lags must have the same length")
        series = [acf_arr]
    elif acf_arr.ndim == 2:
        if acf_arr.shape[1] != lags_arr.shape[0]:
            raise ValueError("acf columns must align with lags")
        series = [acf_arr[i] for i in range(acf_arr.shape[0])]
    else:
        raise ValueError("acf must be 1-D or 2-D")

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    for values in series:
        ax.plot(lags_arr, values, lw=1.6)
    ax.axhline(0.0, color=theme.spine_color, lw=0.75, linestyle="--")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Time autocorrelation")
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
    return _save(fig, filepath)


def plot_diffusion_arrhenius(
    temperatures: Sequence[float],
    diffusion_coefficients: Sequence[float],
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Arrhenius plot of tracer diffusion coefficients.

    Plots ``ln D`` against ``1/T`` together with a least-squares fit line;
    the fit slope estimates ``-E_a / k_B`` so the reported activation energy
    is ``-slope * k_B`` (in the same energy unit as the diffusion
    coefficients' time scale).
    """

    theme = configure_matplotlib()
    temperatures = [float(t) for t in temperatures]
    coefficients = [float(d) for d in diffusion_coefficients]
    if len(temperatures) != len(coefficients):
        raise ValueError("temperatures and diffusion coefficients must have the same length")
    if len(temperatures) < 2:
        raise ValueError("at least two (temperature, D) points are required for a fit")
    if any(not np.isfinite(t) or t <= 0.0 for t in temperatures):
        raise ValueError("temperatures must be positive finite values")
    if any(not np.isfinite(d) or d <= 0.0 for d in coefficients):
        raise ValueError("diffusion coefficients must be positive finite values")
    inverse_t = np.asarray([1.0 / t for t in temperatures])
    log_d = np.asarray([np.log(d) for d in coefficients])
    slope, intercept = np.polyfit(inverse_t, log_d, 1)

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    ax.plot(inverse_t, log_d, "o", color=theme.positive_color, mfc=theme.axes_facecolor, ms=5.5)
    fit_x = np.linspace(float(np.min(inverse_t)), float(np.max(inverse_t)), 64)
    ax.plot(fit_x, slope * fit_x + intercept, color=theme.negative_color, lw=1.6)
    ax.set_xlabel(r"$1/T$ (K$^{-1}$)")
    ax.set_ylabel(r"$\ln D$")
    ax.set_title("Tracer diffusion Arrhenius fit")
    ax.text(
        0.04,
        0.95,
        f"$E_a$ = {-slope:.3g} (k$_B$ units)",
        transform=ax.transAxes,
        va="top",
        fontsize=max(float(_plt().rcParams.get("font.size", 9.0)) - 1.0, 6.5),
    )
    return _save(fig, filepath)


def plot_kmc_block_convergence(
    block_means: Sequence[float],
    *,
    confidence_low: Sequence[float] | None = None,
    confidence_high: Sequence[float] | None = None,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Running block mean with optional confidence interval."""
    theme = configure_matplotlib()
    means = np.asarray(block_means, dtype=float)
    if means.ndim != 1 or means.size == 0:
        raise ValueError("block_means must be a non-empty one-dimensional sequence")
    x = np.arange(1, means.size + 1)
    fig, ax = _plt().subplots(figsize=(7.0, 4.6), layout="constrained")
    ax.plot(x, means, "o-", color=theme.positive_color, label="block mean")
    if confidence_low is not None or confidence_high is not None:
        if confidence_low is None or confidence_high is None:
            raise ValueError("both confidence_low and confidence_high are required")
        low = np.asarray(confidence_low, dtype=float)
        high = np.asarray(confidence_high, dtype=float)
        if low.shape != means.shape or high.shape != means.shape:
            raise ValueError("confidence arrays must align with block_means")
        ax.fill_between(
            x, low, high, color=theme.positive_color, alpha=0.2, label="ensemble interval"
        )
    ax.set_xlabel("Block")
    ax.set_ylabel("Observable mean")
    ax.set_title("KMC block convergence")
    from hetkin.plots.style import place_legend

    place_legend(ax)
    return _save(fig, filepath)


def plot_replica_distribution(
    replica_values: Sequence[float] | dict[str, Sequence[float]],
    *,
    title: str = "KMC replica distribution",
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """KMC replica/seed distribution as violin plots.

    This is the single shared implementation;
    :func:`hetkin.plots.uncertainty.plot_replica_distribution` re-exports it.
    """
    import importlib

    plot_ensemble_distribution = importlib.import_module(
        "hetkin.plots.uncertainty"
    ).plot_ensemble_distribution
    data = replica_values if isinstance(replica_values, dict) else {"observable": replica_values}
    return cast(
        "MatplotlibFigure",
        plot_ensemble_distribution(
            data,
            kind="violin",
            title=title,
            filepath=filepath,
        ),
    )


def plot_cumulative_event_counts(
    times: Sequence[float],
    event_counts: dict[str, Sequence[int]],
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Cumulative mechanism event counts versus physical time."""
    configure_matplotlib()
    x = np.asarray(times, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("times must be a non-empty one-dimensional sequence")
    fig, ax = _plt().subplots(figsize=(7.2, 4.7), layout="constrained")
    for label, values in event_counts.items():
        array = np.asarray(values, dtype=float)
        if array.shape != x.shape:
            raise ValueError(f"event count series {label!r} must align with times")
        ax.step(x, array, where="post", label=label)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative events")
    ax.set_title("Cumulative event counts")
    from hetkin.plots.style import place_legend

    place_legend(ax)
    return _save(fig, filepath)


def plot_kmc_steady_state_summary(
    result: Any,
    *,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Mean coverages, process TOFs, event counts, and durations on separate axes."""

    theme = configure_matplotlib()
    required = (
        "mean_coverages",
        "process_tofs",
        "warmup_events",
        "production_events",
        "warmup_time_s",
        "production_time_s",
        "converged",
    )
    missing = [name for name in required if not hasattr(result, name)]
    if missing:
        raise ValueError(f"KMC summary requires recorded diagnostics: {missing}")
    coverages = result.mean_coverages
    tofs = result.process_tofs
    fig, axes = _plt().subplots(2, 2, figsize=(11.5, 8.0), layout="constrained")
    flat = axes.ravel()

    if coverages:
        labels = list(coverages)
        flat[0].barh(
            range(len(labels)),
            [coverages[label] for label in labels],
            color=theme.categorical_colors[0],
            edgecolor=theme.spine_color,
        )
        flat[0].set_yticks(range(len(labels)), labels)
        flat[0].invert_yaxis()
        flat[0].set_xlabel("Mean fractional coverage")
    else:
        add_empty_state(flat[0], "No recorded mean coverages")
    flat[0].set_title("Mean coverages")

    if tofs:
        labels = list(tofs)
        flat[1].barh(
            range(len(labels)),
            [tofs[label] for label in labels],
            color=theme.categorical_colors[1],
            edgecolor=theme.spine_color,
        )
        flat[1].set_yticks(range(len(labels)), labels)
        flat[1].invert_yaxis()
        flat[1].set_xlabel("TOF (events site$^{-1}$ s$^{-1}$)")
    else:
        add_empty_state(flat[1], "No recorded process TOFs")
    flat[1].set_title("Process TOFs")

    phase_labels = ("Warmup", "Production")
    flat[2].bar(
        phase_labels,
        (int(result.warmup_events), int(result.production_events)),
        color=theme.categorical_colors[:2],
        edgecolor=theme.spine_color,
    )
    flat[2].set_ylabel("Event count")
    flat[2].set_title("Simulation events")
    flat[3].bar(
        phase_labels,
        (float(result.warmup_time_s), float(result.production_time_s)),
        color=theme.categorical_colors[2:4],
        edgecolor=theme.spine_color,
    )
    flat[3].set_ylabel("Simulated duration (s)")
    flat[3].set_title("Simulation time")
    state = "converged" if bool(result.converged) else "not converged"
    fig.suptitle(f"KMC steady-state summary — {state}")
    return _save(fig, filepath)
