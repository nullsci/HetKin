#!/usr/bin/env python3
"""Uncertainty, ensemble, and confidence visualizations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hetkin.plots.kmc import plot_replica_distribution as kmc_plot_replica_distribution
from hetkin.plots.style import (
    configure_matplotlib,
    make_figure,
    place_legend,
    style_colorbar,
)

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def plot_ensemble_confidence_band(
    coordinate: Sequence[float],
    members: Sequence[Sequence[float]] | np.ndarray,
    *,
    label: str = "ensemble",
    confidence: float = 0.95,
    interval_semantics: str = "ensemble",
    title: str | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Ensemble mean with a central member or bootstrap-mean interval.

    ``interval_semantics='ensemble'`` is a prediction/member interval. Use
    ``'bootstrap_mean'`` only when rows are bootstrap estimates of the mean.
    """

    theme = configure_matplotlib()
    x = np.asarray(coordinate, dtype=float)
    values = np.asarray(members, dtype=float)
    if values.ndim != 2 or values.shape[1] != x.size:
        raise ValueError("members must have shape (n_members, n_coordinate)")
    if interval_semantics not in {"ensemble", "bootstrap_mean"}:
        raise ValueError("interval_semantics must be 'ensemble' or 'bootstrap_mean'")
    finite_columns = np.any(np.isfinite(values), axis=0) & np.isfinite(x)
    if not bool(finite_columns.any()):
        raise ValueError("ensemble has no finite coordinate column")
    x = x[finite_columns]
    values = values[:, finite_columns]
    alpha = (1.0 - confidence) / 2.0
    mean = np.nanmean(values, axis=0)
    lower = np.nanquantile(values, alpha, axis=0)
    upper = np.nanquantile(values, 1.0 - alpha, axis=0)
    fig, raw_ax = make_figure()
    ax = cast("Axes", raw_ax)
    interval_label = (
        f"{confidence:.0%} bootstrap confidence interval for mean"
        if interval_semantics == "bootstrap_mean"
        else f"{confidence:.0%} ensemble interval"
    )
    ax.fill_between(x, lower, upper, color=theme.positive_color, alpha=0.22, label=interval_label)
    ax.plot(x, mean, color=theme.positive_color, linewidth=2.0, label=f"{label} mean")
    ax.set_xlabel("Condition")
    ax.set_ylabel(label)
    ax.set_title(
        title
        or (
            "Bootstrap confidence interval for ensemble mean"
            if interval_semantics == "bootstrap_mean"
            else "Ensemble prediction interval"
        )
    )
    place_legend(ax)
    return save_figure(fig, filepath)


def plot_ensemble_distribution(
    members: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    kind: str = "violin",
    title: str = "Ensemble distributions",
    filepath: str | Path | None = None,
) -> Figure:
    """Violin or box distributions at named conditions."""

    theme = configure_matplotlib()
    if isinstance(members, Mapping):
        names = tuple(members)
        arrays = [np.asarray(members[name], dtype=float) for name in names]
    else:
        values = np.asarray(members, dtype=float)
        if values.ndim != 2:
            raise ValueError("members must be a two-dimensional array")
        arrays = [values[:, index] for index in range(values.shape[1])]
        names = (
            tuple(labels)
            if labels is not None
            else tuple(str(index) for index in range(values.shape[1]))
        )
    clean = [array[np.isfinite(array)] for array in arrays]
    if any(array.size == 0 for array in clean):
        raise ValueError("every ensemble distribution needs at least one finite member")
    fig, raw_ax = make_figure(panel_width=max(6.0, 0.65 * len(names) + 3.5))
    ax = cast("Axes", raw_ax)
    positions = np.arange(1, len(clean) + 1)
    if kind == "violin":
        artists = ax.violinplot(clean, positions=positions, showmeans=True, showextrema=True)
        for body in cast(Sequence[Any], artists["bodies"]):
            body.set_facecolor(theme.positive_color)
            body.set_alpha(0.55)
    elif kind == "box":
        ax.boxplot(
            clean,
            positions=positions,
            patch_artist=True,
            boxprops={"facecolor": theme.positive_color, "alpha": 0.55},
        )
    else:
        raise ValueError("kind must be 'violin' or 'box'")
    ax.set_xticks(positions, names, rotation=35, ha="right")
    ax.set_ylabel("Value")
    ax.set_title(title)
    return save_figure(fig, filepath)


def plot_uncertainty_surface(
    x_values: Sequence[float],
    y_values: Sequence[float],
    uncertainty: Sequence[Sequence[float]] | np.ndarray,
    *,
    title: str = "Uncertainty surface",
    colorbar_label: str = "Standard deviation",
    filepath: str | Path | None = None,
) -> Figure:
    """Heatmap of a caller-computed uncertainty measure."""

    theme = configure_matplotlib()
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    grid = np.asarray(uncertainty, dtype=float)
    if grid.shape != (x.size, y.size):
        raise ValueError("uncertainty must have shape (len(x_values), len(y_values))")
    masked = np.ma.masked_invalid(grid.T)
    if masked.count() == 0:
        raise ValueError("uncertainty surface contains no finite values")
    cmap = (
        __import__("matplotlib").colormaps[theme.sequential_cmap].with_extremes(bad=theme.bad_color)
    )
    fig, raw_ax = make_figure()
    ax = cast("Axes", raw_ax)
    image = ax.pcolormesh(x, y, masked, shading="auto", cmap=cmap)
    cbar = fig.colorbar(image, ax=ax, label=colorbar_label, shrink=0.88, pad=0.03)
    style_colorbar(cbar, spine_color=theme.spine_color)
    ax.set_xlabel("Descriptor 1")
    ax.set_ylabel("Descriptor 2")
    ax.set_title(title)
    return save_figure(fig, filepath)


# Single shared implementation, re-exported under the module's public name so
# ``hetkin.plots.uncertainty`` and ``hetkin.plots.kmc`` expose one behaviour.
plot_replica_distribution = kmc_plot_replica_distribution


def plot_ensemble_parity(
    reference: Sequence[float],
    members: Sequence[Sequence[float]] | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Parity of reference values against ensemble means."""

    import importlib

    plot_parity = importlib.import_module("hetkin.plots.diagnostics").plot_parity

    values = np.asarray(members, dtype=float)
    if values.ndim != 2:
        raise ValueError("members must have shape (n_members, n_outputs)")
    return cast(
        "Figure",
        plot_parity(
            reference,
            np.nanmean(values, axis=0),
            labels=labels,
            title="Ensemble mean parity",
            filepath=filepath,
        ),
    )


__all__ = [
    "plot_ensemble_confidence_band",
    "plot_ensemble_distribution",
    "plot_ensemble_parity",
    "plot_replica_distribution",
    "plot_uncertainty_surface",
]
