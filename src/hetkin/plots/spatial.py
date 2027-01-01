#!/usr/bin/env python3
"""Static KMC lattice, site-activity, and replica spatial figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib
from hetkin.plots.style import configure_matplotlib, make_figure, style_colorbar

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _normalize_codes(
    snapshot: Sequence[int] | np.ndarray,
    code_to_token: Mapping[int, str],
) -> tuple[np.ndarray, list[int], list[str]]:
    state = np.asarray(snapshot, dtype=int)
    codes = sorted(int(code) for code in np.unique(state))
    missing = [code for code in codes if code not in code_to_token]
    if missing:
        raise ValueError(f"snapshot contains unmapped species codes: {missing}")
    dense = np.zeros_like(state, dtype=int)
    for dense_code, source_code in enumerate(codes):
        dense[state == source_code] = dense_code
    return dense, codes, [str(code_to_token[code]) for code in codes]


def plot_lattice_snapshot(
    snapshot: Sequence[int] | np.ndarray,
    code_to_token: Mapping[int, str],
    *,
    grid_shape: tuple[int, int] | None = None,
    title: str = "Lattice occupancy snapshot",
    filepath: str | Path | None = None,
) -> Figure:
    """Publication-ready static 2D occupancy snapshot."""

    theme = configure_matplotlib()
    state = np.asarray(snapshot, dtype=int)
    if state.ndim == 1:
        if grid_shape is None:
            side = int(round(np.sqrt(state.size)))
            if side * side != state.size:
                raise ValueError("grid_shape is required for a non-square flat snapshot")
            grid_shape = (side, side)
        if int(np.prod(grid_shape)) != state.size:
            raise ValueError("grid_shape does not match snapshot size")
        state = state.reshape(grid_shape)
    elif state.ndim != 2:
        raise ValueError("snapshot must be one- or two-dimensional")
    dense, codes, labels = _normalize_codes(state, code_to_token)
    colors = [theme.categorical_colors[index % len(theme.categorical_colors)] for index in codes]
    require_matplotlib(feature="lattice spatial plots")
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(codes) + 1) - 0.5, len(codes))
    fig, raw_ax = make_figure(panel_width=5.2, panel_height=5.0)
    ax = cast("Axes", raw_ax)
    image = ax.imshow(dense, cmap=cmap, norm=norm, interpolation="nearest", origin="lower")
    colorbar = fig.colorbar(image, ax=ax, ticks=range(len(labels)), shrink=0.82, pad=0.04)
    colorbar.ax.set_yticklabels(labels)
    style_colorbar(colorbar, spine_color=theme.spine_color)
    ax.set_xlabel("Lattice x")
    ax.set_ylabel("Lattice y")
    ax.set_title(title)
    return save_figure(fig, filepath)


def plot_lattice_snapshot_grid(
    snapshots: Sequence[Sequence[int] | np.ndarray],
    code_to_token: Mapping[int, str],
    *,
    grid_shape: tuple[int, int],
    labels: Sequence[str] | None = None,
    columns: int = 3,
    filepath: str | Path | None = None,
) -> Figure:
    """Small-multiple grid of lattice snapshots with a shared legend."""

    theme = configure_matplotlib()
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    ncols = max(1, min(int(columns), len(snapshots)))
    nrows = int(np.ceil(len(snapshots) / ncols))
    fig, raw_axes = make_figure(
        nrows=nrows, ncols=ncols, panel_width=3.6, panel_height=3.4, squeeze=False
    )
    axes = np.asarray(raw_axes).ravel()
    all_codes = sorted({int(code) for snapshot in snapshots for code in np.unique(snapshot)})
    missing = [code for code in all_codes if code not in code_to_token]
    if missing:
        raise ValueError(f"snapshots contain unmapped codes: {missing}")
    colors = [
        theme.categorical_colors[index % len(theme.categorical_colors)] for index in all_codes
    ]
    require_matplotlib(feature="lattice spatial plots")
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(all_codes) + 1) - 0.5, len(all_codes))
    lookup = {code: index for index, code in enumerate(all_codes)}
    image = None
    for index, snapshot in enumerate(snapshots):
        state = np.asarray(snapshot, dtype=int).reshape(grid_shape)
        dense = np.vectorize(lookup.__getitem__)(state)
        image = axes[index].imshow(
            dense, cmap=cmap, norm=norm, interpolation="nearest", origin="lower"
        )
        axes[index].set_title(labels[index] if labels is not None else f"Snapshot {index}")
        axes[index].set_xticks([])
        axes[index].set_yticks([])
    for axis in axes[len(snapshots) :]:
        axis.set_visible(False)
    if image is not None:
        colorbar = fig.colorbar(
            image,
            ax=[axis for axis in axes[: len(snapshots)]],
            ticks=range(len(all_codes)),
            shrink=0.75,
        )
        colorbar.ax.set_yticklabels([code_to_token[code] for code in all_codes])
        style_colorbar(colorbar, spine_color=theme.spine_color)
    return save_figure(fig, filepath)


def plot_site_activity_map(
    activity: Sequence[float] | np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    positions: Sequence[Sequence[float]] | np.ndarray | None = None,
    title: str = "Site event activity",
    colorbar_label: str = "Event count",
    filepath: str | Path | None = None,
) -> Figure:
    """Spatial heatmap/scatter of already-counted per-site activity."""

    theme = configure_matplotlib()
    values = np.asarray(activity, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).any():
        raise ValueError("activity must be a one-dimensional array with finite values")
    fig, raw_ax = make_figure(panel_width=5.4, panel_height=4.8)
    ax = cast("Axes", raw_ax)
    image: Any
    if positions is not None:
        xyz = np.asarray(positions, dtype=float)
        if xyz.ndim != 2 or xyz.shape[0] != values.size or xyz.shape[1] < 2:
            raise ValueError("positions must have shape (n_sites, 2+) aligned with activity")
        image = ax.scatter(
            xyz[:, 0],
            xyz[:, 1],
            c=values,
            cmap=theme.sequential_cmap,
            s=55,
            edgecolor=theme.spine_color,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="datalim")
    else:
        if grid_shape is None or int(np.prod(grid_shape)) != values.size:
            raise ValueError("grid_shape must align with activity when positions are absent")
        image = ax.imshow(
            values.reshape(grid_shape),
            cmap=theme.sequential_cmap,
            origin="lower",
            interpolation="nearest",
        )
        ax.set_xlabel("Lattice x")
        ax.set_ylabel("Lattice y")
    cbar = fig.colorbar(image, ax=ax, label=colorbar_label, shrink=0.85)
    style_colorbar(cbar, spine_color=theme.spine_color)
    ax.set_title(title)
    return save_figure(fig, filepath)


def plot_site_occupancy_raster(
    trace: Any,
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Time×site occupancy raster for a SiteResolvedTrace-like object."""

    theme = configure_matplotlib()
    times = np.asarray(trace.times, dtype=float)
    codes = np.asarray(trace.site_codes, dtype=int)
    if codes.ndim != 2 or codes.shape[0] != times.size:
        raise ValueError("site_codes must have shape (n_times, n_sites)")
    fig, raw_ax = make_figure(panel_width=8.0, panel_height=4.8)
    ax = cast("Axes", raw_ax)
    image = ax.imshow(
        codes.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap=theme.sequential_cmap,
        extent=(float(times[0]), float(times[-1]), -0.5, codes.shape[1] - 0.5),
    )
    cbar = fig.colorbar(image, ax=ax, label="Occupancy code", shrink=0.85)
    style_colorbar(cbar, spine_color=theme.spine_color)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Site index")
    ax.set_title("Site-resolved occupancy raster")
    return save_figure(fig, filepath)


def plot_replica_spatial_statistics(
    states: Sequence[Sequence[int] | np.ndarray],
    *,
    occupied_codes: Sequence[int] | None = None,
    grid_shape: tuple[int, int],
    filepath: str | Path | None = None,
) -> Figure:
    """Final occupancy probability and cross-replica standard deviation."""

    values = np.asarray(states, dtype=int)
    if values.ndim != 2 or values.shape[1] != int(np.prod(grid_shape)):
        raise ValueError("states must have shape (n_replicas, n_sites)")
    occupied = values != 0 if occupied_codes is None else np.isin(values, occupied_codes)
    probability = occupied.mean(axis=0).reshape(grid_shape)
    deviation = occupied.std(axis=0).reshape(grid_shape)
    fig, raw_axes = make_figure(nrows=1, ncols=2, panel_width=4.8)
    axes = np.asarray(raw_axes).ravel()
    for ax, grid, title in zip(
        axes,
        (probability, deviation),
        ("Occupancy probability", "Replica standard deviation"),
        strict=True,
    ):
        image = ax.imshow(
            grid, origin="lower", vmin=0.0, vmax=1.0, cmap="viridis", interpolation="nearest"
        )
        fig.colorbar(image, ax=ax, shrink=0.82)
        ax.set_title(title)
        ax.set_xlabel("Lattice x")
        ax.set_ylabel("Lattice y")
    return save_figure(fig, filepath)


__all__ = [
    "plot_lattice_snapshot",
    "plot_lattice_snapshot_grid",
    "plot_replica_spatial_statistics",
    "plot_site_activity_map",
    "plot_site_occupancy_raster",
]
