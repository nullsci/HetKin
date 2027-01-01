#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Publication-quality volcano plots with Sabatier analysis overlay.

Provides CatMAP-style volcano figures for activity and selectivity over
2D descriptor surfaces, with optional Sabatier peak markers, limiting-leg
ridgelines, and reference-material annotations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

from hetkin.analysis.sabatier import SabatierAnalysis, SurfaceAnnotation
from hetkin.plots.grid2d import DescriptorSurface2D

from ._diagnostics import warn_plot_degradation
from ._save import save_figure

# ---------------------------------------------------------------------------
# Default contour levels: log10(TOF) from -14 to +2
# ---------------------------------------------------------------------------

_DEFAULT_CONTOUR_LEVELS: list[float] = list(range(-14, 4, 2))


def _draw_annotations(
    ax: matplotlib.axes.Axes,
    annotations: Sequence[SurfaceAnnotation],
) -> None:
    """Draw reference-material markers and labels on an axes."""
    for ann in annotations:
        ax.scatter(
            [ann.x_ev],
            [ann.y_ev],
            marker="D",
            s=60,
            c=[ax.get_facecolor()],
            edgecolors=[ax.spines["left"].get_edgecolor()],
            linewidths=0.8,
            zorder=15,
        )
        ax.annotate(
            ann.label,
            (ann.x_ev, ann.y_ev),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            fontweight="bold",
            zorder=16,
        )


def plot_activity_volcano(
    tof_surface: DescriptorSurface2D,
    *,
    sabatier: SabatierAnalysis | None = None,
    contour_levels: Sequence[float] | None = None,
    reference_materials: Sequence[SurfaceAnnotation] | None = None,
    colormap: str = "RdYlBu_r",
    show_peak: bool = True,
    show_legs: bool = True,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | None = None,
) -> matplotlib.figure.Figure:
    """Publication-quality volcano plot with Sabatier analysis overlay.

    Parameters
    ----------
    tof_surface:
        ``DescriptorSurface2D`` with log10(TOF) values (shape ``(ny, nx)``).
    sabatier:
        Optional ``SabatierAnalysis`` result. When provided the peak marker
        and limiting-leg ridgelines are drawn.
    contour_levels:
        Explicit contour levels in log10(TOF) units.
        Default: ``[-14, -12, ..., 2]``.
    reference_materials:
        Optional sequence of ``SurfaceAnnotation`` for reference materials
        (e.g. Pt(111), Pd(111)).
    colormap:
        Matplotlib colormap name. Default ``"RdYlBu_r"`` (diverging).
    show_peak:
        Draw a star marker at the Sabatier optimum.
    show_legs:
        Draw dashed ridgelines for the Sabatier legs.
    ax:
        Existing ``matplotlib.axes.Axes`` to plot into. Creates a new figure
        if ``None``.
    filepath:
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import (
        apply_publication_axes,
        configure_matplotlib,
        place_legend,
        style_colorbar,
    )

    theme = configure_matplotlib()
    if contour_levels is None:
        contour_levels = _DEFAULT_CONTOUR_LEVELS

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.7), layout="constrained")
    else:
        fig = cast("matplotlib.figure.Figure", ax.figure)

    x_vals = np.array(tof_surface.x_values)
    y_vals = np.array(tof_surface.y_values)
    values = np.asarray(tof_surface.values, dtype=float)

    # 1. pcolormesh of log10(TOF)
    pcm = ax.pcolormesh(
        x_vals,
        y_vals,
        values,
        cmap=colormap,
        shading="auto",
    )
    cbar = plt.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(tof_surface.value_label or "log$_{10}$(TOF)")
    style_colorbar(cbar, spine_color=theme.spine_color)

    # 2. Contour lines
    finite_mask = np.isfinite(values)
    if finite_mask.any() and contour_levels:
        try:
            cs = ax.contour(
                x_vals,
                y_vals,
                values,
                levels=sorted(contour_levels),
                colors=[ax.spines["left"].get_edgecolor()],
                linewidths=0.6,
                alpha=0.5,
            )
            ax.clabel(cs, inline=True, fontsize=7, fmt="%.0f")
        except (RuntimeError, ValueError) as exc:
            warn_plot_degradation("activity-volcano contour overlay", exc)

    # 3. Sabatier peak marker
    if sabatier is not None and show_peak:
        ax.scatter(
            [sabatier.peak.x_ev],
            [sabatier.peak.y_ev],
            marker="*",
            s=250,
            c="gold",
            edgecolors=[ax.spines["left"].get_edgecolor()],
            linewidths=0.8,
            zorder=20,
            label=f"Peak (log$_{{10}}$TOF={sabatier.peak.log10_tof:.1f})",
        )

    # 4. Sabatier legs (ridgelines)
    if sabatier is not None and show_legs:
        leg_colors = theme.categorical_colors
        for i, leg in enumerate(sabatier.legs):
            color = leg_colors[i % len(leg_colors)]
            if leg.descriptor_line.shape[0] > 0:
                ax.plot(
                    leg.descriptor_line[:, 0],
                    leg.descriptor_line[:, 1],
                    linestyle="--",
                    linewidth=1.8,
                    color=color,
                    alpha=0.88,
                    zorder=18,
                    label=leg.label,
                )

    # 5. Reference material markers
    if reference_materials:
        _draw_annotations(ax, reference_materials)

    ax.set_xlabel(tof_surface.x_label)
    ax.set_ylabel(tof_surface.y_label)
    ax.set_title(tof_surface.title or "Activity Volcano")
    ax.set_xlim(float(x_vals.min()), float(x_vals.max()))
    ax.set_ylim(float(y_vals.min()), float(y_vals.max()))
    ax.margins(0.0)
    apply_publication_axes(ax)

    if sabatier is not None and (show_peak or show_legs):
        place_legend(ax)

    return save_figure(fig, filepath)


def plot_selectivity_volcano(
    selectivity_surface: DescriptorSurface2D,
    *,
    reference_materials: Sequence[SurfaceAnnotation] | None = None,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | None = None,
) -> matplotlib.figure.Figure:
    """Selectivity volcano plot (0-1 scale).

    Parameters
    ----------
    selectivity_surface:
        ``DescriptorSurface2D`` whose values are selectivity fractions in [0, 1].
    reference_materials:
        Optional sequence of ``SurfaceAnnotation`` for reference materials.
    ax:
        Existing ``matplotlib.axes.Axes``. Creates a new figure if ``None``.
    filepath:
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import apply_publication_axes, configure_matplotlib, style_colorbar

    theme = configure_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.7), layout="constrained")
    else:
        fig = cast("matplotlib.figure.Figure", ax.figure)

    x_vals = np.array(selectivity_surface.x_values)
    y_vals = np.array(selectivity_surface.y_values)
    values = np.asarray(selectivity_surface.values, dtype=float)

    pcm = ax.pcolormesh(
        x_vals,
        y_vals,
        values,
        cmap="RdBu",
        vmin=0.0,
        vmax=1.0,
        shading="auto",
    )
    cbar = plt.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(selectivity_surface.value_label or "Selectivity")
    style_colorbar(cbar, spine_color=theme.spine_color)

    # Contour at 50 % selectivity boundary
    try:
        ax.contour(
            x_vals,
            y_vals,
            values,
            levels=[0.5],
            colors=[ax.spines["left"].get_edgecolor()],
            linewidths=1.5,
            linestyles="-",
        )
    except (RuntimeError, ValueError) as exc:
        warn_plot_degradation("selectivity-volcano contour overlay", exc)

    if reference_materials:
        _draw_annotations(ax, reference_materials)

    ax.set_xlabel(selectivity_surface.x_label)
    ax.set_ylabel(selectivity_surface.y_label)
    ax.set_title(selectivity_surface.title or "Selectivity Volcano")
    ax.set_xlim(float(x_vals.min()), float(x_vals.max()))
    ax.set_ylim(float(y_vals.min()), float(y_vals.max()))
    ax.margins(0.0)
    apply_publication_axes(ax)
    return save_figure(fig, filepath)


def plot_volcano_summary(
    tof_surfaces: dict[str, DescriptorSurface2D],
    *,
    reference_materials: Sequence[SurfaceAnnotation] | None = None,
    ncols: int = 2,
    filepath: str | None = None,
) -> matplotlib.figure.Figure:
    """Multi-panel volcano summary for multiple products.

    Parameters
    ----------
    tof_surfaces:
        Dict mapping product species name to its ``DescriptorSurface2D``.
    reference_materials:
        Annotations drawn on every panel.
    ncols:
        Number of columns in the subplot grid.
    filepath:
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, style_colorbar

    theme = configure_matplotlib()
    n = len(tof_surfaces)
    if n == 0:
        fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
        ax.text(0.5, 0.5, "No surfaces", ha="center", va="center", transform=ax.transAxes)
        return save_figure(fig, filepath)

    nrows = max(1, -(-n // ncols))  # ceil division
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.8 * ncols, 3.9 * nrows), squeeze=False, layout="constrained"
    )

    for idx, (species_name, surface) in enumerate(tof_surfaces.items()):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row][col]

        analysis = None
        try:
            from hetkin.analysis.sabatier import sabatier_analysis

            analysis = sabatier_analysis(surface, species=species_name)
        except ValueError as exc:
            warn_plot_degradation(f"Sabatier analysis for {species_name!r}", exc)

        x_vals = np.array(surface.x_values)
        y_vals = np.array(surface.y_values)
        values = np.asarray(surface.values, dtype=float)

        pcm = ax.pcolormesh(
            x_vals,
            y_vals,
            values,
            cmap="RdYlBu_r",
            shading="auto",
        )
        cbar = plt.colorbar(pcm, ax=ax, pad=0.02)
        style_colorbar(cbar, spine_color=theme.spine_color)

        finite_mask = np.isfinite(values)
        if finite_mask.any():
            try:
                ax.contour(
                    x_vals,
                    y_vals,
                    values,
                    levels=_DEFAULT_CONTOUR_LEVELS,
                    colors=[ax.spines["left"].get_edgecolor()],
                    linewidths=0.4,
                    alpha=0.4,
                )
            except (RuntimeError, ValueError) as exc:
                warn_plot_degradation(f"volcano-summary contour for {species_name!r}", exc)

        if analysis is not None:
            ax.scatter(
                [analysis.peak.x_ev],
                [analysis.peak.y_ev],
                marker="*",
                s=180,
                c="gold",
                edgecolors=[ax.spines["left"].get_edgecolor()],
                linewidths=0.6,
                zorder=20,
            )

        if reference_materials:
            _draw_annotations(ax, reference_materials)

        ax.set_xlabel(surface.x_label)
        ax.set_ylabel(surface.y_label)
        ax.set_title(species_name)

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row][col].set_visible(False)

    return save_figure(fig, filepath)


__all__ = [
    "plot_activity_volcano",
    "plot_selectivity_volcano",
    "plot_volcano_summary",
]
