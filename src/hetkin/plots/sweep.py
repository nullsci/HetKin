#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Plotting helpers for descriptor-space sweep results (volcano plots).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from ._diagnostics import warn_plot_degradation

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

    from hetkin.sweep.descriptor import SweepResult

from ._save import save_figure


def plot_volcano(
    result: SweepResult,
    *,
    observable: str = "turnover_frequencies",
    species: str,
    log_scale: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    n_contours: int = 8,
    descriptor_points: list[tuple[float, float, str]] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | Path | None = None,
) -> matplotlib.axes.Axes | matplotlib.figure.Figure:
    """Plot a 2D volcano map of a catalytic observable over descriptor space.

    Parameters
    ----------
    result:
        Output from ``DescriptorSweep.run()``.
    observable:
        Which observable dict to plot: ``"turnover_frequencies"``,
        ``"net_rates"``, or ``"surface_coverages"``.
    species:
        The key to extract from the observable dict.
    log_scale:
        Plot ``log10(|value|)`` if ``True``.
    vmin, vmax:
        Color axis limits.  ``None`` = auto.
    cmap:
        Matplotlib colormap name.
    n_contours:
        Number of contour lines to overlay.
    descriptor_points:
        Optional list of ``(ex, ey, label)`` tuples marking individual DFT
        reference materials on the volcano map.
    xlabel, ylabel, title:
        Axis labels and figure title.  Defaults are derived from the grid.
    ax:
        Existing ``matplotlib.Axes`` to plot into.  Creates a new figure if
        ``None``.
    filepath:
        Optional output path; when given, the figure is finalized and saved
        through the shared :func:`save_figure` convention and the figure is
        returned instead of the axes.

    Returns
    -------
    matplotlib.axes.Axes | matplotlib.figure.Figure
        The axes with the plot, or the saved figure when ``filepath`` is given.
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import apply_publication_axes, configure_matplotlib, style_colorbar

    theme = configure_matplotlib()
    obs_map = {
        "turnover_frequencies": result.turnover_frequencies,
        "net_rates": result.net_rates,
        "surface_coverages": result.surface_coverages,
        "tof": result.turnover_frequencies,
        "coverages": result.surface_coverages,
        "rates": result.net_rates,
    }
    if observable not in obs_map:
        raise KeyError(
            f"observable {observable!r} not recognised. " f"Choose from: {list(obs_map)}"
        )
    data_dict = obs_map[observable]
    if species not in data_dict:
        raise KeyError(
            f"species/label {species!r} not in observable. " f"Available: {list(data_dict)}"
        )

    nx, ny = result.grid.nx_ny()
    x_vals = result.grid.x_values()
    y_vals = result.grid.y_values()
    data = data_dict[species].copy()

    # Mask unconverged points
    data[~result.converged] = np.nan

    if log_scale:
        with np.errstate(divide="ignore", invalid="ignore"):
            plot_data = np.log10(np.abs(data))
        cbar_label = rf"log$_{{10}}$ |{species}|"
    else:
        plot_data = data
        cbar_label = species

    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 4.6), layout="constrained")

    # Filled contour map
    pcm = ax.pcolormesh(
        x_vals,
        y_vals,
        plot_data.T,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
    )
    cbar = plt.colorbar(pcm, ax=ax, label=cbar_label)
    style_colorbar(cbar, spine_color=theme.spine_color)

    # Contour lines
    finite_mask = np.isfinite(plot_data)
    if finite_mask.any() and n_contours > 0:
        try:
            ax.contour(
                x_vals,
                y_vals,
                plot_data.T,
                levels=n_contours,
                colors=[plt.rcParams["axes.edgecolor"]],
                linewidths=0.5,
                alpha=0.5,
            )
        except (RuntimeError, ValueError) as exc:
            warn_plot_degradation("descriptor-sweep volcano contour", exc)

    # Mark unconverged region
    if not result.converged.all():
        unconverged_data = np.where(~result.converged, 1.0, np.nan)
        ax.pcolormesh(
            x_vals,
            y_vals,
            unconverged_data.T,
            cmap="Reds",
            alpha=0.3,
            shading="auto",
        )

    # Reference material markers
    if descriptor_points:
        for ex, ey, label in descriptor_points:
            ax.scatter(
                [ex],
                [ey],
                marker="*",
                s=150,
                c=[plt.rcParams["axes.facecolor"]],
                edgecolors=[plt.rcParams["axes.edgecolor"]],
                zorder=10,
            )
            ax.annotate(label, (ex, ey), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_xlabel(xlabel or f"E({result.grid.x_species}) [eV]")
    ax.set_ylabel(ylabel or f"E({result.grid.y_species}) [eV]")
    ax.set_title(title or f"Volcano: {species}")
    apply_publication_axes(ax)
    if filepath is None:
        return ax
    return save_figure(cast("matplotlib.figure.Figure", ax.figure), filepath)


def plot_coverage_map(
    result: SweepResult,
    species: str,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap: str = "plasma",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | Path | None = None,
) -> matplotlib.axes.Axes | matplotlib.figure.Figure:
    """Plot a 2D coverage map over descriptor space."""
    return plot_volcano(
        result,
        observable="surface_coverages",
        species=species,
        log_scale=False,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title or f"Coverage: {species}",
        ax=ax,
        filepath=filepath,
    )


def plot_drc_map(
    result: SweepResult,
    *,
    step: str,
    vmin: float = -1.0,
    vmax: float = 1.0,
    cmap: str = "RdBu_r",
    n_contours: int = 5,
    descriptor_points: list[tuple[float, float, str]] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | Path | None = None,
) -> matplotlib.axes.Axes | matplotlib.figure.Figure:
    """Plot a 2D degree-of-rate-control (DRC) map over descriptor space.

    Requires the sweep to have been run with ``compute_drc=True``.

    Parameters
    ----------
    result:
        Output from ``DescriptorSweep.run(compute_drc=True)``.
    step:
        Elementary step label whose X_RC coefficient is plotted
        (e.g. ``"react"``).
    vmin, vmax:
        Color axis limits for the DRC value (typically −1 to +1).
    cmap:
        Diverging colormap (default: ``"RdBu_r"``).
    n_contours:
        Number of contour lines to overlay.
    descriptor_points:
        Optional ``(ex, ey, label)`` tuples marking DFT reference materials.
    xlabel, ylabel, title:
        Axis labels and figure title.
    ax:
        Existing axes to plot into; creates a new figure if ``None``.
    filepath:
        Optional output path; when given, the figure is finalized and saved
        through the shared :func:`save_figure` convention and the figure is
        returned instead of the axes.
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import apply_publication_axes, configure_matplotlib, style_colorbar

    theme = configure_matplotlib()
    if result.drc is None:
        raise ValueError("SweepResult.drc is None — rerun the sweep with compute_drc=True")
    if step not in result.drc:
        raise KeyError(f"step {step!r} not found in drc. " f"Available steps: {list(result.drc)}")

    x_vals = result.grid.x_values()
    y_vals = result.grid.y_values()
    data = result.drc[step].copy()
    data[~result.converged] = np.nan

    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 4.6), layout="constrained")

    pcm = ax.pcolormesh(
        x_vals,
        y_vals,
        data.T,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
    )
    cbar = plt.colorbar(pcm, ax=ax, label=f"X_RC ({step})")
    style_colorbar(cbar, spine_color=theme.spine_color)

    finite_mask = np.isfinite(data)
    if finite_mask.any() and n_contours > 0:
        try:
            ax.contour(
                x_vals,
                y_vals,
                data.T,
                levels=n_contours,
                colors=[theme.spine_color],
                linewidths=0.5,
                alpha=0.45,
            )
        except (RuntimeError, ValueError) as exc:
            warn_plot_degradation("descriptor-sweep DRC contour", exc)

    if descriptor_points:
        for ex, ey, label in descriptor_points:
            ax.scatter(
                [ex],
                [ey],
                marker="*",
                s=150,
                c=[plt.rcParams["axes.facecolor"]],
                edgecolors=[plt.rcParams["axes.edgecolor"]],
                zorder=10,
            )
            ax.annotate(label, (ex, ey), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_xlabel(xlabel or f"E({result.grid.x_species}) [eV]")
    ax.set_ylabel(ylabel or f"E({result.grid.y_species}) [eV]")
    ax.set_title(title or f"DRC: {step}")
    apply_publication_axes(ax)
    if filepath is None:
        return ax
    return save_figure(cast("matplotlib.figure.Figure", ax.figure), filepath)


def plot_sweep_summary(
    result: SweepResult,
    *,
    tof_species: str | None = None,
    figsize: tuple[float, float] = (14, 4),
    filepath: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot a 3-panel summary: TOF volcano, convergence map, and top coverage.

    Parameters
    ----------
    result:
        Sweep result to visualise.
    tof_species:
        Gas species for the TOF volcano panel.  Defaults to the first available.
    figsize:
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib

    configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")

    # Panel 1: TOF volcano
    tof_key = tof_species or (
        list(result.turnover_frequencies.keys())[0] if result.turnover_frequencies else None
    )
    if tof_key:
        plot_volcano(result, observable="turnover_frequencies", species=tof_key, ax=axes[0])
    else:
        axes[0].text(0.5, 0.5, "No TOF data", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("TOF")

    # Panel 2: convergence map
    nx, ny = result.grid.nx_ny()
    x_vals = result.grid.x_values()
    y_vals = result.grid.y_values()
    axes[1].pcolormesh(
        x_vals,
        y_vals,
        result.converged.T.astype(float),
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        shading="auto",
    )
    conv_pct = 100.0 * result.converged.sum() / result.converged.size
    axes[1].set_title(f"Converged ({conv_pct:.0f}%)")
    axes[1].set_xlabel(f"E({result.grid.x_species}) [eV]")
    axes[1].set_ylabel(f"E({result.grid.y_species}) [eV]")

    # Panel 3: top coverage species
    cov_keys = [k for k in result.surface_coverages if k != "*"]
    if cov_keys:
        dominant_key = max(
            cov_keys,
            key=lambda key: np.nanmean(result.surface_coverages[key]),
        )
        plot_coverage_map(result, dominant_key, ax=axes[2])
    else:
        axes[2].text(
            0.5, 0.5, "No coverage data", ha="center", va="center", transform=axes[2].transAxes
        )
        axes[2].set_title("Coverage")

    return save_figure(fig, filepath)


def plot_sweep_convergence(
    result: SweepResult, *, filepath: str | None = None
) -> matplotlib.figure.Figure:
    """Standalone success/failure mask for a descriptor sweep."""
    import matplotlib.pyplot as plt

    from hetkin.plots.style import publication_style, style_colorbar

    # Local style context: identical rcParams to configure_matplotlib() during
    # figure creation and saving, but the caller's rcParams are restored after.
    with publication_style():
        fig, ax = plt.subplots(figsize=(6.8, 5.0), layout="constrained")
        image = ax.pcolormesh(
            result.grid.x_values(),
            result.grid.y_values(),
            result.converged.T.astype(float),
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            shading="auto",
        )
        success = 100.0 * np.mean(result.converged)
        cbar = fig.colorbar(image, ax=ax, ticks=(0, 1), label="0 failed / 1 converged")
        style_colorbar(cbar)
        ax.set_xlabel(f"E({result.grid.x_species}) [eV]")
        ax.set_ylabel(f"E({result.grid.y_species}) [eV]")
        ax.set_title(f"Sweep convergence ({success:.1f}% success)")
        return save_figure(fig, filepath)


def plot_sweep_failure_summary(
    result: SweepResult, *, filepath: str | None = None
) -> matplotlib.figure.Figure:
    """Failure-reason histogram, including unclassified non-convergence."""
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, wrap_label

    theme = configure_matplotlib()
    reasons = dict(result.failure_reasons)
    classified = sum(reasons.values())
    unclassified = max(0, result.failed_point_count - classified)
    if unclassified:
        reasons["non-convergence without exception"] = unclassified
    fig, ax = plt.subplots(figsize=(8.0, max(3.4, 0.45 * len(reasons) + 1.8)), layout="constrained")
    if reasons:
        labels = list(reasons)
        values = [reasons[label] for label in labels]
        ax.barh(range(len(labels)), values, color=theme.negative_color)
        ax.set_yticks(range(len(labels)), [wrap_label(label, width=55) for label in labels])
        ax.invert_yaxis()
        ax.set_xlabel("Failed grid points")
    else:
        ax.text(0.5, 0.5, "No sweep failures", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(f"Sweep failure summary ({result.failed_point_count} failed)")
    return save_figure(fig, filepath)


def plot_sweep_status_maps(
    result: SweepResult,
    *,
    iterations: np.ndarray | None = None,
    wall_times_s: np.ndarray | None = None,
    residual_norms: np.ndarray | None = None,
    filepath: str | None = None,
) -> matplotlib.figure.Figure:
    """Convergence plus optional caller-retained iteration/time/residual maps.

    ``SweepResult`` does not retain those per-point diagnostics, so they are
    explicit optional inputs rather than inferred values.
    """
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, style_colorbar

    configure_matplotlib()
    panels: list[tuple[str, np.ndarray, str]] = [
        ("Convergence", result.converged.astype(float), "RdYlGn")
    ]
    for title, values, cmap in (
        ("Iterations", iterations, "viridis"),
        ("Wall time (s)", wall_times_s, "magma"),
        ("Residual norm", residual_norms, "plasma"),
    ):
        if values is not None:
            array = np.asarray(values, dtype=float)
            if array.shape != result.converged.shape:
                raise ValueError(f"{title} map must match sweep grid shape")
            panels.append((title, array, cmap))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.2 * len(panels), 4.5), layout="constrained", squeeze=False
    )
    for ax, (title, grid, cmap) in zip(axes.ravel(), panels, strict=True):
        image = ax.pcolormesh(
            result.grid.x_values(),
            result.grid.y_values(),
            np.ma.masked_invalid(grid.T),
            cmap=cmap,
            shading="auto",
        )
        cbar = fig.colorbar(image, ax=ax, shrink=0.82, pad=0.03)
        style_colorbar(cbar)
        ax.set_title(title)
        ax.set_xlabel(f"E({result.grid.x_species}) [eV]")
        ax.set_ylabel(f"E({result.grid.y_species}) [eV]")
    return save_figure(fig, filepath)
