#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Thermodynamic plots: Arrhenius, free-energy ladders, and
Cp/H/S/G fit diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.core.units import K_B_EV as _K_B_EV
from hetkin.plots.style import configure_matplotlib, publication_style

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure as ThermoFigure

    from hetkin.analysis.free_energy_diagram import FreeEnergyDiagram


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="thermochemistry plots")


FloatArray = NDArray[np.float64]


def _coerce_float(value: float | int, *, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc


def _save(fig: ThermoFigure, filepath: str | Path | None) -> ThermoFigure:
    return save_figure(fig, filepath)


def plot_arrhenius(
    temperatures: Sequence[float],
    rates: Sequence[float],
    *,
    ea_app_eV: float | None = None,
    filepath: str | Path | None = None,
    title: str = "Arrhenius plot",
) -> ThermoFigure:
    """Plot ln(r) vs 1/T and overlay a line with slope ``-Ea_app/k``."""

    # Local style context: identical rcParams to configure_matplotlib() during
    # figure creation and saving, but the caller's rcParams are restored after.
    with publication_style() as theme:
        temperature_array: FloatArray = np.asarray(temperatures, dtype=float)
        rate_array: FloatArray = np.asarray(rates, dtype=float)
        if temperature_array.shape != rate_array.shape or temperature_array.ndim != 1:
            raise ValueError("temperatures and rates must be matching one-dimensional arrays")
        mask = (
            np.isfinite(temperature_array)
            & (temperature_array > 0.0)
            & np.isfinite(rate_array)
            & (rate_array > 0.0)
        )
        if np.count_nonzero(mask) < 1:
            raise ValueError("Arrhenius plot requires at least one positive finite point")
        inv_T: FloatArray = 1.0 / temperature_array[mask]
        ln_r: FloatArray = np.log(rate_array[mask])

        fig, ax = _plt().subplots(figsize=(7, 4.5))
        ax.plot(inv_T, ln_r, "o-", color=theme.positive_color, label="model")
        if ea_app_eV is not None and np.count_nonzero(mask) >= 2:
            slope = -_coerce_float(ea_app_eV, field="ea_app_eV") / _K_B_EV
            intercept = ln_r.mean() - slope * inv_T.mean()
            line_x = np.linspace(float(np.min(inv_T)), float(np.max(inv_T)), 50)
            ax.plot(
                line_x,
                slope * line_x + intercept,
                "--",
                color="#d62728",
                lw=1.5,
                label=f"$E_a^{{app}}$ = {ea_app_eV:.3f} eV",
            )
            ax.legend(loc="best")
        ax.set_xlabel(r"$1/T$ (K$^{-1}$)")
        ax.set_ylabel(r"$\ln r$")
        ax.set_title(title)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
        return _save(fig, filepath)


def plot_free_energy_ladder(
    reactions: Sequence[Mapping[str, float]],
    *,
    temperature: float | None = None,
    potential: float | None = None,
    filepath: str | Path | None = None,
    title: str = "Free-energy ladder",
) -> ThermoFigure:
    """Step diagram of ``G_IS → G_TS → G_FS`` for a sequence of elementary steps.

    Each entry in ``reactions`` is a dict with keys ``label``, ``G_IS``,
    ``G_TS`` (optional; NaN hides the TS riser), ``G_FS`` in eV.
    """

    theme = configure_matplotlib()
    fig, ax = _plt().subplots(figsize=(max(7, 1.2 * len(reactions) + 2), 4.5))

    x = 0.0
    step_width = 1.0
    gap = 0.2
    for step in reactions:
        label = str(step.get("label", ""))
        g_is = _coerce_float(step["G_IS"], field="G_IS")
        g_fs = _coerce_float(step["G_FS"], field="G_FS")
        g_ts = _coerce_float(step.get("G_TS", np.nan), field="G_TS")
        # IS flat
        ax.hlines(g_is, x, x + step_width, colors=theme.positive_color, lw=2.0)
        ax.text(
            x + 0.5 * step_width,
            g_is + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=max(float(_plt().rcParams.get("font.size", 9.0)) - 1.0, 6.5),
        )
        # FS flat
        ax.hlines(
            g_fs,
            x + step_width + gap,
            x + 2 * step_width + gap,
            colors=theme.positive_color,
            lw=2.0,
        )
        # transition-state spike via a smooth riser
        if np.isfinite(g_ts):
            t_left = np.linspace(0.0, 0.5, 30)
            t_right = np.linspace(0.5, 1.0, 30)
            x_curve = np.concatenate(
                (x + step_width + gap * t_left, x + step_width + gap * t_right[1:])
            )
            y_left = g_is + (g_ts - g_is) * np.sin(np.pi * t_left)
            y_right = g_fs + (g_ts - g_fs) * np.sin(np.pi * t_right[1:])
            ax.plot(x_curve, np.concatenate((y_left, y_right)), color=theme.negative_color, lw=1.5)
        else:
            ax.plot(
                [x + step_width, x + step_width + gap],
                [g_is, g_fs],
                color=theme.positive_color,
                lw=1.0,
                linestyle=":",
            )
        x += step_width + gap

    if potential is not None or temperature is not None:
        annotation = []
        if temperature is not None:
            annotation.append(f"T = {_coerce_float(temperature, field='temperature'):.1f} K")
        if potential is not None:
            annotation.append(f"U = {_coerce_float(potential, field='potential'):+.3f} V")
        ax.text(
            0.02,
            0.96,
            "\n".join(annotation),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=max(float(_plt().rcParams.get("font.size", 9.0)) - 1.0, 6.5),
        )

    ax.set_xlabel("Reaction coordinate")
    ax.set_ylabel(r"Free energy (eV)")
    ax.set_title(title)
    ax.set_xticks([])
    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.35)
    return _save(fig, filepath)


def plot_free_energy_diagram(
    diagram: FreeEnergyDiagram,
    *,
    filepath: str | Path | None = None,
    title: str | None = None,
    show_barriers: bool = True,
    show_labels: bool = True,
    figsize: tuple[float, float] = (10, 6),
    ax: Any = None,
) -> ThermoFigure:
    """Plot a free energy diagram with horizontal state lines and TS arcs.

    Parameters
    ----------
    diagram:
        A :class:`FreeEnergyDiagram` computed by :func:`compute_free_energy_diagram`.
    filepath:
        If given, the figure is saved to this path.
    title:
        Plot title.  Defaults to ``"Free energy diagram (T = ... K)"``.
    show_barriers:
        Annotate barrier heights above transition-state arcs.
    show_labels:
        Show reaction labels below IS plateaus.
    figsize:
        Figure size in inches.
    ax:
        Pre-existing matplotlib axes.  A new figure is created when ``None``.
    """

    theme = configure_matplotlib()
    if ax is None:
        fig, ax = _plt().subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.get_figure()

    step_width = 1.0
    gap = 0.4
    x = 0.0

    for step in diagram.steps:
        g_is = step.G_IS
        g_fs = step.G_FS
        g_ts = step.G_TS

        ax.hlines(g_is, x, x + step_width, colors=theme.positive_color, lw=2.0)
        ax.hlines(
            g_fs,
            x + step_width + gap,
            x + 2 * step_width + gap,
            colors=theme.positive_color,
            lw=2.0,
        )

        if np.isfinite(g_ts):
            t_left = np.linspace(0.0, 0.5, 40)
            t_right = np.linspace(0.5, 1.0, 40)
            x_arc = np.concatenate(
                (x + step_width + gap * t_left, x + step_width + gap * t_right[1:])
            )
            y_left = g_is + (g_ts - g_is) * np.sin(np.pi * t_left)
            y_right = g_fs + (g_ts - g_fs) * np.sin(np.pi * t_right[1:])
            ax.plot(
                x_arc, np.concatenate((y_left, y_right)), "--", color=theme.negative_color, lw=1.5
            )
            if show_barriers:
                barrier = g_ts - g_is
                ax.annotate(
                    f"{barrier:.2f} eV",
                    xy=(x + step_width + gap * 0.5, g_ts),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=theme.negative_color,
                )
        else:
            ax.plot(
                [x + step_width, x + step_width + gap],
                [g_is, g_fs],
                color=theme.positive_color,
                lw=1.0,
                linestyle=":",
            )

        if show_labels:
            ax.text(
                x + 0.5 * step_width,
                g_is - 0.04,
                step.label,
                ha="center",
                va="top",
                fontsize=8,
            )

        x += step_width + gap

    if title is None:
        title = f"Free energy diagram (T = {diagram.temperature:.0f} K)"
    ax.set_title(title)
    ax.set_xlabel("Reaction coordinate")
    ax.set_ylabel("Free energy (eV)")
    ax.set_xticks([])
    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.35)
    return _save(fig, filepath)


def plot_thermochemistry_curves(
    temperatures: Sequence[float],
    quantities: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    quantity_units: Mapping[str, str] | None = None,
    temperature_unit: str = "K",
    filepath: str | Path | None = None,
) -> ThermoFigure:
    """Cp/H/S/G panels from explicitly computed quantities and declared units.

    ``quantity_units`` maps each supplied quantity to its physical unit. Missing
    unit declarations are labeled ``unit not specified`` rather than guessed.
    """
    from hetkin.plots.style import place_legend

    configure_matplotlib()
    x = np.asarray(temperatures, dtype=float)
    allowed = [(name, quantities[name]) for name in ("Cp", "H", "S", "G") if name in quantities]
    if not allowed:
        raise ValueError("quantities must contain at least one of Cp/H/S/G")
    ncols = 2 if len(allowed) > 1 else 1
    nrows = ceil(len(allowed) / ncols)
    fig, axes = _plt().subplots(
        nrows, ncols, figsize=(6.0 * ncols, 4.2 * nrows), layout="constrained", squeeze=False
    )
    flat = axes.ravel()
    quantity_names = {
        "Cp": "Heat capacity",
        "H": "Enthalpy",
        "S": "Entropy",
        "G": "Free energy",
    }
    panel_titles = {
        "Cp": r"$C_p(T)$",
        "H": r"$H(T)$",
        "S": r"$S(T)$",
        "G": r"$G(T)$",
    }
    declared_units = (
        {} if quantity_units is None else {str(k): str(v) for k, v in quantity_units.items()}
    )
    for ax, (quantity, series) in zip(flat, allowed, strict=False):
        for label, values in series.items():
            array = np.asarray(values, dtype=float)
            if array.shape != x.shape:
                raise ValueError(f"{quantity} series {label!r} must align with temperatures")
            ax.plot(x, array, label=label, lw=1.6)
        ax.set_xlabel(f"Temperature ({temperature_unit})")
        unit = declared_units.get(quantity, "unit not specified")
        ax.set_ylabel(f"{quantity_names[quantity]} ({unit})")
        ax.set_title(panel_titles.get(quantity, f"{quantity}(T)"))
        place_legend(ax)
    for ax in flat[len(allowed) :]:
        ax.set_visible(False)
    fig.suptitle("Thermochemistry curves")
    return _save(fig, filepath)


def plot_thermo_fit_residuals(
    temperatures: Sequence[float],
    residuals: Mapping[str, Sequence[float]],
    *,
    segment_boundaries: Sequence[float] = (),
    tolerance: float | None = None,
    filepath: str | Path | None = None,
) -> ThermoFigure:
    """Thermochemistry fit residuals and segment boundaries."""
    from hetkin.plots.style import place_legend

    theme = configure_matplotlib()
    x = np.asarray(temperatures, dtype=float)
    fig, ax = _plt().subplots(figsize=(7.5, 4.7), layout="constrained")
    for label, values in residuals.items():
        array = np.asarray(values, dtype=float)
        if array.shape != x.shape:
            raise ValueError(f"residual series {label!r} must align with temperatures")
        ax.plot(x, array, label=label, lw=1.5)
    ax.axhline(0.0, color=_plt().rcParams["axes.edgecolor"], lw=0.8)
    if tolerance is not None:
        tol = abs(_coerce_float(tolerance, field="tolerance"))
        ax.axhspan(-tol, tol, alpha=0.12, color=theme.positive_color, label="tolerance")
    for boundary in segment_boundaries:
        ax.axvline(
            _coerce_float(boundary, field="segment boundary"),
            color=_plt().rcParams["axes.edgecolor"],
            ls="--",
            lw=0.8,
        )
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Fit residual")
    ax.set_title("Thermochemistry fit residuals")
    place_legend(ax)
    return _save(fig, filepath)


def plot_thermo_segment_continuity(
    boundaries: Sequence[float],
    jumps: Mapping[str, Sequence[float]],
    *,
    tolerance: float | None = None,
    filepath: str | Path | None = None,
) -> ThermoFigure:
    """Cp/H/S/G discontinuity magnitude at piecewise thermo boundaries."""
    configure_matplotlib()
    x = np.asarray(boundaries, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(~np.isfinite(x)):
        raise ValueError("boundaries must be a non-empty finite one-dimensional sequence")
    if not jumps:
        raise ValueError("jumps must contain at least one continuity series")
    fig, ax = _plt().subplots(figsize=(7.2, 4.6), layout="constrained")
    width = 0.8 / max(1, len(jumps))
    absolute_arrays: list[np.ndarray] = []
    for idx, (label, values) in enumerate(jumps.items()):
        array = np.asarray(values, dtype=float)
        if array.shape != x.shape:
            raise ValueError(f"continuity series {label!r} must align with boundaries")
        absolute = np.abs(array)
        absolute_arrays.append(absolute)
        ax.bar(
            np.arange(x.size) + (idx - (len(jumps) - 1) / 2) * width,
            absolute,
            width,
            label=label,
        )
    if tolerance is not None:
        ax.axhline(
            abs(_coerce_float(tolerance, field="tolerance")),
            color=_plt().rcParams["axes.edgecolor"],
            ls="--",
            label="tolerance",
        )
    finite_values = np.concatenate(absolute_arrays) if absolute_arrays else np.asarray([])
    if finite_values.size and np.all(np.isfinite(finite_values)):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    ax.set_ylabel("Absolute boundary jump")
    ax.set_xticks(range(x.size), [f"{value:g} K" for value in x], rotation=30, ha="right")
    ax.set_title("Thermo segment continuity")
    from hetkin.plots.style import place_legend

    place_legend(ax)
    return _save(fig, filepath)


def plot_arrhenius_residuals(
    temperatures: Sequence[float],
    rates: Sequence[float],
    *,
    filepath: str | Path | None = None,
) -> ThermoFigure:
    """Arrhenius linear fit and residuals, filtering invalid non-positive rates."""
    configure_matplotlib()
    temperature = np.asarray(temperatures, dtype=float)
    rate = np.asarray(rates, dtype=float)
    mask = np.isfinite(temperature) & (temperature > 0) & np.isfinite(rate) & (rate > 0)
    if np.count_nonzero(mask) < 2:
        raise ValueError("Arrhenius residuals need at least two positive finite points")
    x = 1.0 / temperature[mask]
    y = np.log(rate[mask])
    slope, intercept = np.polyfit(x, y, 1)
    fit = slope * x + intercept
    fig, axes = _plt().subplots(1, 2, figsize=(11.0, 4.4), layout="constrained")
    axes[0].plot(x, y, "o", label="data")
    order = np.argsort(x)
    axes[0].plot(x[order], fit[order], "--", label="linear fit")
    axes[0].set_xlabel("1/T (K$^{-1}$)")
    axes[0].set_ylabel("ln rate")
    axes[0].set_title("Arrhenius fit")
    from hetkin.plots.style import place_legend

    place_legend(axes[0])
    axes[1].plot(x, y - fit, "o-")
    axes[1].axhline(0.0, color=_plt().rcParams["axes.edgecolor"], ls="--", lw=0.8)
    axes[1].set_xlabel("1/T (K$^{-1}$)")
    axes[1].set_ylabel("Fit residual")
    axes[1].set_title("Arrhenius residuals")
    return _save(fig, filepath)


def plot_isotherm(
    result: Any,
    *,
    filepath: str | Path | None = None,
) -> ThermoFigure:
    """Coverage-versus-pressure with optional convergence and residual diagnostics."""
    from hetkin.plots.style import place_legend

    theme = configure_matplotlib()
    pressure = np.asarray(result.pressures_bar, dtype=float)
    coverage = np.asarray(result.coverages, dtype=float)
    if (
        pressure.ndim != 1
        or pressure.size == 0
        or np.any(~np.isfinite(pressure))
        or np.any(pressure <= 0.0)
    ):
        raise ValueError("isotherm pressures must be a non-empty positive finite sequence")
    if coverage.ndim != 2 or coverage.shape[0] != pressure.size:
        raise ValueError("isotherm coverages must have shape (n_pressures, n_adsorbates)")
    has_residual = getattr(result, "residual_norms", None) is not None
    fig, axes = _plt().subplots(
        1,
        2 if has_residual else 1,
        figsize=(11.0 if has_residual else 7.0, 4.6),
        layout="constrained",
        squeeze=False,
    )
    ax = axes.ravel()[0]
    for index, label in enumerate(result.adsorbate_species):
        ax.semilogx(pressure, coverage[:, index], label=label)
    converged = getattr(result, "converged", None)
    if converged is not None:
        flags = np.asarray(converged, dtype=bool)
        ax.scatter(
            pressure[~flags],
            np.zeros(np.count_nonzero(~flags)),
            marker="x",
            color=theme.negative_color,
            label="not converged",
        )
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Coverage")
    ax.set_title(f"{result.mode} isotherm at {result.temperature_k:g} K")
    place_legend(ax)
    if has_residual:
        residual = np.asarray(result.residual_norms, dtype=float)
        axes.ravel()[1].loglog(pressure, np.where(residual > 0, residual, np.nan), "o-")
        axes.ravel()[1].set_xlabel("Pressure (bar)")
        axes.ravel()[1].set_ylabel("Residual norm")
        axes.ravel()[1].set_title("Kinetic convergence")
    return _save(fig, filepath)
