#!/usr/bin/env python3
"""Generic scientific validation, residual, convergence, and balance plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hetkin.plots.style import (
    add_empty_state,
    configure_matplotlib,
    make_figure,
    place_legend,
)

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _aligned_values(
    first: Mapping[str, float] | Sequence[float],
    second: Mapping[str, float] | Sequence[float],
    labels: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        keys = tuple(labels) if labels is not None else tuple(key for key in first if key in second)
        if not keys:
            raise ValueError("the mappings have no common labeled values")
        missing = [key for key in keys if key not in first or key not in second]
        if missing:
            raise ValueError(f"labels missing from one input: {missing}")
        a = np.asarray([first[key] for key in keys], dtype=float)
        b = np.asarray([second[key] for key in keys], dtype=float)
        return a, b, keys
    if isinstance(first, Mapping) or isinstance(second, Mapping):
        raise TypeError("reference and predicted must both be mappings or both be sequences")
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("reference and predicted must be matching one-dimensional arrays")
    names = tuple(labels) if labels is not None else tuple(str(index) for index in range(a.size))
    if len(names) != a.size:
        raise ValueError("labels length must match the data")
    return a, b, names


def _finite_pairs(
    first: np.ndarray, second: np.ndarray, labels: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], int]:
    mask = np.isfinite(first) & np.isfinite(second)
    kept = tuple(label for label, valid in zip(labels, mask, strict=True) if bool(valid))
    removed = int(mask.size - mask.sum())
    if not bool(mask.any()):
        raise ValueError("no finite paired values are available to plot")
    return first[mask], second[mask], kept, removed


def plot_parity(
    reference: Mapping[str, float] | Sequence[float],
    predicted: Mapping[str, float] | Sequence[float],
    *,
    labels: Sequence[str] | None = None,
    tolerance: float | None = None,
    title: str = "Reference parity",
    filepath: str | Path | None = None,
) -> Figure:
    """Prediction-versus-reference parity with identity and optional tolerance band."""

    theme = configure_matplotlib()
    ref, pred, names = _aligned_values(reference, predicted, labels)
    ref, pred, names, removed = _finite_pairs(ref, pred, names)
    residual = pred - ref
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    limit_min = float(min(ref.min(), pred.min()))
    limit_max = float(max(ref.max(), pred.max()))
    padding = max(1.0e-12, 0.06 * max(limit_max - limit_min, abs(limit_max), 1.0))
    bounds = (limit_min - padding, limit_max + padding)

    fig, raw_ax = make_figure()
    ax = cast("Axes", raw_ax)
    ax.scatter(ref, pred, color=theme.positive_color, edgecolor=theme.spine_color, zorder=3)
    ax.plot(bounds, bounds, "--", color=theme.spine_color, linewidth=1.2, label="identity")
    if tolerance is not None:
        tol = abs(float(tolerance))
        line = np.asarray(bounds)
        ax.fill_between(
            line,
            line - tol,
            line + tol,
            color=theme.positive_color,
            alpha=0.12,
            label=f"±{tol:g}",
        )
    if len(names) <= 12:
        for x, y, name in zip(ref, pred, names, strict=True):
            ax.annotate(str(name), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlim(bounds)
    ax.set_ylim(bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Reference")
    ax.set_ylabel("Prediction")
    ax.set_title(title)
    note = f"MAE={mae:.3g}\nRMSE={rmse:.3g}"
    if removed:
        note += f"\n{removed} non-finite pair(s) omitted"
    ax.text(
        0.04,
        0.96,
        note,
        transform=ax.transAxes,
        va="top",
        fontsize=max(float(ax.yaxis.label.get_fontsize()) - 1.0, 6.5),
    )
    place_legend(ax)
    return save_figure(fig, filepath)


def plot_residuals(
    reference: Mapping[str, float] | Sequence[float],
    predicted: Mapping[str, float] | Sequence[float],
    *,
    coordinate: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    title: str = "Residual diagnostics",
    filepath: str | Path | None = None,
) -> Figure:
    """Residual versus sample/condition with zero line and error statistics."""

    theme = configure_matplotlib()
    ref, pred, names = _aligned_values(reference, predicted, labels)
    ref, pred, names, removed = _finite_pairs(ref, pred, names)
    residual = pred - ref
    if coordinate is None:
        x = np.arange(residual.size, dtype=float)
    else:
        raw_coordinate = np.asarray(coordinate, dtype=float)
        if raw_coordinate.ndim != 1:
            raise ValueError("coordinate must be one-dimensional")
        if raw_coordinate.size != len(labels or names) and raw_coordinate.size != residual.size:
            raise ValueError("coordinate length must match the original paired values")
        if raw_coordinate.size != residual.size:
            # Mapping inputs with dropped non-finite pairs: align by finite pairs.
            full_ref, full_pred, _ = _aligned_values(reference, predicted, labels)
            mask = np.isfinite(full_ref) & np.isfinite(full_pred)
            x = raw_coordinate[mask]
        else:
            x = raw_coordinate
    fig, raw_ax = make_figure()
    ax = cast("Axes", raw_ax)
    ax.plot(x, residual, "o-", color=theme.positive_color, linewidth=1.4)
    ax.axhline(0.0, color=theme.spine_color, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Condition" if coordinate is not None else "Sample")
    ax.set_ylabel("Prediction − reference")
    ax.set_title(title)
    ax.text(
        0.03,
        0.97,
        f"RMSE={np.sqrt(np.mean(residual**2)):.3g}\nmax|e|={np.max(np.abs(residual)):.3g}"
        + (f"\n{removed} omitted" if removed else ""),
        transform=ax.transAxes,
        va="top",
    )
    return save_figure(fig, filepath)


def _result_diagnostics(value: Any) -> tuple[bool, float | None, int | None]:
    converged = bool(getattr(value, "converged", False))
    residual = getattr(value, "residual_norm", None)
    iterations = getattr(value, "iterations", None)
    if residual is None and hasattr(value, "diagnostics"):
        residual = getattr(value.diagnostics, "residual_norm", None)
        iterations = getattr(value.diagnostics, "iterations", iterations)
    return (
        converged,
        None if residual is None else float(residual),
        None if iterations is None else int(iterations),
    )


def plot_solver_convergence_summary(
    results: Mapping[str, Any],
    *,
    title: str = "Solver convergence summary",
    filepath: str | Path | None = None,
) -> Figure:
    """Final residual, iteration count, and converged/failed state per solve."""

    theme = configure_matplotlib()
    labels = tuple(results)
    if not labels:
        fig, raw_ax = make_figure()
        ax = cast("Axes", raw_ax)
        add_empty_state(ax, "No solver results")
        return save_figure(fig, filepath)
    rows = [_result_diagnostics(results[label]) for label in labels]
    residuals = np.asarray([row[1] if row[1] is not None else np.nan for row in rows], dtype=float)
    iterations = np.asarray([row[2] if row[2] is not None else 0 for row in rows], dtype=float)
    converged = np.asarray([row[0] for row in rows], dtype=bool)
    finite_positive = residuals[np.isfinite(residuals) & (residuals > 0.0)]
    floor = float(finite_positive.min() * 0.25) if finite_positive.size else 1.0e-16
    display_residual = np.where(np.isfinite(residuals) & (residuals > 0.0), residuals, floor)

    fig, axes = make_figure(nrows=1, ncols=2, panel_width=5.2)
    axes_array = np.asarray(axes).ravel()
    positions = np.arange(len(labels))
    colors = np.where(converged, theme.positive_color, theme.negative_color)
    axes_array[0].barh(positions, display_residual, color=colors, edgecolor=theme.spine_color)
    axes_array[0].set_xscale("log")
    axes_array[0].set_yticks(positions, [str(label) for label in labels])
    axes_array[0].invert_yaxis()
    axes_array[0].set_xlabel("Final residual norm")
    axes_array[0].set_title("Residual")
    if np.any(~np.isfinite(residuals) | (residuals <= 0.0)):
        axes_array[0].text(
            0.03,
            0.04,
            "Zero or missing residuals are shown at the display floor.",
            transform=axes_array[0].transAxes,
            fontsize=max(float(axes_array[0].yaxis.label.get_fontsize()) - 1.5, 6.0),
            va="bottom",
        )
    axes_array[1].scatter(iterations, positions, c=colors, s=55, edgecolor=theme.spine_color)
    axes_array[1].set_yticks(positions, [str(label) for label in labels])
    axes_array[1].invert_yaxis()
    axes_array[1].set_xlabel("Iterations")
    axes_array[1].set_title("Iteration count")
    fig.suptitle(title)
    return save_figure(fig, filepath)


def plot_balance_parity(
    lhs: Mapping[str, float],
    rhs: Mapping[str, float],
    *,
    tolerance: float | None = None,
    title: str = "Balance closure",
    filepath: str | Path | None = None,
) -> Figure:
    """Parity view for inlet/outlet, production/consumption, or any balance sides."""

    return plot_parity(lhs, rhs, tolerance=tolerance, title=title, filepath=filepath)


def plot_balance_errors(
    errors: Mapping[str, Sequence[float] | float],
    *,
    coordinate: Sequence[float] | None = None,
    tolerance: float | None = None,
    title: str = "Conservation errors",
    filepath: str | Path | None = None,
) -> Figure:
    """Mass/element/site/energy balance errors versus condition.

    The caller supplies already-computed errors; this helper never invents a
    conservation law from incomplete output data.
    """

    theme = configure_matplotlib()
    if not errors:
        raise ValueError("errors must contain at least one balance series")
    lengths = []
    arrays: dict[str, np.ndarray] = {}
    for label, values in errors.items():
        array = np.atleast_1d(np.asarray(values, dtype=float))
        arrays[str(label)] = array
        lengths.append(array.size)
    expected = max(lengths)
    for label, array in arrays.items():
        if array.size not in {1, expected}:
            raise ValueError(f"balance series {label!r} has inconsistent length")
        if array.size == 1 and expected > 1:
            arrays[label] = np.repeat(array, expected)
    x = (
        np.arange(expected, dtype=float)
        if coordinate is None
        else np.asarray(coordinate, dtype=float)
    )
    if x.ndim != 1 or x.size != expected:
        raise ValueError("coordinate must align with the balance series")
    fig, raw_ax = make_figure()
    ax = cast("Axes", raw_ax)
    for label, array in arrays.items():
        ax.plot(x, array, marker="o", markersize=3, label=label)
    ax.axhline(0.0, color=theme.spine_color, linestyle="--", linewidth=1.0)
    if tolerance is not None:
        tol = abs(float(tolerance))
        ax.axhspan(-tol, tol, color=theme.positive_color, alpha=0.12, label="tolerance")
    ax.set_xlabel("Condition" if coordinate is not None else "Sample")
    ax.set_ylabel("Closure error")
    ax.set_title(title)
    place_legend(ax)
    return save_figure(fig, filepath)


# Scientific-name aliases keep discovery explicit without duplicating renderers.
def plot_mass_balance_errors(*args: Any, **kwargs: Any) -> Figure:
    return plot_balance_errors(*args, title=kwargs.pop("title", "Mass balance errors"), **kwargs)


def plot_element_balance_errors(*args: Any, **kwargs: Any) -> Figure:
    return plot_balance_errors(*args, title=kwargs.pop("title", "Element balance errors"), **kwargs)


def plot_site_balance_errors(*args: Any, **kwargs: Any) -> Figure:
    return plot_balance_errors(*args, title=kwargs.pop("title", "Site balance errors"), **kwargs)


def plot_energy_balance_errors(*args: Any, **kwargs: Any) -> Figure:
    return plot_balance_errors(*args, title=kwargs.pop("title", "Energy balance errors"), **kwargs)


__all__ = [
    "plot_balance_errors",
    "plot_balance_parity",
    "plot_element_balance_errors",
    "plot_energy_balance_errors",
    "plot_mass_balance_errors",
    "plot_parity",
    "plot_residuals",
    "plot_site_balance_errors",
    "plot_solver_convergence_summary",
]


def plot_solver_convergence_history(
    residual_norms: Sequence[float],
    *,
    step_norms: Sequence[float] | None = None,
    accepted: Sequence[bool] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Residual/step history supplied by a solver that retained iteration diagnostics."""
    theme = configure_matplotlib()
    residual = np.asarray(residual_norms, dtype=float)
    if (
        residual.ndim != 1
        or residual.size == 0
        or np.any(~np.isfinite(residual))
        or np.any(residual <= 0)
    ):
        raise ValueError("residual_norms must be a non-empty positive finite sequence")
    fig, axes = make_figure(nrows=1, ncols=2 if step_norms is not None else 1, panel_width=5.4)
    flat = np.asarray(axes, dtype=object).ravel()
    iteration = np.arange(residual.size)
    flat[0].semilogy(iteration, residual, "o-", color=theme.positive_color)
    flat[0].set_xlabel("Iteration")
    flat[0].set_ylabel("Residual norm")
    flat[0].set_title("Residual history")
    if accepted is not None:
        flags = np.asarray(accepted, dtype=bool)
        if flags.shape != residual.shape:
            raise ValueError("accepted flags must align with residual_norms")
        flat[0].scatter(
            iteration[~flags],
            residual[~flags],
            marker="x",
            color=theme.negative_color,
            label="rejected",
        )
        place_legend(flat[0])
    if step_norms is not None:
        step = np.asarray(step_norms, dtype=float)
        if step.shape != residual.shape:
            raise ValueError("step_norms must align with residual_norms")
        flat[1].semilogy(
            iteration, np.where(step > 0, step, np.nan), "s-", color=theme.categorical_colors[1]
        )
        flat[1].set_xlabel("Iteration")
        flat[1].set_ylabel("Step norm")
        flat[1].set_title("Update history")
    return save_figure(fig, filepath)
