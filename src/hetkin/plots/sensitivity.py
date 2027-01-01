#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Sensitivity-analysis plots: DRC, DSC, reaction-order bar charts.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.plots.style import configure_matplotlib, place_legend

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="sensitivity analysis plots")


def _coerce_float(value: float | int | str, *, label: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"plot value for {label!r} must be numeric") from exc


def _save(fig: Figure, filepath: str | Path | None) -> Figure:
    return save_figure(fig, filepath)


def _bar_chart(
    values: Mapping[str, float],
    *,
    title: str,
    y_label: str,
    threshold: float = 0.0,
    filepath: str | Path | None = None,
    reference_line: float | None = None,
) -> Figure:
    theme = configure_matplotlib()
    items = [
        (key, numeric)
        for key, raw in values.items()
        if abs(numeric := _coerce_float(raw, label=key)) >= threshold
    ]
    items.sort(key=lambda x: abs(x[1]), reverse=True)
    labels = [k for k, _ in items]
    heights = [v for _, v in items]
    colors = [theme.positive_color if v >= 0.0 else theme.negative_color for v in heights]

    fig, ax = _plt().subplots(
        figsize=(max(5.0, 0.55 * len(labels) + 1.8), 3.8),
        layout="constrained",
    )
    ax.bar(labels, heights, color=colors, edgecolor=theme.spine_color, linewidth=0.55)
    ax.axhline(0.0, color=theme.spine_color, lw=0.75)
    if reference_line is not None:
        ax.axhline(
            reference_line,
            color=theme.spine_color,
            lw=0.75,
            linestyle="--",
            label=f"reference = {reference_line}",
        )
        place_legend(ax)
    ax.set_ylabel(y_label)
    ax.set_xlabel("Reaction")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    return _save(fig, filepath)


def plot_drc_bars(
    drc: Mapping[str, float],
    *,
    title: str = "Degree of rate control",
    threshold: float = 0.01,
    filepath: str | Path | None = None,
) -> Figure:
    """Bar chart of Campbell's X_RC per elementary step.

    Filters out steps below ``threshold`` in absolute value to reduce clutter.
    """

    return _bar_chart(
        drc,
        title=title,
        y_label=r"$X_{RC}$",
        threshold=threshold,
        filepath=filepath,
        reference_line=1.0,
    )


def plot_dsc_bars(
    dsc: Mapping[str, float],
    *,
    title: str = "Degree of selectivity control",
    threshold: float = 0.01,
    filepath: str | Path | None = None,
) -> Figure:
    """Bar chart of degree-of-selectivity-control values."""

    return _bar_chart(
        dsc,
        title=title,
        y_label=r"$X_{SC}$",
        threshold=threshold,
        filepath=filepath,
    )


def plot_reaction_order_bars(
    orders: Mapping[str, float],
    *,
    title: str = "Reaction orders",
    filepath: str | Path | None = None,
) -> Figure:
    """Bar chart of apparent reaction orders per gas species."""

    theme = configure_matplotlib()
    labels = list(orders.keys())
    heights = [_coerce_float(value, label=label) for label, value in orders.items()]
    colors = [theme.positive_color if v >= 0.0 else theme.negative_color for v in heights]

    fig, ax = _plt().subplots(
        figsize=(max(4.6, 0.65 * len(labels) + 1.6), 3.5),
        layout="constrained",
    )
    ax.bar(labels, heights, color=colors, edgecolor=theme.spine_color, linewidth=0.55)
    ax.axhline(0.0, color=theme.spine_color, lw=0.75)
    ax.set_ylabel(r"$\partial \ln r / \partial \ln p_j$")
    ax.set_xlabel("Species")
    ax.set_title(title)
    return _save(fig, filepath)
