#!/usr/bin/env python3
"""Shared publication-quality Matplotlib themes and layout helpers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import string
import textwrap
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from hetkin._optional_deps import (
    require_matplotlib,
    require_matplotlib_pyplot,
    require_optional_module,
)
from hetkin.core import SteadyStateResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend

MM_PER_INCH = 25.4
NATURE_SINGLE_COLUMN_WIDTH_IN = 89.0 / MM_PER_INCH
NATURE_ONE_HALF_COLUMN_WIDTH_IN = 130.0 / MM_PER_INCH
NATURE_DOUBLE_COLUMN_WIDTH_IN = 183.0 / MM_PER_INCH
NATURE_MAX_HEIGHT_IN = 247.0 / MM_PER_INCH
_SANS_FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]


@dataclass(frozen=True, slots=True)
class PlotTheme:
    """Color, marker, and background contract shared by every public plot."""

    name: str
    figure_facecolor: str
    axes_facecolor: str
    text_color: str
    spine_color: str
    grid_color: str
    categorical_colors: tuple[str, ...]
    positive_color: str
    negative_color: str
    sequential_cmap: str
    diverging_cmap: str
    bad_color: str
    line_styles: tuple[str, ...] = ("-", "--", "-.", ":")
    markers: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
    bar_hatches: tuple[str, ...] = ("", "//", "xx", "..", "\\\\")


@dataclass(frozen=True, slots=True)
class LayoutSpec:
    """Deterministic layout policy for dense scientific figures."""

    legend: Literal["auto", "inside", "right", "below", "none"] = "auto"
    empty_policy: Literal["placeholder", "raise", "skip"] = "placeholder"
    label_policy: Literal["auto", "rotate", "wrap", "horizontal"] = "auto"
    pad_inches: float = 0.12
    max_inside_legend_items: int = 4
    max_label_chars: int = 24


_THEMES: dict[str, PlotTheme] = {
    "nature": PlotTheme(
        name="nature",
        figure_facecolor="#ffffff",
        axes_facecolor="#ffffff",
        text_color="#1A1A1A",
        spine_color="#1A1A1A",
        grid_color="#E5E7EB",
        categorical_colors=(
            "#3C5488",
            "#E64B35",
            "#00A087",
            "#4DBBD5",
            "#F39B7F",
            "#8491B4",
            "#91D1C2",
            "#7E6148",
        ),
        positive_color="#3C5488",
        negative_color="#E64B35",
        sequential_cmap="cividis",
        diverging_cmap="RdBu_r",
        bad_color="#F3F4F6",
    ),
    "hetkin": PlotTheme(
        name="hetkin",
        figure_facecolor="#ffffff",
        axes_facecolor="#ffffff",
        text_color="#17212b",
        spine_color="#58636f",
        grid_color="#d9e0e6",
        categorical_colors=(
            "#0072B2",
            "#D55E00",
            "#009E73",
            "#CC79A7",
            "#E69F00",
            "#56B4E9",
            "#F0E442",
            "#6A5ACD",
        ),
        positive_color="#0072B2",
        negative_color="#D55E00",
        sequential_cmap="viridis",
        diverging_cmap="RdBu_r",
        bad_color="#eceff1",
    ),
    "colorblind": PlotTheme(
        name="colorblind",
        figure_facecolor="#ffffff",
        axes_facecolor="#ffffff",
        text_color="#111111",
        spine_color="#555555",
        grid_color="#dddddd",
        categorical_colors=(
            "#0072B2",
            "#E69F00",
            "#009E73",
            "#CC79A7",
            "#56B4E9",
            "#D55E00",
            "#F0E442",
            "#000000",
        ),
        positive_color="#0072B2",
        negative_color="#D55E00",
        sequential_cmap="cividis",
        diverging_cmap="PuOr",
        bad_color="#efefef",
    ),
    "dark": PlotTheme(
        name="dark",
        figure_facecolor="#11161c",
        axes_facecolor="#171d24",
        text_color="#f3f6f8",
        spine_color="#b6c0c8",
        grid_color="#3a4550",
        categorical_colors=(
            "#56B4E9",
            "#E69F00",
            "#00C18C",
            "#F18FC2",
            "#F0E442",
            "#8E8CFF",
            "#FF7F70",
            "#A8DADC",
        ),
        positive_color="#56B4E9",
        negative_color="#FF7F70",
        sequential_cmap="magma",
        diverging_cmap="coolwarm",
        bad_color="#343c45",
    ),
    "print": PlotTheme(
        name="print",
        figure_facecolor="#ffffff",
        axes_facecolor="#ffffff",
        text_color="#000000",
        spine_color="#000000",
        grid_color="#c7c7c7",
        categorical_colors=("#111111", "#555555", "#888888", "#bbbbbb", "#333333"),
        positive_color="#222222",
        negative_color="#777777",
        sequential_cmap="Greys",
        diverging_cmap="PiYG",
        bad_color="#eeeeee",
    ),
}


def get_plot_theme(theme: str | PlotTheme | None = None) -> PlotTheme:
    if isinstance(theme, PlotTheme):
        return theme
    resolved_name = _DEFAULT_THEME if theme is None else str(theme).lower()
    try:
        return _THEMES[resolved_name]
    except KeyError as exc:
        raise ValueError(f"unknown plot theme {theme!r}; choose from {tuple(_THEMES)}") from exc


_DEFAULT_THEME = "nature"


def set_default_plot_theme(theme: str | PlotTheme) -> PlotTheme:
    """Select the theme used by plot functions that do not take a theme argument."""

    global _DEFAULT_THEME
    resolved = get_plot_theme(theme)
    _DEFAULT_THEME = resolved.name
    return resolved


def nature_figsize(
    columns: float = 1,
    *,
    aspect: float = 0.72,
    nrows: int = 1,
    ncols: int = 1,
) -> tuple[float, float]:
    """Compute a Nature-proportioned ``(width, height)`` figure size in inches.

    Maps standard Nature journal column widths (``1`` -> 89 mm single column,
    ``1.5`` -> 130 mm, ``2`` -> 183 mm double column) and scales multi-row panels
    while clamping total height to ``247 mm`` (Nature maximum full-page height).
    """

    cols = float(columns)
    if cols <= 0.0:
        raise ValueError("columns must be > 0")
    if aspect <= 0.0:
        raise ValueError("aspect must be > 0")
    if nrows <= 0 or ncols <= 0:
        raise ValueError("nrows and ncols must be > 0")
    preset_mm = {1.0: 89.0, 1.5: 130.0, 2.0: 183.0}
    if cols in preset_mm:
        width_in = preset_mm[cols] / MM_PER_INCH
    else:
        width_in = min(NATURE_DOUBLE_COLUMN_WIDTH_IN, cols * NATURE_SINGLE_COLUMN_WIDTH_IN)
    panel_width = width_in / ncols
    height_in = min(NATURE_MAX_HEIGHT_IN, max(1.8, panel_width * aspect * nrows))
    return (width_in, height_in)


def _theme_rc_params(resolved: PlotTheme, *, font_size: float, dpi: int) -> dict[str, object]:
    """Build the shared publication rcParams block for one resolved theme."""

    cycler_mod = require_optional_module("cycler", extra="viz", feature="hetkin visualization")
    base_font = float(font_size)
    tick_font = max(base_font - 1.0, 5.5)
    title_font = base_font + 0.5
    suptitle_font = base_font + 1.5
    return {
        "font.family": "sans-serif",
        "font.sans-serif": list(_SANS_FONT_STACK),
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.sf": "sans",
        "mathtext.cal": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "font.size": base_font,
        "axes.titlesize": title_font,
        "axes.titleweight": "normal",
        "axes.titlepad": 6.0,
        "axes.labelsize": base_font,
        "xtick.labelsize": tick_font,
        "ytick.labelsize": tick_font,
        "legend.fontsize": tick_font,
        "legend.title_fontsize": max(base_font - 0.5, 6.0),
        "figure.titlesize": suptitle_font,
        "figure.titleweight": "bold",
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "figure.facecolor": resolved.figure_facecolor,
        "axes.facecolor": resolved.axes_facecolor,
        "savefig.facecolor": resolved.figure_facecolor,
        "text.color": resolved.text_color,
        "axes.labelcolor": resolved.text_color,
        "axes.edgecolor": resolved.spine_color,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": resolved.text_color,
        "ytick.color": resolved.text_color,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "xtick.major.width": 0.75,
        "xtick.minor.size": 2.0,
        "xtick.minor.width": 0.55,
        "ytick.major.size": 3.5,
        "ytick.major.width": 0.75,
        "ytick.minor.size": 2.0,
        "ytick.minor.width": 0.55,
        "grid.color": resolved.grid_color,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.45,
        "legend.frameon": False,
        "legend.facecolor": resolved.axes_facecolor,
        "legend.edgecolor": "none",
        "legend.labelcolor": resolved.text_color,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.35,
        "legend.borderaxespad": 0.4,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "patch.linewidth": 0.6,
        "axes.prop_cycle": cycler_mod.cycler(color=resolved.categorical_colors),
    }


def configure_matplotlib(
    *, font_size: float | int = 9, dpi: int = 300, theme: str | PlotTheme | None = None
) -> PlotTheme:
    """Apply the shared publication theme and return it.

    Configures Nature-compliant sans-serif typography (Arial/Helvetica stack),
    Type 42 TrueType vector embedding in PDF/PS, text-preserving SVG export,
    hairline outward-tick spines, frameless legends, and publication DPI while
    honoring theme colors cleanly.
    """

    mpl = require_matplotlib(feature="hetkin visualization")
    resolved = get_plot_theme(_DEFAULT_THEME if theme is None else theme)
    mpl.rcParams.update(_theme_rc_params(resolved, font_size=float(font_size), dpi=dpi))
    return resolved


@contextmanager
def publication_style(
    *, font_size: float | int = 9, dpi: int = 300, theme: str | PlotTheme | None = None
) -> Iterator[PlotTheme]:
    """Apply the shared publication theme inside a local rcParams context.

    Equivalent to :func:`configure_matplotlib`, but the rcParams are reverted
    on exit so a caller's custom rcParams survive the plot call. Figure
    creation and saving must happen inside the ``with`` block.
    """

    mpl = require_matplotlib(feature="hetkin visualization")
    resolved = get_plot_theme(_DEFAULT_THEME if theme is None else theme)
    with mpl.rc_context(_theme_rc_params(resolved, font_size=float(font_size), dpi=dpi)):
        yield resolved


def make_figure(
    *,
    nrows: int = 1,
    ncols: int = 1,
    panel_width: float = 4.6,
    panel_height: float = 3.4,
    squeeze: bool = True,
) -> tuple[Figure, Axes | np.ndarray]:
    """Create a constrained-layout figure sized by its panel grid."""

    plt = require_matplotlib_pyplot(feature="hetkin visualization")
    return cast(
        "tuple[Figure, Axes | np.ndarray]",
        plt.subplots(
            nrows,
            ncols,
            figsize=(max(3.5, panel_width * ncols), max(2.6, panel_height * nrows)),
            layout="constrained",
            squeeze=squeeze,
        ),
    )


def wrap_label(value: object, *, width: int = 24) -> str:
    text = str(value)
    if len(text) <= width:
        return text
    return "\n".join(
        textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=True)
    )


def sanitize_xy(
    x_values: Sequence[float],
    y_values: Sequence[float],
    *,
    log_y: bool = False,
    minimum_points: int = 1,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return aligned finite arrays and number of removed samples."""

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x_values and y_values must be matching one-dimensional arrays")
    mask = np.isfinite(x) & np.isfinite(y)
    if log_y:
        mask &= y > 0.0
    removed = int(mask.size - mask.sum())
    x = x[mask]
    y = y[mask]
    if x.size < minimum_points:
        requirement = "positive finite" if log_y else "finite"
        raise ValueError(f"plot requires at least {minimum_points} {requirement} data point(s)")
    return x, y, removed


def add_empty_state(ax: Axes, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "none", "edgecolor": "0.6"},
    )
    ax.set_xticks([])
    ax.set_yticks([])


_BOUNDED_LOCATOR_CLS: type[Any] | None = None


def _make_bounded_max_n_locator(*, nbins: int, min_n_ticks: int, integer: bool) -> Any:
    """Build a bounded ``MaxNLocator`` lazily so importing this module needs no Matplotlib."""

    global _BOUNDED_LOCATOR_CLS
    if _BOUNDED_LOCATOR_CLS is None:
        require_matplotlib(feature="hetkin visualization")
        from matplotlib.ticker import MaxNLocator

        class _BoundedMaxNLocator(MaxNLocator):
            """MaxNLocator keeping major ticks strictly within the visible axis span."""

            def tick_values(self, vmin: float, vmax: float) -> Any:
                lo, hi = (vmin, vmax) if vmin <= vmax else (vmax, vmin)
                ticks = np.asarray(super().tick_values(vmin, vmax), dtype=float)
                span = abs(hi - lo)
                tol = 1.0e-9 * span if span > 0.0 else 1.0e-12
                inside = ticks[(ticks >= lo - tol) & (ticks <= hi + tol)]
                return inside if inside.size >= 2 else ticks

        _BOUNDED_LOCATOR_CLS = _BoundedMaxNLocator
    return _BOUNDED_LOCATOR_CLS(nbins=nbins, min_n_ticks=min_n_ticks, integer=integer)


def configure_numeric_axis(
    ax: Axes,
    *,
    axis: Literal["x", "y", "both"] = "both",
    max_ticks: int = 7,
) -> None:
    """Apply compact scientific formatting to linear numeric axes.

    Fixed locators are preserved because they normally represent categorical
    labels configured by the plot itself. Small and very large coordinate
    ranges use MathText offsets instead of repeated long decimal strings.
    """

    require_matplotlib(feature="hetkin visualization")
    from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter

    for axis_name in ("x", "y"):
        if axis not in {axis_name, "both"}:
            continue
        mpl_axis = ax.xaxis if axis_name == "x" else ax.yaxis
        scale = ax.get_xscale() if axis_name == "x" else ax.get_yscale()
        locator = mpl_axis.get_major_locator()
        if (
            scale != "linear"
            or isinstance(locator, FixedLocator)
            or locator.__class__.__module__ == "matplotlib.category"
        ):
            continue
        is_integer = isinstance(locator, MaxNLocator) and bool(getattr(locator, "_integer", False))
        mpl_axis.set_major_locator(
            _make_bounded_max_n_locator(nbins=max_ticks, min_n_ticks=3, integer=is_integer)
        )
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 4))
        formatter.set_useOffset(True)
        mpl_axis.set_major_formatter(formatter)


def configure_category_axis(ax: Axes, labels: Sequence[str], *, horizontal: bool = False) -> None:
    """Wrap long categorical labels and choose a non-overlapping orientation."""

    wrapped = [wrap_label(label) for label in labels]
    if horizontal:
        ax.set_yticks(range(len(wrapped)), wrapped)
        return
    ax.set_xticks(range(len(wrapped)), wrapped)
    longest = max((len(str(label)) for label in labels), default=0)
    if len(labels) > 8 or longest > 18:
        ax.tick_params(axis="x", labelrotation=38)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")


def place_legend(
    ax: Axes,
    *,
    spec: LayoutSpec | None = None,
    title: str | None = None,
) -> Legend | None:
    """Place legends outside dense data regions and keep them inside the canvas."""

    resolved = LayoutSpec() if spec is None else spec
    handles, labels = ax.get_legend_handles_labels()
    if not handles or resolved.legend == "none":
        return None
    long_labels = sum(len(str(label)) for label in labels)
    placement = resolved.legend
    if placement == "auto":
        placement = (
            "right"
            if len(labels) > resolved.max_inside_legend_items or long_labels > 60
            else "inside"
        )
    if placement == "right":
        return ax.legend(
            handles,
            [wrap_label(label, width=30) for label in labels],
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=False,
            title=title,
        )
    if placement == "below":
        return ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncols=max(1, min(4, len(labels))),
            frameon=False,
            title=title,
        )
    return ax.legend(handles, labels, loc="best", frameon=False, title=title)


def _is_colorbar_axes(ax: Axes) -> bool:
    return getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"


def _is_surface_axes(ax: Axes) -> bool:
    if ax.images:
        return True
    require_matplotlib(feature="hetkin visualization")
    from matplotlib.collections import QuadMesh
    from matplotlib.contour import ContourSet

    return any(isinstance(coll, (QuadMesh, ContourSet)) for coll in ax.collections)


def style_colorbar(
    colorbar: Any,
    *,
    spine_color: str | None = None,
    linewidth: float = 0.7,
) -> Any:
    """Apply crisp Nature-grade hairline framing and outward ticks to a colorbar."""

    mpl = require_matplotlib(feature="hetkin visualization")
    from matplotlib.contour import ContourSet
    from matplotlib.ticker import FixedLocator, MaxNLocator

    axis = colorbar.ax
    resolved_color = spine_color or str(mpl.rcParams.get("axes.edgecolor", "#1A1A1A"))
    is_contour = isinstance(getattr(colorbar, "mappable", None), ContourSet)
    if is_contour or not isinstance(colorbar.locator, FixedLocator):
        colorbar.locator = MaxNLocator(nbins=5)
        colorbar.update_ticks()
    axis.tick_params(
        direction="out",
        length=2.8,
        width=max(0.55, linewidth - 0.1),
    )
    outline = getattr(colorbar, "outline", None)
    if outline is not None:
        outline.set_visible(True)
        outline.set_linewidth(linewidth)
        outline.set_edgecolor(resolved_color)
        outline.set_zorder(10)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(linewidth)
        spine.set_edgecolor(resolved_color)
    return colorbar


def apply_publication_axes(ax: Axes, *, is_twin_overlay: bool = False) -> None:
    """Apply Nature-style open 1D spines vs. closed 2D frames and clean ticks."""

    if not ax.get_visible() or not ax.axison:
        return
    if _is_colorbar_axes(ax):
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
        ax.tick_params(direction="out", length=2.8, width=0.65)
        return
    if _is_surface_axes(ax):
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.75)
        ax.grid(False)
        return
    if is_twin_overlay:
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["right"].set_visible(True)
        ax.spines["right"].set_linewidth(0.75)
        ax.tick_params(axis="y", which="major", direction="out", length=3.5, width=0.75)
        return
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", which="major", direction="out", top=False, right=False)
    ax.set_axisbelow(True)


def _primary_data_axes(fig: Figure) -> tuple[list[Axes], set[Axes]]:
    """Return ordered primary visible data axes and identify twin overlays."""

    primary: list[Axes] = []
    twin_overlays: set[Axes] = set()
    seen_slots: list[tuple[float, float, float, float]] = []
    for ax in fig.axes:
        if not ax.get_visible() or _is_colorbar_axes(ax):
            continue
        x0, y0, w0, h0 = ax.get_position().bounds
        bounds = (
            round(float(x0), 4),
            round(float(y0), 4),
            round(float(w0), 4),
            round(float(h0), 4),
        )
        is_overlay = any(
            all(abs(a - b) < 1e-3 for a, b in zip(bounds, prev, strict=True)) for prev in seen_slots
        )
        if is_overlay:
            twin_overlays.add(ax)
            continue
        seen_slots.append(bounds)
        if not ax.axison:
            continue
        primary.append(ax)
    return primary, twin_overlays


def add_panel_labels(
    fig: Figure,
    *,
    labels: Sequence[str] | None = None,
    font_size: float | None = None,
) -> None:
    """Attach lowercase bold Nature panel letters (a, b, c, ...) on multi-panel figures."""

    primary_axes, _ = _primary_data_axes(fig)
    if len(primary_axes) <= 1:
        return
    mpl = require_matplotlib(feature="hetkin visualization")
    base_size = float(mpl.rcParams.get("font.size", 9.0))
    tag_size = float(font_size) if font_size is not None else max(base_size + 1.0, 8.0)
    sequence = (
        list(labels)
        if labels is not None
        else [
            (
                string.ascii_lowercase[i]
                if i < len(string.ascii_lowercase)
                else f"{string.ascii_lowercase[i // 26 - 1]}{string.ascii_lowercase[i % 26]}"
            )
            for i in range(len(primary_axes))
        ]
    )
    for ax, tag in zip(primary_axes, sequence, strict=False):
        if getattr(ax, "_hetkin_panel_labeled", False):
            continue
        if ax.get_title(loc="left").strip():
            cast(Any, ax)._hetkin_panel_labeled = True
            continue
        tag_color = ax.xaxis.label.get_color() or str(mpl.rcParams.get("text.color", "#1A1A1A"))
        ax.set_title(
            str(tag),
            loc="left",
            fontsize=tag_size,
            fontweight="bold",
            color=tag_color,
        )
        cast(Any, ax)._hetkin_panel_labeled = True


def _resolve_panel_title_collisions(fig: Figure) -> bool:
    """Nudge centered panel titles right when a left panel tag would touch them."""

    changed = False
    canvas = fig.canvas
    renderer = getattr(canvas, "get_renderer", lambda: None)()
    if renderer is None:
        return False
    for ax in fig.axes:
        if not ax.get_visible() or not getattr(ax, "_hetkin_panel_labeled", False):
            continue
        center_text = ax.get_title(loc="center").strip()
        if not center_text:
            continue
        left_artist = getattr(ax, "_left_title", None)
        center_artist = getattr(ax, "title", None)
        if left_artist is None or center_artist is None:
            continue
        left_box = left_artist.get_window_extent(renderer=renderer)
        center_box = center_artist.get_window_extent(renderer=renderer)
        if left_box.width <= 0.0 or center_box.width <= 0.0:
            continue
        if left_box.x1 + 4.0 > center_box.x0:
            center_artist.set_ha("right")
            center_artist.set_x(1.0)
            changed = True
    return changed


def finalize_figure(fig: Figure, *, pad: float = 0.04, panel_labels: bool = True) -> Figure:
    """Finalize spines, ticks, legends, panel tags, and canvas-safe layout."""

    mpl = require_matplotlib(feature="hetkin visualization")
    _, twin_overlays = _primary_data_axes(fig)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        apply_publication_axes(ax, is_twin_overlay=ax in twin_overlays)
        if not _is_colorbar_axes(ax):
            configure_numeric_axis(ax)
        legend = ax.get_legend()
        if legend is not None:
            legend.set_frame_on(False)
            handles, labels = ax.get_legend_handles_labels()
            if len(labels) > 4 or sum(len(label) for label in labels) > 60:
                legend.remove()
                dense_legend = len(labels) > 10
                wide_legend = sum(len(label) for label in labels) > 60
                if dense_legend or wide_legend:
                    width_growth = (
                        3.4
                        if dense_legend
                        else min(4.5, max(len(label) for label in labels) / 11.0)
                    )
                    fig.set_size_inches(
                        min(18.0, fig.get_figwidth() + width_growth),
                        max(4.6 if dense_legend else fig.get_figheight(), fig.get_figheight()),
                        forward=True,
                    )
                base_legend = float(mpl.rcParams.get("legend.fontsize", 8.0))
                ax.legend(
                    handles,
                    [
                        wrap_label(label, width=22 if (dense_legend or wide_legend) else 30)
                        for label in labels
                    ],
                    loc="center left",
                    bbox_to_anchor=(1.02, 0.5),
                    borderaxespad=0.0,
                    frameon=False,
                    ncols=2 if dense_legend else 1,
                    fontsize=max(base_legend - 1.0, 6.0) if dense_legend else None,
                )
        if ax.axison and not _is_colorbar_axes(ax) and not _is_surface_axes(ax):
            ax.margins(x=0.03, y=0.08)
    if panel_labels:
        add_panel_labels(fig)
    if fig.get_layout_engine() is None:
        fig.tight_layout(pad=max(0.5, pad * 10.0))
    fig.canvas.draw()
    if panel_labels and _resolve_panel_title_collisions(fig):
        fig.canvas.draw()
    return fig


def _save_if_requested(fig: Figure, filepath: str | Path | None) -> Figure:
    finalize_figure(fig)
    if filepath is not None:
        output = Path(filepath)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, bbox_inches="tight", pad_inches=0.06, facecolor=fig.get_facecolor())
    return fig


def plot_coverages(
    coverages: Mapping[str, float],
    *,
    title: str = "Surface coverages",
    filepath: str | Path | None = None,
) -> Figure:
    """Plot a steady-state surface coverage snapshot."""

    theme = configure_matplotlib()
    from matplotlib.axes import Axes

    labels = list(coverages)
    values = [float(coverages[label]) for label in labels]
    if not labels:
        fig, ax = make_figure()
        if not isinstance(ax, Axes):
            raise TypeError("single-panel empty coverage plot did not create an Axes")
        add_empty_state(ax, "No coverage data")
        return _save_if_requested(fig, filepath)
    horizontal = len(labels) > 9 or max(map(len, labels)) > 18
    fig, ax = make_figure(panel_width=max(6.0, min(12.0, 0.5 * len(labels) + 4)))
    if not isinstance(ax, Axes):
        raise TypeError("single-panel coverage plot did not create an Axes")
    positions = np.arange(len(labels))
    if horizontal:
        ax.barh(positions, values, color=theme.positive_color, edgecolor=theme.spine_color)
        configure_category_axis(ax, labels, horizontal=True)
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Species")
    else:
        ax.bar(positions, values, color=theme.positive_color, edgecolor=theme.spine_color)
        configure_category_axis(ax, labels)
        ax.set_ylabel("Coverage")
        ax.set_xlabel("Species")
    ax.set_title(title)
    return _save_if_requested(fig, filepath)


def plot_net_rates(
    net_rates: Mapping[str, float],
    *,
    title: str = "Net reaction rates",
    filepath: str | Path | None = None,
) -> Figure:
    """Plot net reaction rates for a solved mechanism."""

    theme = configure_matplotlib()
    from matplotlib.axes import Axes

    labels = list(net_rates)
    values = [float(net_rates[label]) for label in labels]
    fig, ax = make_figure(panel_height=max(4.0, 0.34 * len(labels) + 2.0))
    if not isinstance(ax, Axes):
        raise TypeError("single-panel rate plot did not create an Axes")
    if not labels:
        add_empty_state(ax, "No net-rate data")
        return _save_if_requested(fig, filepath)
    positions = np.arange(len(labels))
    colors = [theme.positive_color if value >= 0.0 else theme.negative_color for value in values]
    ax.barh(positions, values, color=colors, edgecolor=theme.spine_color)
    configure_category_axis(ax, labels, horizontal=True)
    ax.axvline(0.0, color=theme.spine_color, linewidth=0.8)
    ax.set_xlabel("Rate")
    ax.set_ylabel("Reaction")
    ax.set_title(title)
    return _save_if_requested(fig, filepath)


def plot_descriptor_curve(
    *,
    x_values: Sequence[float],
    y_values: Sequence[float],
    x_label: str,
    y_label: str,
    title: str = "Descriptor scan",
    filepath: str | Path | None = None,
) -> Figure:
    """Plot a 1D descriptor scan such as a bounded volcano sweep."""

    theme = configure_matplotlib()
    from matplotlib.axes import Axes

    x_array, y_array, _removed = sanitize_xy(x_values, y_values)
    fig, ax = make_figure()
    if not isinstance(ax, Axes):
        raise TypeError("single-panel descriptor plot did not create an Axes")
    ax.plot(x_array, y_array, marker="o", color=theme.positive_color, linewidth=2.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    return _save_if_requested(fig, filepath)


def plot_steady_state(
    result: SteadyStateResult,
    *,
    coverage_path: str | Path | None = None,
    rate_path: str | Path | None = None,
) -> dict[str, Figure]:
    """Render the standard pair of steady-state plots."""

    return {
        "coverages": plot_coverages(result.coverages, filepath=coverage_path),
        "net_rates": plot_net_rates(result.net_rates, filepath=rate_path),
    }


__all__ = [
    "LayoutSpec",
    "MM_PER_INCH",
    "NATURE_DOUBLE_COLUMN_WIDTH_IN",
    "NATURE_MAX_HEIGHT_IN",
    "NATURE_ONE_HALF_COLUMN_WIDTH_IN",
    "NATURE_SINGLE_COLUMN_WIDTH_IN",
    "PlotTheme",
    "add_empty_state",
    "add_panel_labels",
    "apply_publication_axes",
    "configure_category_axis",
    "configure_matplotlib",
    "configure_numeric_axis",
    "finalize_figure",
    "get_plot_theme",
    "make_figure",
    "nature_figsize",
    "place_legend",
    "publication_style",
    "plot_coverages",
    "plot_descriptor_curve",
    "plot_net_rates",
    "plot_steady_state",
    "set_default_plot_theme",
    "style_colorbar",
    "wrap_label",
]
