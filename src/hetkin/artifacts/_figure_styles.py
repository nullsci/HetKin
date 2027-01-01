#!/usr/bin/env python3
"""Shared figure palette, style specifications, and axis formatting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import floor, log10
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib
from hetkin.execution import CanonicalOutput, OutputArtifactRef
from hetkin.plots.style import finalize_figure, get_plot_theme, nature_figsize

from .types import FigureKind

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


CanonicalFigurePayload = CanonicalOutput


STATIC_FIGURE_FORMATS = frozenset(
    {
        "pdf",
        "png",
        "svg",
        "jpg",
        "jpeg",
        "webp",
        "tif",
        "tiff",
    }
)


@dataclass(frozen=True, slots=True)
class FigurePaletteSpec:
    """Named color palette for artifact-layer figures."""

    name: str
    coverage_color: str
    positive_rate_color: str
    negative_rate_color: str
    surface_cmap: str
    pretty_surface_cmap: str
    contour_line_color: str
    grid_color: str
    surface_spine_color: str
    sample_marker_edge_color: str
    sample_marker_face_color: str


FIGURE_PALETTES: Mapping[str, FigurePaletteSpec] = {
    "nature": FigurePaletteSpec(
        name="nature",
        coverage_color="#3C5488",
        positive_rate_color="#00A087",
        negative_rate_color="#E64B35",
        surface_cmap="cividis",
        pretty_surface_cmap="viridis",
        contour_line_color="#1A1A1A",
        grid_color="#E5E7EB",
        surface_spine_color="#1A1A1A",
        sample_marker_edge_color="#1A1A1A",
        sample_marker_face_color="#FFFFFF",
    ),
    "hetkin": FigurePaletteSpec(
        name="hetkin",
        coverage_color="#1f4e79",
        positive_rate_color="#2a7f62",
        negative_rate_color="#b23a48",
        surface_cmap="viridis",
        pretty_surface_cmap="cividis",
        contour_line_color="#1a1a1a",
        grid_color="#d8dde3",
        surface_spine_color="#1a1a1a",
        sample_marker_edge_color="#111111",
        sample_marker_face_color="#ffffff",
    ),
    "colorblind": FigurePaletteSpec(
        name="colorblind",
        coverage_color="#0072B2",
        positive_rate_color="#009E73",
        negative_rate_color="#D55E00",
        surface_cmap="cividis",
        pretty_surface_cmap="viridis",
        contour_line_color="#222222",
        grid_color="#d9d9d9",
        surface_spine_color="#222222",
        sample_marker_edge_color="#222222",
        sample_marker_face_color="#ffffff",
    ),
    "dark": FigurePaletteSpec(
        name="dark",
        coverage_color="#6baed6",
        positive_rate_color="#74c476",
        negative_rate_color="#fb6a4a",
        surface_cmap="magma",
        pretty_surface_cmap="inferno",
        contour_line_color="#f2f2f2",
        grid_color="#444444",
        surface_spine_color="#f2f2f2",
        sample_marker_edge_color="#f2f2f2",
        sample_marker_face_color="#111111",
    ),
    "print": FigurePaletteSpec(
        name="print",
        coverage_color="#4d4d4d",
        positive_rate_color="#252525",
        negative_rate_color="#969696",
        surface_cmap="Greys",
        pretty_surface_cmap="Greys",
        contour_line_color="#000000",
        grid_color="#c7c7c7",
        surface_spine_color="#000000",
        sample_marker_edge_color="#000000",
        sample_marker_face_color="#ffffff",
    ),
}


@dataclass(frozen=True, slots=True)
class FigureStyleSpec:
    """Default figure style tuned for Nature-grade publication exports."""

    theme: str = "nature"
    formats: tuple[str, ...] = ("pdf", "png")
    font_size: int = 9
    dpi: int = 300
    transparent: bool = False
    facecolor: str | None = None
    edgecolor: str | None = None
    metadata: Mapping[str, str] | None = None
    line_width: float = 1.6
    steady_state_figsize: tuple[float, float] = (5.4, 3.8)
    time_series_figsize: tuple[float, float] = (5.8, 3.9)
    surface_figsize: tuple[float, float] = (5.6, 4.3)
    pretty_surface_figsize: tuple[float, float] = (5.9, 4.5)
    panel_width_per_column: float = 4.5
    panel_height_per_row: float = 3.6
    coverage_color: str = "#3C5488"
    positive_rate_color: str = "#00A087"
    negative_rate_color: str = "#E64B35"
    surface_cmap: str = "cividis"
    pretty_surface_cmap: str = "viridis"
    contour_line_color: str = "#1A1A1A"
    surface_spine_color: str = "#1A1A1A"
    surface_spine_width: float = 0.75
    surface_tick_length: float = 3.2
    surface_tick_width: float = 0.7
    sample_marker_edge_color: str = "#1A1A1A"
    sample_marker_face_color: str = "#FFFFFF"
    sample_marker_size: float = 14.0
    grid_color: str = "#E5E7EB"
    grid_alpha: float = 0.35
    grid_line_width: float = 0.45
    trajectory_marker: str = "o"
    trajectory_marker_size: float = 3.6
    legend_columns: int = 2
    coverage_y_margin: float = 0.02
    bar_orientation: str = "vertical"
    show_bar_values: bool = False
    bar_value_format: str = "{:.3g}"
    series_mode: str = "line"
    time_series_y_scale: str = "linear"
    fill_series_area: bool = False
    series_area_alpha: float = 0.12

    def __post_init__(self) -> None:
        normalized_formats = _normalize_figure_formats(self.formats)
        if not normalized_formats:
            raise ValueError("FigureStyleSpec.formats must contain at least one format")
        object.__setattr__(self, "formats", normalized_formats)
        if int(self.dpi) <= 0:
            raise ValueError("FigureStyleSpec.dpi must be > 0")
        object.__setattr__(self, "dpi", int(self.dpi))
        if self.metadata is not None:
            object.__setattr__(
                self,
                "metadata",
                {str(key): str(value) for key, value in self.metadata.items()},
            )
        if self.bar_orientation not in {"vertical", "horizontal", "auto"}:
            raise ValueError(
                "FigureStyleSpec.bar_orientation must be vertical, horizontal, or auto"
            )
        if self.series_mode not in {"line", "step"}:
            raise ValueError("FigureStyleSpec.series_mode must be line or step")
        if self.time_series_y_scale not in {"linear", "log", "symlog"}:
            raise ValueError("FigureStyleSpec.time_series_y_scale must be linear, log, or symlog")
        if float(self.series_area_alpha) < 0.0:
            raise ValueError("FigureStyleSpec.series_area_alpha must be >= 0")
        object.__setattr__(self, "series_area_alpha", float(self.series_area_alpha))

    @classmethod
    def from_palette(cls, palette: str | FigurePaletteSpec, **overrides: object) -> FigureStyleSpec:
        """Build a style from a named palette plus optional dataclass overrides."""

        palette_spec = get_figure_palette(palette)
        values: dict[str, object] = {
            "theme": palette_spec.name,
            "coverage_color": palette_spec.coverage_color,
            "positive_rate_color": palette_spec.positive_rate_color,
            "negative_rate_color": palette_spec.negative_rate_color,
            "surface_cmap": palette_spec.surface_cmap,
            "pretty_surface_cmap": palette_spec.pretty_surface_cmap,
            "contour_line_color": palette_spec.contour_line_color,
            "grid_color": palette_spec.grid_color,
            "surface_spine_color": palette_spec.surface_spine_color,
            "sample_marker_edge_color": palette_spec.sample_marker_edge_color,
            "sample_marker_face_color": palette_spec.sample_marker_face_color,
        }
        values.update(overrides)
        return cls(**cast(Any, values))

    @classmethod
    def nature(
        cls,
        *,
        columns: float = 1.5,
        aspect: float = 0.72,
        dpi: int = 300,
        formats: tuple[str, ...] = ("pdf", "png"),
        **overrides: object,
    ) -> FigureStyleSpec:
        """Build a Nature journal preset matching official 89/130/183 mm column widths."""

        figsize = nature_figsize(columns=columns, aspect=aspect)
        panel_figsize = (figsize[0], min(9.7, max(2.2, figsize[1] * 1.05)))
        font_size = 8 if float(columns) <= 1.1 else 9
        line_width = 1.35 if float(columns) <= 1.1 else 1.6
        marker_size = 3.0 if float(columns) <= 1.1 else 3.6
        panel_w = max(2.8, nature_figsize(columns=columns, ncols=2, aspect=aspect)[0])
        panel_h = max(2.3, panel_w * 0.78)
        defaults: dict[str, object] = {
            "formats": formats,
            "font_size": font_size,
            "dpi": dpi,
            "line_width": line_width,
            "trajectory_marker_size": marker_size,
            "legend_columns": 1 if float(columns) <= 1.1 else 2,
            "steady_state_figsize": figsize,
            "time_series_figsize": figsize,
            "surface_figsize": panel_figsize,
            "pretty_surface_figsize": panel_figsize,
            "panel_width_per_column": panel_w,
            "panel_height_per_row": panel_h,
        }
        defaults.update(overrides)
        return cls.from_palette("nature", **defaults)


def get_figure_palette(palette: str | FigurePaletteSpec) -> FigurePaletteSpec:
    """Return a built-in figure palette by name."""

    if isinstance(palette, FigurePaletteSpec):
        return palette
    name = str(palette).strip().lower()
    try:
        return FIGURE_PALETTES[name]
    except KeyError as exc:
        supported = ", ".join(sorted(FIGURE_PALETTES))
        raise ValueError(
            f"unknown figure palette {palette!r}; supported palettes: {supported}"
        ) from exc


def _normalize_figure_formats(formats: Sequence[str]) -> tuple[str, ...]:
    """Normalize and validate static Matplotlib output formats.

    GIF/MP4/WebM are intentionally not accepted here because they need an
    animation writer rather than a static ``Figure.savefig`` path.
    """

    normalized: list[str] = []
    for item in formats:
        fmt = str(item).strip().lower().lstrip(".")
        if not fmt:
            raise ValueError("FigureStyleSpec.formats cannot contain blank entries")
        if fmt not in STATIC_FIGURE_FORMATS:
            supported = ", ".join(sorted(STATIC_FIGURE_FORMATS))
            raise ValueError(
                f"unsupported static figure format {fmt!r}; supported formats: {supported}. "
                "Use hetkin.plots.animate_lattice_snapshots for GIF/MP4/WebM outputs."
            )
        if fmt not in normalized:
            normalized.append(fmt)
    return tuple(normalized)


def _style_quantitative_axis(
    axis: Axes,
    *,
    style: FigureStyleSpec,
    grid_axis: Literal["both", "x", "y"] = "y",
) -> None:
    """Apply restrained Nature-style axes for bars and traces."""

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(0.75)
    axis.spines["bottom"].set_linewidth(0.75)
    axis.tick_params(direction="out", length=3.5, width=0.75)
    axis.set_axisbelow(True)
    axis.grid(
        True,
        axis=grid_axis,
        linestyle="--",
        color=style.grid_color,
        alpha=style.grid_alpha,
        linewidth=style.grid_line_width,
    )


def _nice_axis_limit(value: float, *, minimum: float) -> float:
    """Round an upper axis bound to a readable 1/2/5 x 10^n value."""

    safe_minimum = max(float(minimum), 1.0e-300)
    target = max(float(value), safe_minimum)
    exponent = floor(log10(target))
    scaled = target / (10.0**exponent)
    if scaled <= 1.0:
        factor = 1.0
    elif scaled <= 2.0:
        factor = 2.0
    elif scaled <= 5.0:
        factor = 5.0
    else:
        factor = 10.0
    return factor * (10.0**exponent)


def _max_finite_abs(values: Sequence[float] | np.ndarray) -> float:
    finite = [abs(float(value)) for value in values if np.isfinite(value)]
    return max(finite, default=0.0)


def _max_finite_value(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    return max(finite, default=0.0)


def _configure_scalar_formatter(axis: Axes, *, orientation: str) -> None:
    require_matplotlib(feature="artifact figure formatting")
    from matplotlib.ticker import ScalarFormatter

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-2, 2))
    formatter.set_useOffset(False)
    if orientation == "horizontal":
        axis.xaxis.set_major_formatter(formatter)
    else:
        axis.yaxis.set_major_formatter(formatter)


def _resolve_display_scale(values: Sequence[float] | np.ndarray) -> float:
    max_abs = _max_finite_abs(values)
    if max_abs <= 0.0 or (1.0e-6 <= max_abs < 1.0e4):
        return 1.0
    exponent = floor(log10(max_abs))
    return 10.0**exponent


def _scaled_axis_label(label: str, scale: float) -> str:
    if np.isclose(scale, 1.0):
        return label
    exponent = round(log10(abs(scale)))
    return rf"{label} ($\times 10^{{{exponent}}}$)"


def _join_axis_notes(*notes: str | None) -> str | None:
    parts = [note for note in notes if note]
    return "\n".join(parts) if parts else None


def _set_nonnegative_bar_limits(
    axis: Axes,
    values: Sequence[float],
    *,
    orientation: str,
    style: FigureStyleSpec,
) -> str | None:
    max_value = _max_finite_value(values)
    if max_value <= 0.0:
        upper = 0.05
        note = "All plotted values are zero."
    elif max_value < 0.1:
        upper = min(1.0, _nice_axis_limit(max_value * 1.15, minimum=0.05))
        note = f"Zoomed axis; max value = {max_value:.2e}."
    elif max_value > 0.85:
        upper = min(1.08, max(max_value * 1.06, 1.04))
        note = None
    else:
        upper = min(1.0, _nice_axis_limit(max_value * 1.15, minimum=max(max_value, 0.1)))
        note = None
    lower = -min(style.coverage_y_margin, upper * 0.08)
    if orientation == "horizontal":
        axis.set_xlim(lower, upper)
    else:
        axis.set_ylim(lower, upper)
    if upper < 1.0e-2:
        _configure_scalar_formatter(axis, orientation=orientation)
    return note


def _set_signed_bar_limits(
    axis: Axes,
    values: Sequence[float],
    *,
    orientation: str,
) -> str | None:
    max_abs = _max_finite_abs(values)
    if max_abs <= 0.0:
        bound = 0.05
        note = "All plotted values are zero."
    else:
        bound = _nice_axis_limit(max_abs * 1.15, minimum=max_abs)
        note = None
    if orientation == "horizontal":
        axis.set_xlim(-bound, bound)
    else:
        axis.set_ylim(-bound, bound)
    if bound < 1.0e-2 or bound >= 1.0e3:
        _configure_scalar_formatter(axis, orientation=orientation)
    return note


def _bar_tip(bar: Any, value: float, *, orientation: str) -> tuple[float, float]:
    if orientation == "horizontal":
        return float(value), float(bar.get_y() + bar.get_height() / 2.0)
    return float(bar.get_x() + bar.get_width() / 2.0), float(value)


def _emphasize_small_bars(
    axis: Axes,
    bars: Sequence[Any],
    values: Sequence[float],
    *,
    orientation: str,
    colors: Sequence[str],
) -> None:
    if orientation == "horizontal":
        lower, upper = axis.get_xlim()
    else:
        lower, upper = axis.get_ylim()
    span = max(abs(upper - lower), 1.0e-12)
    visible_threshold = span * 0.03
    x_coords: list[float] = []
    y_coords: list[float] = []
    marker_colors: list[str] = []
    for bar, value, color in zip(bars, values, colors, strict=False):
        if abs(float(value)) > visible_threshold:
            continue
        x_coord, y_coord = _bar_tip(bar, float(value), orientation=orientation)
        x_coords.append(x_coord)
        y_coords.append(y_coord)
        marker_colors.append(color)
    if not x_coords:
        return
    axis.scatter(
        x_coords,
        y_coords,
        s=18.0,
        c=marker_colors,
        edgecolors=axis.spines["left"].get_edgecolor(),
        linewidths=0.45,
        zorder=5,
        clip_on=False,
    )


def _should_force_bar_value_labels(values: Sequence[float], *, nonnegative: bool) -> bool:
    if len(values) > 10:
        return False
    max_abs = _max_finite_abs(values)
    if max_abs <= 0.0:
        return True
    if nonnegative:
        return _max_finite_value(values) < 0.05
    return max_abs < 1.0e-6


def _maybe_add_axis_note(axis: Axes, note: str | None, *, style: FigureStyleSpec) -> None:
    if not note:
        return
    theme = get_plot_theme(style.theme)
    axis.text(
        0.02,
        0.98,
        cast(str, note),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=max(style.font_size - 2, 8),
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": theme.axes_facecolor,
            "edgecolor": theme.spine_color,
            "alpha": 0.92,
        },
    )


def _set_series_coverage_limits(
    axis: Axes,
    series_arrays: Sequence[np.ndarray],
    *,
    style: FigureStyleSpec,
) -> str | None:
    finite_values = np.concatenate(
        [values[np.isfinite(values)] for values in series_arrays if values.size], dtype=float
    )
    if finite_values.size == 0:
        margin = style.coverage_y_margin
        axis.set_ylim(-margin, 1.0 + margin)
        return None
    max_value = float(np.max(finite_values))
    min_value = float(np.min(finite_values))
    if max_value <= 0.0:
        axis.set_ylim(-style.coverage_y_margin, 0.05)
        return "All plotted values are zero."
    if max_value < 0.1:
        upper = min(1.0, _nice_axis_limit(max_value * 1.15, minimum=0.05))
        lower = min(-style.coverage_y_margin, min_value - upper * 0.05)
        axis.set_ylim(lower, upper)
        if upper < 1.0e-2:
            _configure_scalar_formatter(axis, orientation="vertical")
        return f"Zoomed axis; max value = {max_value:.2e}."
    margin = style.coverage_y_margin
    axis.set_ylim(-margin, 1.0 + margin)
    return None


def _set_series_value_limits(axis: Axes, series_arrays: Sequence[np.ndarray]) -> str | None:
    finite_parts = [values[np.isfinite(values)] for values in series_arrays if values.size]
    if not finite_parts:
        return None
    finite_values = np.concatenate(finite_parts, dtype=float)
    max_abs = float(np.max(np.abs(finite_values))) if finite_values.size else 0.0
    if max_abs <= 0.0:
        axis.set_ylim(-0.05, 0.05)
        return "All plotted values are zero."
    if max_abs < 1.0e-6:
        bound = _nice_axis_limit(max_abs * 1.15, minimum=max_abs)
        axis.set_ylim(-bound, bound)
        _configure_scalar_formatter(axis, orientation="vertical")
        return f"Axis scaled around zero; max |value| = {max_abs:.2e}."
    return None


def _resolve_bar_orientation(labels: Sequence[str], style: FigureStyleSpec) -> str:
    if style.bar_orientation in {"vertical", "horizontal"}:
        return style.bar_orientation
    longest = max((len(str(label)) for label in labels), default=0)
    return "horizontal" if len(labels) > 8 or longest > 14 else "vertical"


def _annotate_bars(
    axis: Axes,
    bars: Sequence[Any],
    values: Sequence[float],
    *,
    orientation: str,
    style: FigureStyleSpec,
    label_values: Sequence[float] | None = None,
) -> None:
    labels = values if label_values is None else label_values
    for bar, value, label_value in zip(bars, values, labels, strict=False):
        label = style.bar_value_format.format(label_value)
        if orientation == "horizontal":
            x_coord = float(bar.get_width())
            y_coord = float(bar.get_y() + bar.get_height() / 2.0)
            offset = 3 if value >= 0.0 else -3
            axis.annotate(
                label,
                xy=(x_coord, y_coord),
                xytext=(offset, 0),
                textcoords="offset points",
                va="center",
                ha="left" if value >= 0.0 else "right",
                fontsize=max(style.font_size - 2, 7),
            )
        else:
            x_coord = float(bar.get_x() + bar.get_width() / 2.0)
            y_coord = float(bar.get_height())
            offset = 3 if value >= 0.0 else -3
            axis.annotate(
                label,
                xy=(x_coord, y_coord),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0.0 else "top",
                fontsize=max(style.font_size - 2, 7),
            )


def _save_figure_bundle(
    figure: Figure,
    *,
    output_dir: Path,
    stem: str,
    style: FigureStyleSpec,
    kind: FigureKind,
    description: str,
) -> tuple[OutputArtifactRef, ...]:
    artifacts: list[OutputArtifactRef] = []
    finalize_figure(figure)
    for fmt in style.formats:
        output_path = output_dir / f"{stem}.{fmt}"
        save_kwargs: dict[str, object] = {
            "bbox_inches": "tight",
            "pad_inches": 0.06,
            "transparent": style.transparent,
        }
        if fmt not in {"pdf", "svg", "eps", "ps"}:
            save_kwargs["dpi"] = style.dpi
        if style.facecolor is not None:
            save_kwargs["facecolor"] = style.facecolor
        if style.edgecolor is not None:
            save_kwargs["edgecolor"] = style.edgecolor
        metadata = _metadata_for_format(style.metadata, fmt)
        if metadata is not None:
            save_kwargs["metadata"] = metadata
        figure.savefig(output_path, **cast(Any, save_kwargs))
        artifacts.append(
            OutputArtifactRef(
                kind=kind.value,
                path=str(output_path),
                format=fmt,
                description=description,
            )
        )
    return tuple(artifacts)


def _metadata_for_format(metadata: Mapping[str, str] | None, fmt: str) -> Mapping[str, str] | None:
    """Return Matplotlib metadata only for formats that support it reliably."""

    if metadata is None or fmt not in {"pdf", "png", "svg"}:
        return None
    return metadata


def _resolve_stem(stem: str | None, fallback: str) -> str:
    candidate = fallback if stem is None else stem
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(candidate)).strip("._")
    return normalized or "figure"


def _compose_plot_title(problem_name: str, figure_subject: str) -> str:
    """Build a shorter, publication-friendlier canonical figure title."""

    normalized_name = _strip_title_boilerplate(_humanize_identifier(problem_name))
    normalized_subject = _strip_title_boilerplate(_humanize_identifier(figure_subject))
    if not normalized_name:
        return normalized_subject

    name_tokens = {token for token in re.findall(r"[A-Za-z0-9]+", normalized_name.lower())}
    subject_tokens = [token for token in re.findall(r"[A-Za-z0-9]+", normalized_subject.lower())]
    novel_tokens = [token for token in subject_tokens if token not in name_tokens]
    if not novel_tokens:
        return normalized_name
    if len(novel_tokens) == 1:
        return f"{normalized_name}: {novel_tokens[0]}"
    return f"{normalized_name}: {normalized_subject}"


def _format_matrix_panel_title(row_label: str, column_label: str) -> str:
    """Render matrix-panel labels in a more report-friendly style."""

    left = _humanize_identifier(row_label)
    right = _humanize_identifier(column_label)
    if not left:
        return right
    if not right:
        return left
    return f"{left} / {right}"


def _humanize_identifier(value: str) -> str:
    """Convert a low-level identifier into a cleaner display label."""

    normalized = re.sub(r"[_-]+", " ", str(value)).strip()
    return re.sub(r"\s+", " ", normalized)


def _strip_title_boilerplate(value: str) -> str:
    """Remove low-information example/demo words from generated titles."""

    boilerplate = {
        "artifact",
        "artifacts",
        "case",
        "demo",
        "doc",
        "documentation",
        "example",
        "figure",
        "figures",
        "gallery",
        "synthetic",
    }
    tokens = value.split()
    kept = [token for token in tokens if token.lower() not in boilerplate]
    return " ".join(kept) if kept else value
