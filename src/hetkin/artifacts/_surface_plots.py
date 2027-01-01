#!/usr/bin/env python3
"""Descriptor surface, panel, matrix, and uncertainty-ellipse figure writers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib, require_matplotlib_pyplot
from hetkin.analysis.beef import ScalingEllipse
from hetkin.execution import OutputArtifactRef
from hetkin.plots.grid2d import DescriptorSurface2D, DescriptorSurfaceMatrix2D
from hetkin.plots.style import (
    configure_matplotlib,
    get_plot_theme,
    style_colorbar,
)

from ._figure_styles import (
    FigureStyleSpec,
    _format_matrix_panel_title,
    _resolve_stem,
    _save_figure_bundle,
)
from .types import FigureKind, SurfaceAnnotation, SurfaceFigureSpec, SurfacePanel, SurfaceScale

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, Normalize
    from matplotlib.figure import Figure


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="descriptor surface figures")


def write_descriptor_surface_figures(
    surface: DescriptorSurface2D,
    output_dir: str | Path,
    *,
    stem: str = "descriptor_surface",
    style: FigureStyleSpec | None = None,
    spec: SurfaceFigureSpec | None = None,
    annotations: Sequence[SurfaceAnnotation] = (),
) -> tuple[OutputArtifactRef, ...]:
    """Write the standard bundle for one 2D descriptor surface."""

    resolved_spec = SurfaceFigureSpec(kind=FigureKind.SURFACE_HEATMAP) if spec is None else spec
    return write_surface_figures(
        surface,
        output_dir,
        stem=stem,
        style=style,
        spec=resolved_spec,
        annotations=annotations,
    )


def write_surface_figures(
    surface: DescriptorSurface2D,
    output_dir: str | Path,
    *,
    stem: str = "surface",
    style: FigureStyleSpec | None = None,
    spec: SurfaceFigureSpec | None = None,
    annotations: Sequence[SurfaceAnnotation] = (),
) -> tuple[OutputArtifactRef, ...]:
    """Write one descriptor-surface figure bundle.

    This is the main contract for single-surface descriptor plots such as
    rates, production rates, single-species coverage maps, or publication-style
    heatmap variants.
    """

    resolved_spec = SurfaceFigureSpec(kind=FigureKind.SURFACE_HEATMAP) if spec is None else spec
    if resolved_spec.kind in {
        FigureKind.SURFACE_PANEL_HEATMAP,
        FigureKind.SURFACE_PANEL_PRETTY_HEATMAP,
        FigureKind.SURFACE_MATRIX_HEATMAP,
        FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP,
    }:
        raise ValueError(
            "panel/matrix figure kinds must use write_surface_panel_figures(...) "
            "or write_surface_matrix_figures(...)"
        )
    resolved_style = FigureStyleSpec() if style is None else style
    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, surface.title or "surface")
    prepared = _prepare_surface_display(surface, resolved_spec, style=resolved_style)
    figure = _plot_single_surface(
        surface,
        prepared=prepared,
        style=resolved_style,
        spec=resolved_spec,
        annotations=annotations,
    )
    try:
        return _save_figure_bundle(
            figure,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_{_surface_stem_suffix(resolved_spec.kind)}",
            style=resolved_style,
            kind=resolved_spec.kind,
            description=_surface_description(resolved_spec.kind),
        )
    finally:
        _plt().close(figure)


def write_surface_panel_figures(
    surfaces: Mapping[str, DescriptorSurface2D] | Sequence[SurfacePanel],
    output_dir: str | Path,
    *,
    stem: str = "surface_panel",
    style: FigureStyleSpec | None = None,
    spec: SurfaceFigureSpec | None = None,
    annotations: Sequence[SurfaceAnnotation] = (),
) -> tuple[OutputArtifactRef, ...]:
    """Write a multi-panel descriptor figure bundle.

    This is the main contract for multi-panel vector outputs where each column
    becomes one named panel (e.g. coverage maps).
    """

    resolved_spec = (
        SurfaceFigureSpec(kind=FigureKind.SURFACE_PANEL_HEATMAP) if spec is None else spec
    )
    if resolved_spec.kind not in {
        FigureKind.SURFACE_PANEL_HEATMAP,
        FigureKind.SURFACE_PANEL_PRETTY_HEATMAP,
    }:
        raise ValueError("single-surface or matrix figure kinds must use their dedicated writers")
    panels = _coerce_surface_panels(surfaces)
    resolved_style = FigureStyleSpec() if style is None else style
    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, "surface_panel")
    figure = _plot_surface_panel_figure(
        panels,
        style=resolved_style,
        spec=resolved_spec,
        annotations=annotations,
    )
    try:
        return _save_figure_bundle(
            figure,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_{_surface_stem_suffix(resolved_spec.kind)}",
            style=resolved_style,
            kind=resolved_spec.kind,
            description=_surface_description(resolved_spec.kind),
        )
    finally:
        _plt().close(figure)


def write_surface_matrix_figures(
    matrix: DescriptorSurfaceMatrix2D,
    output_dir: str | Path,
    *,
    stem: str = "surface_matrix",
    style: FigureStyleSpec | None = None,
    spec: SurfaceFigureSpec | None = None,
    annotations: Sequence[SurfaceAnnotation] = (),
) -> tuple[OutputArtifactRef, ...]:
    """Write a structured descriptor matrix figure bundle.

    This is the explicit artifact contract for structured matrix-of-panels maps
    (e.g. rate control or selectivity control layouts).
    """

    resolved_spec = (
        SurfaceFigureSpec(kind=FigureKind.SURFACE_MATRIX_HEATMAP) if spec is None else spec
    )
    if resolved_spec.kind not in {
        FigureKind.SURFACE_MATRIX_HEATMAP,
        FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP,
    }:
        raise ValueError("matrix figure kinds must use write_surface_matrix_figures(...)")
    resolved_style = FigureStyleSpec() if style is None else style
    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, matrix.title or "surface_matrix")
    figure = _plot_surface_matrix_figure(
        matrix,
        style=resolved_style,
        spec=resolved_spec,
        annotations=annotations,
    )
    try:
        return _save_figure_bundle(
            figure,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_{_surface_stem_suffix(resolved_spec.kind)}",
            style=resolved_style,
            kind=resolved_spec.kind,
            description=_surface_description(resolved_spec.kind),
        )
    finally:
        _plt().close(figure)


def _plot_single_surface(
    surface: DescriptorSurface2D,
    *,
    prepared: _PreparedSurfaceDisplay,
    style: FigureStyleSpec,
    spec: SurfaceFigureSpec,
    annotations: Sequence[SurfaceAnnotation],
) -> Figure:
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    figsize = style.pretty_surface_figsize if _is_pretty_kind(spec.kind) else style.surface_figsize
    figure, axis = _plt().subplots(figsize=figsize, layout="constrained")
    _render_surface_axis(
        axis,
        surface=surface,
        prepared=prepared,
        style=style,
        spec=spec,
        title=spec.title or surface.title,
        annotations=annotations,
    )
    colorbar = figure.colorbar(cast(Any, prepared.mappable), ax=axis)
    colorbar.set_label(spec.colorbar_label or prepared.value_label)
    _style_surface_colorbar(colorbar, style=style)
    return cast("Figure", figure)


def _plot_surface_panel_figure(
    panels: tuple[SurfacePanel, ...],
    *,
    style: FigureStyleSpec,
    spec: SurfaceFigureSpec,
    annotations: Sequence[SurfaceAnnotation],
) -> Figure:
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    prepared_displays = _prepare_surface_group_displays(
        tuple(panel.surface for panel in panels),
        spec,
        style=style,
    )
    figure, flat_axes = _build_surface_axes(
        panel_count=len(panels),
        style=style,
        spec=spec,
    )
    mappables: list[object] = []
    for axis, panel, prepared in zip(flat_axes, panels, prepared_displays, strict=True):
        _render_surface_axis(
            axis,
            surface=panel.surface,
            prepared=prepared,
            style=style,
            spec=spec,
            title=panel.label,
            annotations=annotations,
        )
        if spec.shared_colorbar:
            mappables.append(prepared.mappable)
        else:
            colorbar = figure.colorbar(cast(Any, prepared.mappable), ax=axis)
            colorbar.set_label(spec.colorbar_label or prepared.value_label)
            _style_surface_colorbar(colorbar, style=style)
    figure.suptitle(spec.title or "Descriptor surface panel")
    if spec.shared_colorbar and mappables:
        colorbar = figure.colorbar(
            cast(Any, mappables[0]),
            ax=flat_axes,
            location="right",
            shrink=0.9,
            pad=0.03,
        )
        colorbar.set_label(_shared_colorbar_label(spec, prepared_displays))
        _style_surface_colorbar(colorbar, style=style)
    return figure


def _plot_surface_matrix_figure(
    matrix: DescriptorSurfaceMatrix2D,
    *,
    style: FigureStyleSpec,
    spec: SurfaceFigureSpec,
    annotations: Sequence[SurfaceAnnotation],
) -> Figure:
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    nrows = len(matrix.row_labels)
    ncols = len(matrix.column_labels)
    figure, axes = _plt().subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(style.panel_width_per_column * ncols, style.panel_height_per_row * nrows),
        squeeze=False,
        layout="constrained",
    )
    ordered_surfaces = tuple(
        matrix.surfaces[(row_label, column_label)]
        for row_label in matrix.row_labels
        for column_label in matrix.column_labels
    )
    prepared_displays = _prepare_surface_group_displays(ordered_surfaces, spec, style=style)
    mappables: list[object] = []
    for index, (surface, prepared) in enumerate(
        zip(ordered_surfaces, prepared_displays, strict=True)
    ):
        row_index = index // ncols
        column_index = index % ncols
        row_label = matrix.row_labels[row_index]
        column_label = matrix.column_labels[column_index]
        axis = axes[row_index][column_index]
        _render_surface_axis(
            axis,
            surface=surface,
            prepared=prepared,
            style=style,
            spec=spec,
            title=_format_matrix_panel_title(row_label, column_label),
            annotations=annotations,
        )
        if spec.shared_colorbar:
            mappables.append(prepared.mappable)
        else:
            colorbar = figure.colorbar(cast(Any, prepared.mappable), ax=axis)
            colorbar.set_label(spec.colorbar_label or prepared.value_label)
            _style_surface_colorbar(colorbar, style=style)
    figure.suptitle(spec.title or matrix.title or "Descriptor surface matrix")
    if spec.shared_colorbar and mappables:
        colorbar = figure.colorbar(cast(Any, mappables[0]), ax=axes.ravel().tolist())
        colorbar.set_label(
            _shared_colorbar_label(spec, prepared_displays, fallback=matrix.value_label)
        )
        _style_surface_colorbar(colorbar, style=style)
    return cast("Figure", figure)


@dataclass(slots=True)
class _PreparedSurfaceDisplay:
    """Internal display-space payload for one descriptor surface."""

    values: np.ma.MaskedArray
    value_label: str
    vmin: float
    vmax: float
    cmap: str
    mappable: object | None = None
    norm: Normalize | None = None


def _build_surface_axes(
    *,
    panel_count: int,
    style: FigureStyleSpec,
    spec: SurfaceFigureSpec,
) -> tuple[Figure, list[Axes]]:
    """Create panel axes with a compact special case for tri-panel figures."""

    ncols = min(spec.panel_columns, panel_count)
    nrows = int(ceil(panel_count / ncols))
    if spec.compact_panel_layout and panel_count == 3 and ncols == 2:
        figure = _plt().figure(
            figsize=(style.panel_width_per_column * 2, style.panel_height_per_row * 2),
            layout="constrained",
        )
        grid = figure.add_gridspec(2, 2)
        axes = [
            figure.add_subplot(grid[0, 0]),
            figure.add_subplot(grid[0, 1]),
            figure.add_subplot(grid[1, :]),
        ]
        return figure, axes

    figure, axes_grid = _plt().subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(style.panel_width_per_column * ncols, style.panel_height_per_row * nrows),
        squeeze=False,
        layout="constrained",
    )
    flat_axes = list(axes_grid.flat)
    for axis in flat_axes[panel_count:]:
        axis.set_visible(False)
    return figure, flat_axes[:panel_count]


def _render_surface_axis(
    axis: Axes,
    *,
    surface: DescriptorSurface2D,
    prepared: _PreparedSurfaceDisplay,
    style: FigureStyleSpec,
    spec: SurfaceFigureSpec,
    title: str | None,
    annotations: Sequence[SurfaceAnnotation],
) -> None:
    axis.grid(False)
    axis.set_xlabel(surface.x_label)
    axis.set_ylabel(surface.y_label)
    if title:
        axis.set_title(title)
    _style_surface_axis(axis, surface=surface, style=style)
    require_matplotlib(feature="descriptor surface figures")
    from matplotlib.colors import LogNorm

    if spec.kind is FigureKind.SURFACE_CONTOUR:
        x_mesh, y_mesh = np.meshgrid(
            np.asarray(surface.x_values, dtype=float),
            np.asarray(surface.y_values, dtype=float),
        )
        if isinstance(prepared.norm, LogNorm):
            levels = np.logspace(
                np.log10(prepared.vmin), np.log10(prepared.vmax), spec.contour_levels
            )
        else:
            levels = np.linspace(prepared.vmin, prepared.vmax, spec.contour_levels)
        rendered_cmap = _resolve_surface_cmap(prepared.cmap, spec=spec)
        filled = axis.contourf(
            x_mesh,
            y_mesh,
            prepared.values,
            levels=levels,
            cmap=rendered_cmap,
            norm=prepared.norm,
            vmin=prepared.vmin if prepared.norm is None else None,
            vmax=prepared.vmax if prepared.norm is None else None,
        )
        contour = axis.contour(
            x_mesh,
            y_mesh,
            prepared.values,
            levels=levels,
            colors=style.contour_line_color,
            linewidths=0.55,
            alpha=0.65,
        )
        if spec.show_contour_labels:
            axis.clabel(contour, inline=True, fontsize=max(style.font_size - 3, 7))
        prepared.mappable = filled
    elif _is_pretty_kind(spec.kind) and len(surface.x_values) >= 3 and len(surface.y_values) >= 3:
        x_mesh, y_mesh = np.meshgrid(
            np.asarray(surface.x_values, dtype=float),
            np.asarray(surface.y_values, dtype=float),
        )
        if isinstance(prepared.norm, LogNorm):
            levels = np.logspace(
                np.log10(prepared.vmin), np.log10(prepared.vmax), max(18, spec.contour_levels * 2)
            )
            if _masked_value_fraction(prepared.values) < 0.75:
                levels = np.logspace(
                    np.log10(prepared.vmin),
                    np.log10(prepared.vmax),
                    max(24, spec.contour_levels * 3),
                )
        else:
            levels = np.linspace(prepared.vmin, prepared.vmax, max(18, spec.contour_levels * 2))
            if _masked_value_fraction(prepared.values) < 0.75:
                levels = np.linspace(prepared.vmin, prepared.vmax, max(24, spec.contour_levels * 3))
        rendered_cmap = _resolve_surface_cmap(prepared.cmap, spec=spec)
        filled = axis.contourf(
            x_mesh,
            y_mesh,
            prepared.values,
            levels=levels,
            cmap=rendered_cmap,
            norm=prepared.norm,
            vmin=prepared.vmin if prepared.norm is None else None,
            vmax=prepared.vmax if prepared.norm is None else None,
        )
        contour = axis.contour(
            x_mesh,
            y_mesh,
            prepared.values,
            levels=levels[::2],
            colors=style.contour_line_color,
            linewidths=0.4,
            alpha=0.28,
        )
        if spec.show_contour_labels:
            axis.clabel(contour, inline=True, fontsize=max(style.font_size - 3, 7))
        prepared.mappable = filled
    else:
        rendered_cmap = _resolve_surface_cmap(prepared.cmap, spec=spec)
        if spec.interpolation == "nearest":
            mesh = axis.pcolormesh(
                _axis_edges(surface.x_values),
                _axis_edges(surface.y_values),
                prepared.values,
                shading="auto",
                cmap=rendered_cmap,
                norm=prepared.norm,
                vmin=prepared.vmin if prepared.norm is None else None,
                vmax=prepared.vmax if prepared.norm is None else None,
                rasterized=True,
            )
            prepared.mappable = mesh
        else:
            image = axis.imshow(
                prepared.values,
                origin="lower",
                aspect="auto",
                extent=(
                    min(surface.x_values),
                    max(surface.x_values),
                    min(surface.y_values),
                    max(surface.y_values),
                ),
                interpolation=spec.interpolation,
                cmap=rendered_cmap,
                norm=prepared.norm,
                vmin=prepared.vmin if prepared.norm is None else None,
                vmax=prepared.vmax if prepared.norm is None else None,
            )
            prepared.mappable = image
    if spec.show_points:
        x_mesh, y_mesh = np.meshgrid(
            np.asarray(surface.x_values, dtype=float),
            np.asarray(surface.y_values, dtype=float),
        )
        axis.scatter(
            x_mesh.ravel(),
            y_mesh.ravel(),
            s=style.sample_marker_size,
            facecolors=style.sample_marker_face_color,
            edgecolors=style.sample_marker_edge_color,
            linewidths=0.4,
            alpha=0.7,
        )
    if annotations:
        _draw_surface_annotations(axis, annotations)


def _prepare_surface_display(
    surface: DescriptorSurface2D,
    spec: SurfaceFigureSpec,
    *,
    style: FigureStyleSpec,
) -> _PreparedSurfaceDisplay:
    raw = np.asarray(surface.values, dtype=float)
    values = raw.copy()
    if spec.threshold is not None:
        values = np.where(values >= spec.threshold, values, np.nan)
    value_label = surface.value_label
    if spec.scale is SurfaceScale.LOG10:
        positive = values[np.isfinite(values) & (values > 0.0)]
        if positive.size == 0:
            raise ValueError("log10 surface rendering requires at least one positive finite value")
        floor = spec.threshold if spec.threshold is not None else float(np.min(positive))
        values = np.where(np.isfinite(values) & (values > 0.0), np.maximum(values, floor), np.nan)
    masked = np.ma.masked_invalid(values)
    finite = masked.compressed()
    if finite.size == 0:
        raise ValueError("surface figure would be empty after threshold/scale filtering")
    vmin = (
        float(np.min(finite))
        if spec.vmin is None
        else (10.0 ** float(spec.vmin) if spec.scale is SurfaceScale.LOG10 else float(spec.vmin))
    )
    vmax = (
        float(np.max(finite))
        if spec.vmax is None
        else (10.0 ** float(spec.vmax) if spec.scale is SurfaceScale.LOG10 else float(spec.vmax))
    )
    if spec.symmetric_limits:
        if spec.scale is SurfaceScale.LOG10:
            log_min = np.log10(vmin)
            log_max = np.log10(vmax)
            bound = max(abs(log_min), abs(log_max))
            vmin = 10.0**-bound
            vmax = 10.0**bound
        else:
            bound = max(abs(vmin), abs(vmax))
            vmin = -bound
            vmax = bound
    if np.isclose(vmin, vmax):
        if spec.scale is SurfaceScale.LOG10:
            vmin = max(vmin / 2.0, 1e-30)
            vmax = vmax * 2.0
        else:
            pad = 0.5 if np.isclose(vmin, 0.0) else max(abs(vmin) * 0.05, 1.0e-12)
            vmin -= pad
            vmax += pad
    cmap = spec.cmap or (
        _default_surface_cmap(kind=spec.kind, style=style, symmetric=spec.symmetric_limits)
    )
    require_matplotlib(feature="descriptor surface figures")
    from matplotlib.colors import LogNorm

    norm = LogNorm(vmin=vmin, vmax=vmax) if spec.scale is SurfaceScale.LOG10 else None
    return _PreparedSurfaceDisplay(
        values=masked,
        value_label=value_label,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        norm=norm,
    )


def _prepare_surface_group_displays(
    surfaces: Sequence[DescriptorSurface2D],
    spec: SurfaceFigureSpec,
    *,
    style: FigureStyleSpec,
) -> tuple[_PreparedSurfaceDisplay, ...]:
    """Prepare a group of surfaces and optionally normalize them to one scale."""

    prepared = tuple(_prepare_surface_display(surface, spec, style=style) for surface in surfaces)
    if not prepared:
        return prepared
    if not (spec.shared_colorbar or spec.symmetric_limits):
        return prepared

    minima = [display.vmin for display in prepared]
    maxima = [display.vmax for display in prepared]
    group_vmin = min(minima)
    group_vmax = max(maxima)
    if spec.symmetric_limits:
        if spec.scale is SurfaceScale.LOG10:
            log_min = np.log10(group_vmin)
            log_max = np.log10(group_vmax)
            bound = max(abs(log_min), abs(log_max))
            group_vmin = 10.0**-bound
            group_vmax = 10.0**bound
        else:
            bound = max(abs(group_vmin), abs(group_vmax))
            group_vmin = -bound
            group_vmax = bound
    if np.isclose(group_vmin, group_vmax):
        if spec.scale is SurfaceScale.LOG10:
            group_vmin = max(group_vmin / 2.0, 1e-30)
            group_vmax = group_vmax * 2.0
        else:
            pad = 0.5 if np.isclose(group_vmin, 0.0) else max(abs(group_vmin) * 0.05, 1.0e-12)
            group_vmin -= pad
            group_vmax += pad
    for display in prepared:
        display.vmin = group_vmin
        display.vmax = group_vmax
        if spec.scale is SurfaceScale.LOG10 and display.norm is not None:
            display.norm.vmin = group_vmin
            display.norm.vmax = group_vmax
    return prepared


def _coerce_surface_panels(
    surfaces: Mapping[str, DescriptorSurface2D] | Sequence[SurfacePanel],
) -> tuple[SurfacePanel, ...]:
    if isinstance(surfaces, Mapping):
        panels = tuple(
            SurfacePanel(label=label, surface=surface) for label, surface in surfaces.items()
        )
    else:
        panels = tuple(surfaces)
    if not panels:
        raise ValueError("write_surface_panel_figures requires at least one panel")
    for panel in panels:
        if not isinstance(panel, SurfacePanel):
            raise TypeError("surface panels must be provided as SurfacePanel objects")
    return panels


def _style_surface_axis(
    axis: Axes,
    *,
    surface: DescriptorSurface2D,
    style: FigureStyleSpec,
) -> None:
    """Apply a restrained, publication-friendly style to descriptor axes."""

    axis.set_facecolor(get_plot_theme(style.theme).axes_facecolor)
    axis.set_xlim(min(surface.x_values), max(surface.x_values))
    axis.set_ylim(min(surface.y_values), max(surface.y_values))
    axis.tick_params(
        direction="in",
        length=style.surface_tick_length,
        width=style.surface_tick_width,
        top=True,
        right=True,
    )
    for spine in axis.spines.values():
        spine.set_linewidth(style.surface_spine_width)
        spine.set_color(style.surface_spine_color)


def _style_surface_colorbar(colorbar: Any, *, style: FigureStyleSpec) -> None:
    """Apply crisp Nature hairline framing to figure colorbars."""

    style_colorbar(
        colorbar,
        spine_color=style.surface_spine_color,
        linewidth=style.surface_spine_width,
    )


def _resolve_surface_cmap(cmap: str, *, spec: SurfaceFigureSpec) -> Colormap:
    resolved = _plt().get_cmap(cmap).copy()
    resolved.set_bad(spec.bad_color)
    return cast("Colormap", resolved)


def _axis_edges(values: tuple[float, ...]) -> np.ndarray:
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError("axis values must be a non-empty 1D sequence")
    if axis.size == 1:
        center = float(axis[0])
        return np.asarray((center - 0.5, center + 0.5), dtype=float)
    deltas = np.diff(axis)
    if np.any(deltas <= 0.0):
        raise ValueError("axis values must be strictly increasing")
    edges = np.empty(axis.size + 1, dtype=float)
    edges[1:-1] = axis[:-1] + deltas / 2.0
    edges[0] = axis[0] - deltas[0] / 2.0
    edges[-1] = axis[-1] + deltas[-1] / 2.0
    return edges


def _surface_stem_suffix(kind: FigureKind) -> str:
    suffix_by_kind = {
        FigureKind.SURFACE_HEATMAP: "heatmap",
        FigureKind.SURFACE_CONTOUR: "contour",
        FigureKind.SURFACE_PRETTY_HEATMAP: "pretty_heatmap",
        FigureKind.SURFACE_PANEL_HEATMAP: "panel_heatmap",
        FigureKind.SURFACE_PANEL_PRETTY_HEATMAP: "panel_pretty_heatmap",
        FigureKind.SURFACE_MATRIX_HEATMAP: "matrix_heatmap",
        FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP: "matrix_pretty_heatmap",
    }
    return suffix_by_kind.get(kind, kind.value)


def _surface_description(kind: FigureKind) -> str:
    description_by_kind = {
        FigureKind.SURFACE_HEATMAP: "2D descriptor heatmap.",
        FigureKind.SURFACE_CONTOUR: "2D descriptor filled contour map.",
        FigureKind.SURFACE_PRETTY_HEATMAP: "Publication-style 2D descriptor heatmap.",
        FigureKind.SURFACE_PANEL_HEATMAP: "Multi-panel descriptor heatmap figure.",
        FigureKind.SURFACE_PANEL_PRETTY_HEATMAP: "Publication-style multi-panel descriptor heatmap figure.",
        FigureKind.SURFACE_MATRIX_HEATMAP: "Structured descriptor matrix heatmap figure.",
        FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP: "Publication-style structured descriptor matrix heatmap figure.",
    }
    return description_by_kind.get(kind, "Figure artifact.")


def _is_pretty_kind(kind: FigureKind) -> bool:
    return kind in {
        FigureKind.SURFACE_PRETTY_HEATMAP,
        FigureKind.SURFACE_PANEL_PRETTY_HEATMAP,
        FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP,
    }


def _default_surface_cmap(*, kind: FigureKind, style: FigureStyleSpec, symmetric: bool) -> str:
    if symmetric:
        return "RdBu_r"
    return style.pretty_surface_cmap if _is_pretty_kind(kind) else style.surface_cmap


def _shared_colorbar_label(
    spec: SurfaceFigureSpec,
    prepared_displays: Sequence[_PreparedSurfaceDisplay],
    *,
    fallback: str | None = None,
) -> str:
    if spec.colorbar_label:
        return spec.colorbar_label
    labels = {display.value_label for display in prepared_displays}
    if len(labels) == 1:
        return next(iter(labels))
    if fallback:
        return fallback
    return "Value"


def _draw_surface_annotations(
    axis: Axes,
    annotations: Sequence[SurfaceAnnotation],
) -> None:
    """Draw labeled reference markers on top of a descriptor surface."""

    for annotation in annotations:
        axis.scatter(
            (annotation.x,),
            (annotation.y,),
            s=annotation.marker_size,
            c=(annotation.color,),
            marker=annotation.marker,
            edgecolors=annotation.marker_edge_color,
            linewidths=annotation.marker_edge_width,
            zorder=5,
        )
        ha = "left" if annotation.text_dx >= 0 else "right"
        va = (
            "center"
            if np.isclose(annotation.text_dy, 0.0)
            else ("bottom" if annotation.text_dy > 0 else "top")
        )
        text = axis.text(
            annotation.x + annotation.text_dx,
            annotation.y + annotation.text_dy,
            annotation.label,
            fontsize=annotation.font_size,
            color=annotation.color,
            ha=ha,
            va=va,
            fontweight="semibold",
            zorder=6,
        )
        if annotation.text_outline_width > 0.0:
            require_matplotlib(feature="descriptor surface figures")
            import matplotlib.patheffects as patheffects

            text.set_path_effects(
                [
                    patheffects.withStroke(
                        linewidth=annotation.text_outline_width,
                        foreground=annotation.text_outline_color,
                    )
                ]
            )


def _masked_value_fraction(values: np.ma.MaskedArray) -> float:
    """Return the fraction of finite cells that remain drawable."""

    total = int(values.size)
    if total == 0:
        return 0.0
    return float(np.ma.count(values)) / float(total)


def write_ellipse_overlay_figure(
    surface: DescriptorSurface2D,
    ellipses: Sequence[ScalingEllipse],
    output_dir: str | Path,
    *,
    stem: str = "volcano_ellipse_overlay",
    style: FigureStyleSpec | None = None,
    spec: SurfaceFigureSpec | None = None,
    labels: Sequence[str] | None = None,
    ellipse_edge_color: str = "#111111",
    ellipse_fill_color: str | None = None,
    ellipse_fill_alpha: float = 0.15,
    ellipse_line_width: float = 1.4,
) -> tuple[OutputArtifactRef, ...]:
    """Write a descriptor surface overlaid with BEEF covariance ellipses.

    Additive artifact writer: renders ``surface`` with the standard surface
    pipeline and draws one parametric 1-sigma ellipse per
    :class:`hetkin.analysis.beef.ScalingEllipse` (as prepared by
    ``hetkin.analysis.beef.volcano_ellipse_overlay``) on top.  The ellipse
    semi-axes are ``sigma * sqrt(eigenvalue)`` of the material's 2x2 ensemble
    covariance, so the overlay visualizes BEEF-vdW uncertainty at each
    volcano reference point.

    Parameters
    ----------
    surface:
        Descriptor surface (e.g. the volcano activity map) to draw underneath.
    ellipses:
        Per-material confidence ellipses on the same coordinate axes.
    output_dir:
        Directory the figure bundle is written to.
    stem:
        Output file stem (``<stem>.<format>`` per style format).
    style:
        Figure style; defaults to :class:`FigureStyleSpec`.
    spec:
        Surface figure spec for the underlying heatmap.
    labels:
        Optional per-ellipse text labels drawn at each ellipse center.
    """
    resolved_style = FigureStyleSpec() if style is None else style
    resolved_spec = SurfaceFigureSpec(kind=FigureKind.SURFACE_HEATMAP) if spec is None else spec
    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, surface.title or "volcano_ellipse_overlay")
    if labels is not None and len(labels) != len(ellipses):
        raise ValueError(
            f"labels must provide one label per ellipse; got {len(labels)} for {len(ellipses)}"
        )
    configure_matplotlib(
        font_size=resolved_style.font_size, dpi=resolved_style.dpi, theme=resolved_style.theme
    )
    prepared = _prepare_surface_display(surface, resolved_spec, style=resolved_style)
    figure, axis = _plt().subplots(figsize=resolved_style.surface_figsize, layout="constrained")
    _render_surface_axis(
        axis,
        surface=surface,
        prepared=prepared,
        style=resolved_style,
        spec=resolved_spec,
        title=resolved_spec.title or surface.title,
        annotations=(),
    )
    colorbar = figure.colorbar(cast(Any, prepared.mappable), ax=axis)
    colorbar.set_label(resolved_spec.colorbar_label or prepared.value_label)
    _style_surface_colorbar(colorbar, style=resolved_style)
    _draw_ellipse_overlay(
        axis,
        ellipses,
        labels=labels,
        edge_color=ellipse_edge_color,
        fill_color=ellipse_fill_color,
        fill_alpha=ellipse_fill_alpha,
        line_width=ellipse_line_width,
    )
    try:
        return _save_figure_bundle(
            figure,
            output_dir=resolved_dir,
            stem=resolved_stem,
            style=resolved_style,
            kind=FigureKind.SURFACE_HEATMAP,
            description="Descriptor surface with BEEF covariance-ellipse overlay.",
        )
    finally:
        _plt().close(figure)


def _draw_ellipse_overlay(
    axis: Axes,
    ellipses: Sequence[ScalingEllipse],
    *,
    labels: Sequence[str] | None,
    edge_color: str,
    fill_color: str | None,
    fill_alpha: float,
    line_width: float,
) -> None:
    """Draw one parametric confidence ellipse per :class:`ScalingEllipse`."""
    if not 0.0 <= fill_alpha <= 1.0:
        raise ValueError(f"ellipse_fill_alpha must lie in [0, 1]; got {fill_alpha}")
    theta = np.linspace(0.0, 2.0 * np.pi, 128)
    for index, ellipse in enumerate(ellipses):
        if not np.all(np.isfinite([ellipse.center_x, ellipse.center_y])):
            raise ValueError(f"ellipse {index} has a non-finite center")
        if ellipse.semimajor < 0.0 or ellipse.semiminor < 0.0:
            raise ValueError(f"ellipse {index} has negative semi-axes")
        phi = np.radians(ellipse.angle_deg)
        x = ellipse.center_x + ellipse.semimajor * np.cos(theta) * np.cos(phi)
        x -= ellipse.semiminor * np.sin(theta) * np.sin(phi)
        y = ellipse.center_y + ellipse.semimajor * np.cos(theta) * np.sin(phi)
        y += ellipse.semiminor * np.sin(theta) * np.cos(phi)
        if fill_color is not None:
            axis.fill(
                x,
                y,
                color=fill_color,
                alpha=fill_alpha,
                linewidth=0.0,
                zorder=4,
            )
        axis.plot(x, y, color=edge_color, linewidth=line_width, zorder=5)
        if labels is not None:
            axis.text(
                ellipse.center_x,
                ellipse.center_y,
                str(labels[index]),
                fontsize=9.5,
                color=edge_color,
                ha="center",
                va="center",
                fontweight="semibold",
                zorder=6,
            )
