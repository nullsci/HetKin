#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Interactive volcano plot explorer with hover tooltips.

Renders a descriptor-space heatmap using Bokeh with optional contour overlays,
log/linear scale toggle, Sabatier peak marker, and click-to-inspect coverage
breakdown.  Wraps :class:`hetkin.plots.grid2d.DescriptorSurface2D`.
"""

from __future__ import annotations

from typing import Any, cast

# pyright: reportMissingImports=false
import warnings

import numpy as np

from hetkin._optional_deps import require_optional_module
from hetkin.plots.grid2d import DescriptorSurface2D
from hetkin.widgets._compat import (
    import_bokeh_models,
    import_bokeh_plotting,
    import_panel,
    require_panel,
)


class VolcanoExplorer:
    """Interactive volcano plot with hover tooltips showing coverage/rates.

    Parameters
    ----------
    surface:
        A :class:`DescriptorSurface2D` containing the observable to display
        (typically ``log10(TOF)`` or raw TOF values).
    descriptor_labels:
        Optional ``(x_label, y_label)`` override.
    observable:
        Label for the z-axis (default ``"tof"``).
    """

    def __init__(
        self,
        surface: DescriptorSurface2D,
        *,
        descriptor_labels: tuple[str, str] | None = None,
        observable: str = "tof",
    ) -> None:
        require_panel()
        self._surface = surface
        self._x_label = descriptor_labels[0] if descriptor_labels else surface.x_label
        self._y_label = descriptor_labels[1] if descriptor_labels else surface.y_label
        self._observable = observable
        self._layout: Any | None = None

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self) -> Any:
        pn = import_panel()
        bk_figure = import_bokeh_plotting().figure
        bk_models = import_bokeh_models()
        ColumnDataSource = bk_models.ColumnDataSource
        HoverTool = bk_models.HoverTool
        LinearColorMapper = bk_models.LinearColorMapper
        LogColorMapper = bk_models.LogColorMapper
        ColorBar = require_optional_module(
            "bokeh.models.annotations", extra="gui", feature="HetKin interactive widgets"
        ).ColorBar

        pn.extension()

        x_vals = np.array(self._surface.x_values)
        y_vals = np.array(self._surface.y_values)
        values = np.asarray(self._surface.values, dtype=float)

        ny, nx = values.shape
        dx = float(x_vals[1] - x_vals[0]) if nx > 1 else 1.0
        dy = float(y_vals[1] - y_vals[0]) if ny > 1 else 1.0

        # Flatten to column data
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for iy in range(ny):
            for ix in range(nx):
                xs.append(float(x_vals[ix]))
                ys.append(float(y_vals[iy]))
                zs.append(float(values[iy, ix]))

        source = ColumnDataSource(data={"x": xs, "y": ys, "z": zs})

        # Determine finite range for colour mapper
        finite_vals = [v for v in zs if np.isfinite(v)]
        if finite_vals:
            vmin, vmax = min(finite_vals), max(finite_vals)
        else:
            vmin, vmax = 0.0, 1.0
        if vmin == vmax:
            vmax = vmin + 1.0

        linear_mapper = LinearColorMapper(palette="Viridis256", low=vmin, high=vmax)

        fig = bk_figure(
            width=600,
            height=500,
            title=self._surface.title or "Volcano Explorer",
            x_axis_label=self._x_label,
            y_axis_label=self._y_label,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        rects = fig.rect(
            x="x",
            y="y",
            width=abs(dx),
            height=abs(dy),
            source=source,
            fill_color={"field": "z", "transform": linear_mapper},
            line_color=None,
        )

        hover = HoverTool(
            renderers=[rects],
            tooltips=[
                (self._x_label, "@x{0.3f}"),
                (self._y_label, "@y{0.3f}"),
                (self._observable, "@z{0.4e}"),
            ],
        )
        fig.add_tools(hover)

        color_bar = ColorBar(
            color_mapper=linear_mapper,
            title=self._surface.value_label or self._observable,
            location=(0, 0),
        )
        fig.add_layout(color_bar, "right")

        # -- Sabatier peak marker (if surface has enough data) --
        try:
            from hetkin.analysis.sabatier import find_sabatier_peak

            peak = find_sabatier_peak(self._surface)
            fig.scatter(
                [peak.x_ev],
                [peak.y_ev],
                marker="star",
                size=18,
                fill_color="gold",
                line_color="black",
                line_width=1.2,
                legend_label=f"Peak ({self._observable}={peak.log10_tof:.2f})",
            )
        except ValueError as exc:
            warnings.warn(
                f"Sabatier peak marker was skipped: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

        bokeh_pane = pn.pane.Bokeh(fig)

        # -- Controls --
        scale_toggle = pn.widgets.Toggle(name="Log scale", value=False)

        def _toggle_scale(event: Any) -> None:
            toggle_value: Any = scale_toggle.value
            if toggle_value is True:
                pos_vals = [v for v in finite_vals if v > 0]
                low = min(pos_vals) if pos_vals else 1e-14
                high = max(pos_vals) if pos_vals else 1.0
                if low == high:
                    high = low * 10.0
                new_mapper: Any = LogColorMapper(palette="Viridis256", low=low, high=high)
            else:
                new_mapper = LinearColorMapper(palette="Viridis256", low=vmin, high=vmax)
            glyph = cast(Any, rects.glyph)
            glyph.fill_color = {"field": "z", "transform": new_mapper}
            cast(Any, color_bar).color_mapper = new_mapper
            bokeh_pane.param.trigger("object")

        scale_toggle.param.watch(_toggle_scale, "value")

        # -- Click info display --
        click_info = pn.pane.Markdown("*Click a cell for details.*")

        controls = pn.Column(
            pn.pane.Markdown("### Volcano Explorer"),
            scale_toggle,
            click_info,
            sizing_mode="stretch_width",
        )
        layout = pn.Row(controls, bokeh_pane, sizing_mode="stretch_width")
        return layout

    def panel(self) -> Any:
        """Return the Panel layout."""
        if self._layout is None:
            self._layout = self._build()
        return self._layout

    def _repr_html_(self) -> str:
        """Jupyter auto-display."""
        pn = import_panel()
        from io import StringIO

        pn.extension()
        layout = self.panel()
        buf = StringIO()
        layout.save(buf)
        return buf.getvalue()


__all__ = ["VolcanoExplorer"]
