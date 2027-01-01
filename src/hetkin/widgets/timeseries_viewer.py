#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Interactive coverage/rate time series viewer with zoom and species selection.

Renders time-dependent data as Bokeh line plots with box-zoom, pan,
wheel-zoom, and clickable legend entries to toggle individual series.
Supports an optional secondary y-axis for overlaying rates on coverages.
"""

from __future__ import annotations

# pyright: reportMissingImports=false
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from hetkin.widgets._compat import (
    import_bokeh_models,
    import_bokeh_plotting,
    import_panel,
    require_panel,
)

# Default line colours (colour-blind-friendly)
_DEFAULT_LINE_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


class TimeseriesViewer:
    """Interactive coverage/rate time series with zoom and species selection.

    Parameters
    ----------
    time:
        1-D array-like of time values (length ``N``).
    data:
        Dict mapping series label to 1-D array-like of values (length ``N``).
    labels:
        Optional ordered list of series labels to display (default: all keys).
    ylabel:
        Y-axis label (default ``"Coverage"``).
    secondary_data:
        Optional dict mapping label to 1-D array-like for a secondary y-axis.
    secondary_ylabel:
        Label for the secondary y-axis (default ``"Rate"``).
    """

    def __init__(
        self,
        time: Sequence[float] | np.ndarray,
        data: Mapping[str, Sequence[float] | np.ndarray],
        *,
        labels: Sequence[str] | None = None,
        ylabel: str = "Coverage",
        secondary_data: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        secondary_ylabel: str = "Rate",
    ) -> None:
        require_panel()
        self._time = np.asarray(time, dtype=float)
        self._data: dict[str, np.ndarray] = {
            str(k): np.asarray(v, dtype=float) for k, v in data.items()
        }
        self._labels = list(labels) if labels else list(self._data.keys())
        self._ylabel = ylabel
        self._secondary_data: dict[str, np.ndarray] | None = None
        if secondary_data:
            self._secondary_data = {
                str(k): np.asarray(v, dtype=float) for k, v in secondary_data.items()
            }
        self._secondary_ylabel = secondary_ylabel
        self._layout: Any | None = None

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self) -> Any:
        pn = import_panel()
        bk_figure = import_bokeh_plotting().figure
        bk_models = import_bokeh_models()
        ColumnDataSource = bk_models.ColumnDataSource
        LinearAxis = bk_models.LinearAxis
        Range1d = bk_models.Range1d

        pn.extension()

        t = self._time
        col_data: dict[str, Any] = {"t": t.tolist()}
        for label in self._labels:
            if label in self._data:
                col_data[label] = self._data[label].tolist()
        source = ColumnDataSource(data=col_data)

        fig = bk_figure(
            width=700,
            height=400,
            title="Time Series",
            x_axis_label="Time (s)",
            y_axis_label=self._ylabel,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        for i, label in enumerate(self._labels):
            if label not in self._data:
                continue
            color = _DEFAULT_LINE_COLORS[i % len(_DEFAULT_LINE_COLORS)]
            fig.line(
                "t",
                label,
                source=source,
                line_width=2,
                color=color,
                legend_label=label,
            )

        # Optional secondary y-axis
        if self._secondary_data:
            sec_labels = list(self._secondary_data.keys())
            all_sec = np.concatenate([self._secondary_data[k] for k in sec_labels])
            finite_sec = all_sec[np.isfinite(all_sec)]
            if finite_sec.size > 0:
                sec_min = float(finite_sec.min())
                sec_max = float(finite_sec.max())
                if sec_min == sec_max:
                    sec_max = sec_min + 1.0
            else:
                sec_min, sec_max = 0.0, 1.0

            cast(Any, fig).extra_y_ranges = {"secondary": Range1d(start=sec_min, end=sec_max)}
            fig.add_layout(
                LinearAxis(
                    y_range_name="secondary",
                    axis_label=self._secondary_ylabel,
                ),
                "right",
            )
            sec_source_data: dict[str, Any] = {"t": t.tolist()}
            for label in sec_labels:
                sec_source_data[label] = self._secondary_data[label].tolist()
            sec_source = ColumnDataSource(data=sec_source_data)

            for i, label in enumerate(sec_labels):
                color = _DEFAULT_LINE_COLORS[(len(self._labels) + i) % len(_DEFAULT_LINE_COLORS)]
                fig.line(
                    "t",
                    label,
                    source=sec_source,
                    line_width=2,
                    line_dash="dashed",
                    color=color,
                    legend_label=label,
                    y_range_name="secondary",
                )

        # Legend click policy: hide series
        fig.legend.click_policy = "hide"
        fig.legend.location = "top_right"
        fig.legend.label_text_font_size = "8pt"

        bokeh_pane = pn.pane.Bokeh(fig)

        controls = pn.Column(
            pn.pane.Markdown("### Time Series Viewer"),
            pn.pane.Markdown("Click legend entries to show/hide series."),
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


__all__ = ["TimeseriesViewer"]
