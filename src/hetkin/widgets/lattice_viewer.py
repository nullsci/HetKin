#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Interactive KMC lattice snapshot viewer with playback controls.

Renders lattice configurations as a Bokeh patch grid with a Panel slider for
frame selection, play/pause button, speed control, and species-filter checkboxes.
"""

from __future__ import annotations

# pyright: reportMissingImports=false
from collections.abc import Sequence
from typing import Any

import numpy as np

from hetkin.widgets._compat import (
    import_bokeh_models,
    import_bokeh_plotting,
    import_panel,
    require_panel,
)

# ---------------------------------------------------------------------------
# Default colour palette (colour-blind-friendly, up to 10 species)
# ---------------------------------------------------------------------------
_DEFAULT_COLORS: tuple[str, ...] = (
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


class LatticeViewer:
    """Interactive KMC lattice snapshot viewer with playback controls.

    Parameters
    ----------
    snapshots:
        Sequence of 2-D integer arrays (``shape (ny, nx)``).  Each value
        is a species index (0 = vacant).  One array per time frame.
    species_names:
        Optional mapping from species index to human-readable name.
        Index ``0`` defaults to ``"vacant"`` if not provided.
    species_colors:
        Optional mapping from species index to hex colour string.
    """

    def __init__(
        self,
        snapshots: Sequence[np.ndarray],
        *,
        species_names: dict[int, str] | None = None,
        species_colors: dict[int, str] | None = None,
    ) -> None:
        require_panel()
        if not snapshots:
            raise ValueError("snapshots must be a non-empty sequence of 2-D arrays")
        self._snapshots = [np.asarray(s, dtype=int) for s in snapshots]
        for i, s in enumerate(self._snapshots):
            if s.ndim != 2:
                raise ValueError(f"snapshot {i} must be 2-D, got ndim={s.ndim}")

        # Discover all unique species across frames
        all_species: set[int] = set()
        for s in self._snapshots:
            all_species.update(int(v) for v in np.unique(s))
        self._species_indices = sorted(all_species)

        # Species metadata
        self._species_names: dict[int, str] = species_names or {}
        self._species_names.setdefault(0, "vacant")
        for idx in self._species_indices:
            self._species_names.setdefault(idx, f"species_{idx}")

        self._species_colors: dict[int, str] = species_colors or {}
        for i, idx in enumerate(self._species_indices):
            self._species_colors.setdefault(idx, _DEFAULT_COLORS[i % len(_DEFAULT_COLORS)])

        self._layout: Any | None = None

    # ------------------------------------------------------------------
    # Build the Panel layout (lazy)
    # ------------------------------------------------------------------

    def _build(self) -> Any:
        pn = import_panel()
        bk_figure = import_bokeh_plotting().figure
        bk_models = import_bokeh_models()
        ColumnDataSource = bk_models.ColumnDataSource
        ColorBar = bk_models.ColorBar
        LinearColorMapper = bk_models.LinearColorMapper
        FixedTicker = bk_models.FixedTicker

        pn.extension()

        n_frames = len(self._snapshots)
        ny, nx = self._snapshots[0].shape

        # Map species to float for colour mapping
        species_to_float = {idx: float(i) for i, idx in enumerate(self._species_indices)}
        n_species = len(self._species_indices)

        palette = [self._species_colors[idx] for idx in self._species_indices]

        mapper = LinearColorMapper(
            palette=palette,
            low=-0.5,
            high=n_species - 0.5,
        )

        # Initial frame data
        def _frame_data(frame_idx: int) -> dict[str, list[float]]:
            snap = self._snapshots[frame_idx]
            xs: list[float] = []
            ys: list[float] = []
            vals: list[float] = []
            for iy in range(ny):
                for ix in range(nx):
                    xs.append(float(ix))
                    ys.append(float(iy))
                    vals.append(species_to_float.get(int(snap[iy, ix]), 0.0))
            return {"x": xs, "y": ys, "val": vals}

        source = ColumnDataSource(data=_frame_data(0))

        fig = bk_figure(
            width=max(400, nx * 18),
            height=max(400, ny * 18),
            title="Lattice snapshot (frame 0)",
            x_range=(-0.5, nx - 0.5),
            y_range=(-0.5, ny - 0.5),
            tools="pan,wheel_zoom,reset,save",
            match_aspect=True,
        )
        fig.rect(
            x="x",
            y="y",
            width=1,
            height=1,
            source=source,
            fill_color={"field": "val", "transform": mapper},
            line_color=None,
        )

        # Colour bar as legend
        color_bar = ColorBar(
            color_mapper=mapper,
            ticker=FixedTicker(ticks=list(range(n_species))),
            title="Species",
            location=(0, 0),
        )
        fig.add_layout(color_bar, "right")

        # Widgets
        frame_slider = pn.widgets.IntSlider(
            name="Frame", start=0, end=max(0, n_frames - 1), step=1, value=0
        )
        play_button = pn.widgets.Toggle(name="Play", value=False, button_type="primary")
        speed_slider = pn.widgets.FloatSlider(
            name="Speed (fps)", start=1.0, end=30.0, step=1.0, value=5.0
        )

        # Species filter checkboxes
        species_labels = [self._species_names[idx] for idx in self._species_indices]
        species_filter = pn.widgets.CheckBoxGroup(
            name="Show species",
            value=species_labels,
            options=species_labels,
        )

        bokeh_pane = pn.pane.Bokeh(fig)

        # Callback: update frame
        def _update_frame(event: Any) -> None:
            idx = int(frame_slider.value)
            new_data = _frame_data(idx)

            # Apply species filter
            visible = set(species_filter.value)
            name_to_idx = {self._species_names[si]: si for si in self._species_indices}
            hidden_species = {
                species_to_float[name_to_idx[name]]
                for name in species_labels
                if name not in visible
            }
            if hidden_species:
                new_data["val"] = [
                    float("nan") if v in hidden_species else v for v in new_data["val"]
                ]

            source.data = new_data
            fig.title.text = f"Lattice snapshot (frame {idx})"
            bokeh_pane.param.trigger("object")

        frame_slider.param.watch(_update_frame, "value")
        species_filter.param.watch(_update_frame, "value")

        # Periodic callback for playback
        periodic_cb: dict[str, Any] = {"handle": None}

        def _advance() -> None:
            val = frame_slider.value
            if val < frame_slider.end:
                frame_slider.value = val + 1
            else:
                frame_slider.value = 0

        def _stop_playback() -> None:
            handle = periodic_cb.get("handle")
            if handle is not None:
                handle.stop()
                periodic_cb["handle"] = None

        def _start_playback() -> None:
            _stop_playback()
            period = max(30, int(1000.0 / max(speed_slider.value, 0.1)))
            periodic_cb["handle"] = pn.state.add_periodic_callback(_advance, period=period)

        def _toggle_play(event: Any) -> None:
            del event
            if play_button.value:
                _start_playback()
            else:
                _stop_playback()

        def _update_speed(event: Any) -> None:
            del event
            if play_button.value:
                _start_playback()

        play_button.param.watch(_toggle_play, "value")
        speed_slider.param.watch(_update_speed, "value")

        controls = pn.Column(
            pn.pane.Markdown("### Lattice Viewer"),
            frame_slider,
            pn.Row(play_button, speed_slider),
            species_filter,
            sizing_mode="stretch_width",
        )
        layout = pn.Row(controls, bokeh_pane, sizing_mode="stretch_width")
        return layout

    def panel(self) -> Any:
        """Return the Panel layout for embedding or serving."""
        if self._layout is None:
            self._layout = self._build()
        return self._layout

    def _repr_html_(self) -> str:
        """Jupyter auto-display via ``_repr_html_``."""
        pn = import_panel()

        pn.extension()
        layout = self.panel()

        from io import StringIO

        buf = StringIO()
        layout.save(buf)
        return buf.getvalue()


__all__ = ["LatticeViewer"]
