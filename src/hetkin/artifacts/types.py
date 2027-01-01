#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Artifact-layer plotting contracts.

These types live strictly above execution and canonical outputs:

- execution computes solver results
- output adapters project them into canonical payloads
- artifact writers consume canonical payloads or benchmark surfaces

They exist to make the figure surface explicit and stable without pushing
plotting concerns back into ``run()`` or ``io.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from hetkin.plots.grid2d import DescriptorSurface2D


class DescriptorFigureFamily(str, Enum):
    """High-level figure families for descriptor-surface artifacts.

    This taxonomy is broader than the currently implemented artifact writers.
    It distinguishes vector/map-style surfaces from analyses whose payloads are
    not yet fully represented (scaling, mechanism diagrams).
    """

    VECTOR_MAP = "vector_map"
    MATRIX_MAP = "matrix_map"
    SCALING_ANALYSIS = "scaling_analysis"
    MECHANISM_ANALYSIS = "mechanism_analysis"


class FigureKind(str, Enum):
    """Stable figure-kind labels emitted by artifact writers."""

    STEADY_STATE_COVERAGES = "steady_state_coverages"
    STEADY_STATE_NET_RATES = "steady_state_net_rates"
    STEADY_STATE_CONVERGENCE = "steady_state_convergence"
    STEADY_STATE_TURNOVER_FREQUENCIES = "steady_state_turnover_frequencies"
    STEADY_STATE_PRODUCT_SELECTIVITY = "steady_state_product_selectivity"
    TRANSIENT_SURFACE_COVERAGES = "transient_surface_coverages"
    TRANSIENT_NET_RATES = "transient_net_rates"
    POLARIZATION_IV_CURVE = "polarization_iv_curve"
    POLARIZATION_COVERAGES = "polarization_coverages"
    REACTOR_SURFACE_COVERAGES = "reactor_surface_coverages"
    REACTOR_GAS_MOLE_FRACTIONS = "reactor_gas_mole_fractions"
    REACTOR_MOLAR_FLOWS = "reactor_molar_flows"
    REACTOR_MOLAR_AMOUNTS = "reactor_molar_amounts"
    REACTOR_GAS_TEMPERATURE = "reactor_gas_temperature"
    REACTOR_MASS_TRANSFER_PROFILE = "reactor_mass_transfer_profile"
    WASHCOAT_EFFECTIVENESS = "washcoat_effectiveness"
    LATTICE_TRAJECTORY_COVERAGES = "lattice_trajectory_coverages"
    LATTICE_TRAJECTORY_TIME_COVERAGES = "lattice_trajectory_time_coverages"
    LATTICE_EVENT_COUNTS = "lattice_event_counts"
    LATTICE_STEADY_STATE_SUMMARY = "lattice_steady_state_summary"
    LATTICE_STEADY_STATE_TOFS = "lattice_steady_state_tofs"
    SURFACE_HEATMAP = "surface_heatmap"
    SURFACE_CONTOUR = "surface_contour"
    SURFACE_PRETTY_HEATMAP = "surface_pretty_heatmap"
    SURFACE_PANEL_HEATMAP = "surface_panel_heatmap"
    SURFACE_PANEL_PRETTY_HEATMAP = "surface_panel_pretty_heatmap"
    SURFACE_MATRIX_HEATMAP = "surface_matrix_heatmap"
    SURFACE_MATRIX_PRETTY_HEATMAP = "surface_matrix_pretty_heatmap"
    PARITY = "parity"
    RESIDUALS = "residuals"
    SOLVER_CONVERGENCE = "solver_convergence"
    BALANCE_PARITY = "balance_parity"
    UNCERTAINTY = "uncertainty"
    SPATIAL_ACTIVITY = "spatial_activity"


class DataArtifactKind(str, Enum):
    """Stable raw-data export labels emitted by artifact writers."""

    SURFACE_DATA_CSV = "surface_data_csv"
    SURFACE_PANEL_DATA_CSV = "surface_panel_data_csv"
    SURFACE_MATRIX_DATA_CSV = "surface_matrix_data_csv"
    REACTOR_PROFILE_DATA_CSV = "reactor_profile_data_csv"


class SurfaceScale(str, Enum):
    """Display-space transform for 2D descriptor surfaces."""

    LINEAR = "linear"
    LOG10 = "log10"


SurfaceFigureKind = Literal[
    FigureKind.SURFACE_HEATMAP,
    FigureKind.SURFACE_CONTOUR,
    FigureKind.SURFACE_PRETTY_HEATMAP,
    FigureKind.SURFACE_PANEL_HEATMAP,
    FigureKind.SURFACE_PANEL_PRETTY_HEATMAP,
    FigureKind.SURFACE_MATRIX_HEATMAP,
    FigureKind.SURFACE_MATRIX_PRETTY_HEATMAP,
]


@dataclass(frozen=True, slots=True)
class SurfaceFigureSpec:
    """Rendering contract for one surface or a panel of surfaces.

    Notes
    -----
    - ``threshold`` is interpreted in raw value space before any optional
      ``log10`` transform.
    - ``vmin``/``vmax`` apply in display space after optional transform.
    - panel kinds are only valid with ``write_surface_panel_figures(...)``.
    """

    kind: FigureKind = FigureKind.SURFACE_HEATMAP
    scale: SurfaceScale = SurfaceScale.LINEAR
    threshold: float | None = None
    vmin: float | None = None
    vmax: float | None = None
    contour_levels: int = 9
    panel_columns: int = 2
    show_points: bool = False
    shared_colorbar: bool = False
    symmetric_limits: bool = False
    compact_panel_layout: bool = True
    cmap: str | None = None
    interpolation: str = "nearest"
    bad_color: str = "#f2f2f2"
    show_contour_labels: bool = False
    title: str | None = None
    colorbar_label: str | None = None

    def __post_init__(self) -> None:
        threshold = None if self.threshold is None else float(self.threshold)
        if threshold is not None and threshold <= 0.0:
            raise ValueError("SurfaceFigureSpec.threshold must be > 0 when provided")
        if int(self.contour_levels) < 2:
            raise ValueError("SurfaceFigureSpec.contour_levels must be >= 2")
        if int(self.panel_columns) <= 0:
            raise ValueError("SurfaceFigureSpec.panel_columns must be > 0")
        if self.vmin is not None and self.vmax is not None and float(self.vmin) >= float(self.vmax):
            raise ValueError("SurfaceFigureSpec.vmin must be < vmax")
        if self.interpolation not in {"nearest", "bilinear", "bicubic"}:
            raise ValueError(
                "SurfaceFigureSpec.interpolation must be nearest, bilinear, or bicubic"
            )
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "contour_levels", int(self.contour_levels))
        object.__setattr__(self, "panel_columns", int(self.panel_columns))
        if self.vmin is not None:
            object.__setattr__(self, "vmin", float(self.vmin))
        if self.vmax is not None:
            object.__setattr__(self, "vmax", float(self.vmax))


@dataclass(frozen=True, slots=True)
class SurfacePanel:
    """One named surface inside a multi-panel descriptor figure."""

    label: str
    surface: DescriptorSurface2D

    def __post_init__(self) -> None:
        label = str(self.label).strip()
        if not label:
            raise ValueError("SurfacePanel.label must be non-empty")
        object.__setattr__(self, "label", label)


@dataclass(frozen=True, slots=True)
class SurfaceAnnotation:
    """Optional reference annotation drawn on top of a surface plot.

    This is intentionally artifact-layer only. It exists so descriptor figures can
    carry labeled anchor points without baking domain-specific labels into the
    writer implementation.
    """

    label: str
    x: float
    y: float
    color: str = "#111111"
    marker: str = "o"
    marker_size: float = 28.0
    marker_edge_color: str = "#111111"
    marker_edge_width: float = 0.45
    text_dx: float = 0.02
    text_dy: float = 0.02
    font_size: float = 9.5
    text_outline_color: str = "#ffffff"
    text_outline_width: float = 2.25

    def __post_init__(self) -> None:
        label = str(self.label).strip()
        if not label:
            raise ValueError("SurfaceAnnotation.label must be non-empty")
        if float(self.marker_size) <= 0.0:
            raise ValueError("SurfaceAnnotation.marker_size must be > 0")
        if float(self.marker_edge_width) < 0.0:
            raise ValueError("SurfaceAnnotation.marker_edge_width must be >= 0")
        if float(self.font_size) <= 0.0:
            raise ValueError("SurfaceAnnotation.font_size must be > 0")
        if float(self.text_outline_width) < 0.0:
            raise ValueError("SurfaceAnnotation.text_outline_width must be >= 0")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))
        object.__setattr__(self, "marker_size", float(self.marker_size))
        object.__setattr__(self, "marker_edge_width", float(self.marker_edge_width))
        object.__setattr__(self, "text_dx", float(self.text_dx))
        object.__setattr__(self, "text_dy", float(self.text_dy))
        object.__setattr__(self, "font_size", float(self.font_size))
        object.__setattr__(self, "text_outline_width", float(self.text_outline_width))

    def swap_axes(self) -> SurfaceAnnotation:
        """Return a copy whose coordinates and text offsets swap x/y axes.

        Use when the displayed axis order differs from the raw coordinate order
        of the underlying grid.
        """

        return SurfaceAnnotation(
            label=self.label,
            x=self.y,
            y=self.x,
            color=self.color,
            marker=self.marker,
            marker_size=self.marker_size,
            marker_edge_color=self.marker_edge_color,
            marker_edge_width=self.marker_edge_width,
            text_dx=self.text_dy,
            text_dy=self.text_dx,
            font_size=self.font_size,
            text_outline_color=self.text_outline_color,
            text_outline_width=self.text_outline_width,
        )


__all__ = [
    "DescriptorFigureFamily",
    "DataArtifactKind",
    "FigureKind",
    "SurfaceAnnotation",
    "SurfaceFigureKind",
    "SurfaceFigureSpec",
    "SurfacePanel",
    "SurfaceScale",
]
