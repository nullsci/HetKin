#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Sabatier analysis for volcano-plot peak detection and limiting-regime identification.

Implements the Sabatier principle analysis on 2D descriptor-space TOF surfaces:
find the activity optimum (peak), trace ridgelines outward to identify the
thermodynamic and kinetic limiting legs, and compute selectivity surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hetkin.plots.grid2d import DescriptorSurface2D

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SabatierPeak:
    """Location of the Sabatier optimum on the volcano."""

    x_ev: float
    y_ev: float
    log10_tof: float
    species: str
    grid_ix: int
    grid_iy: int


@dataclass(frozen=True, slots=True)
class SabatierLeg:
    """One limiting leg of the Sabatier boundary (e.g. 'too strong' or 'too weak')."""

    label: str
    limiting_step: str
    descriptor_line: np.ndarray  # (N, 2) array of (x, y) points
    log10_tof_line: np.ndarray  # (N,) TOF along the line


@dataclass(frozen=True, slots=True)
class SabatierAnalysis:
    """Complete Sabatier analysis for one product species."""

    peak: SabatierPeak
    legs: tuple[SabatierLeg, ...]
    species: str


@dataclass(frozen=True, slots=True)
class VolcanoAnnotation:
    """A reference material marker for volcano plots."""

    label: str
    x_ev: float
    y_ev: float


SurfaceAnnotation = VolcanoAnnotation


# ---------------------------------------------------------------------------
# Core analysis functions
# ---------------------------------------------------------------------------


def find_sabatier_peak(
    tof_surface: DescriptorSurface2D,
    *,
    species: str = "",
) -> SabatierPeak:
    """Find the grid point with maximum TOF (the Sabatier optimum).

    Parameters
    ----------
    tof_surface:
        A ``DescriptorSurface2D`` whose ``values`` are log10(TOF) or raw TOF.
        The maximum finite value is selected.
    species:
        Optional product species label attached to the peak.

    Returns
    -------
    SabatierPeak
    """
    values = np.asarray(tof_surface.values, dtype=float)
    # Mask non-finite values so they cannot be selected as the peak
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        raise ValueError("TOF surface contains no finite values; cannot locate Sabatier peak")

    masked = np.where(finite_mask, values, -np.inf)
    flat_idx = int(np.argmax(masked))
    iy, ix = np.unravel_index(flat_idx, values.shape)

    return SabatierPeak(
        x_ev=float(tof_surface.x_values[ix]),
        y_ev=float(tof_surface.y_values[iy]),
        log10_tof=float(values[iy, ix]),
        species=species,
        grid_ix=int(ix),
        grid_iy=int(iy),
    )


def _trace_ridge(
    values: np.ndarray,
    x_values: tuple[float, ...],
    y_values: tuple[float, ...],
    start_ix: int,
    start_iy: int,
    direction: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk along the ridge from the peak in one direction (along x-axis).

    At each x step, pick the y index that maximises the TOF value (ridgeline).

    Parameters
    ----------
    values:
        (ny, nx) TOF surface.
    x_values, y_values:
        Coordinate arrays.
    start_ix, start_iy:
        Starting grid indices (peak location).
    direction:
        +1 for increasing x, -1 for decreasing x.

    Returns
    -------
    descriptor_line:
        (N, 2) array of (x, y) coordinates along the ridge.
    tof_line:
        (N,) array of TOF values along the ridge.
    """
    ny, nx = values.shape
    points: list[tuple[float, float]] = []
    tofs: list[float] = []

    ix = start_ix

    while 0 <= ix < nx:
        # At this x column, find the y index with maximum TOF
        col = values[:, ix].copy()
        finite_col = np.isfinite(col)
        if finite_col.any():
            best_iy = int(np.argmax(np.where(finite_col, col, -np.inf)))
            points.append((float(x_values[ix]), float(y_values[best_iy])))
            tofs.append(float(col[best_iy]))
        else:
            # No finite data in this column; stop tracing
            break
        ix += direction

    if not points:
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float)
    return np.array(points, dtype=float), np.array(tofs, dtype=float)


def compute_sabatier_legs(
    tof_surface: DescriptorSurface2D,
    peak: SabatierPeak,
) -> tuple[SabatierLeg, ...]:
    """Trace the ridgelines from the peak in each direction.

    Two legs are produced:
    - "too-weak-binding" (increasing x from the peak)
    - "too-strong-binding" (decreasing x from the peak)

    Each leg follows the ridge (maximum TOF along the y dimension) outward
    from the peak, representing a limiting regime of the Sabatier volcano.

    Parameters
    ----------
    tof_surface:
        2D TOF surface (values shape ``(ny, nx)``).
    peak:
        The Sabatier peak previously found via :func:`find_sabatier_peak`.

    Returns
    -------
    tuple[SabatierLeg, ...]
    """
    values = np.asarray(tof_surface.values, dtype=float)
    x_vals = tof_surface.x_values
    y_vals = tof_surface.y_values

    legs: list[SabatierLeg] = []

    # Right leg: increasing x (too-weak-binding)
    if peak.grid_ix < len(x_vals) - 1:
        pts, tofs = _trace_ridge(
            values,
            x_vals,
            y_vals,
            start_ix=peak.grid_ix + 1,
            start_iy=peak.grid_iy,
            direction=+1,
        )
        if pts.size > 0:
            legs.append(
                SabatierLeg(
                    label="too-weak-binding",
                    limiting_step="binding too weak",
                    descriptor_line=pts,
                    log10_tof_line=tofs,
                )
            )

    # Left leg: decreasing x (too-strong-binding)
    if peak.grid_ix > 0:
        pts, tofs = _trace_ridge(
            values,
            x_vals,
            y_vals,
            start_ix=peak.grid_ix - 1,
            start_iy=peak.grid_iy,
            direction=-1,
        )
        if pts.size > 0:
            # Reverse so the leg goes outward from the peak
            legs.append(
                SabatierLeg(
                    label="too-strong-binding",
                    limiting_step="binding too strong",
                    descriptor_line=pts[::-1],
                    log10_tof_line=tofs[::-1],
                )
            )

    return tuple(legs)


def compute_selectivity_surface(
    tof_surface_a: DescriptorSurface2D,
    tof_surface_b: DescriptorSurface2D,
) -> DescriptorSurface2D:
    """Compute selectivity = TOF_a / (TOF_a + TOF_b) over the descriptor grid.

    Parameters
    ----------
    tof_surface_a:
        TOF surface for product A (raw, not log10).
    tof_surface_b:
        TOF surface for product B (raw, not log10).

    Returns
    -------
    DescriptorSurface2D
        Surface whose values are the selectivity to product A, in [0, 1].
    """
    if tof_surface_a.x_values != tof_surface_b.x_values:
        raise ValueError("TOF surfaces must share the same x_values grid")
    if tof_surface_a.y_values != tof_surface_b.y_values:
        raise ValueError("TOF surfaces must share the same y_values grid")

    a = np.asarray(tof_surface_a.values, dtype=float)
    b = np.asarray(tof_surface_b.values, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        total = a + b
        selectivity = np.where(total > 0.0, a / total, np.nan)

    return DescriptorSurface2D(
        x_values=tof_surface_a.x_values,
        y_values=tof_surface_a.y_values,
        values=selectivity,
        x_label=tof_surface_a.x_label,
        y_label=tof_surface_a.y_label,
        value_label="Selectivity",
        title=f"Selectivity: {tof_surface_a.value_label} vs {tof_surface_b.value_label}",
    )


def sabatier_analysis(
    tof_surface: DescriptorSurface2D,
    *,
    species: str = "",
) -> SabatierAnalysis:
    """Run complete Sabatier analysis: peak + legs.

    Parameters
    ----------
    tof_surface:
        2D TOF surface (values shape ``(ny, nx)``).
    species:
        Optional product species label.

    Returns
    -------
    SabatierAnalysis
    """
    peak = find_sabatier_peak(tof_surface, species=species)
    legs = compute_sabatier_legs(tof_surface, peak)
    return SabatierAnalysis(peak=peak, legs=legs, species=species)


__all__ = [
    "SabatierAnalysis",
    "SabatierLeg",
    "SabatierPeak",
    "SurfaceAnnotation",
    "VolcanoAnnotation",
    "compute_sabatier_legs",
    "compute_selectivity_surface",
    "find_sabatier_peak",
    "sabatier_analysis",
]
