#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Raw-grid benchmark data export helpers.

These writers sit alongside figure writers and deliberately stay one-way:

- benchmark/reference surfaces already exist
- artifact exports serialize those surfaces into stable raw data files
- execution and compile do not consume these CSV files back

The purpose is to make grid fidelity explicit for benchmark/report workflows,
especially when publication-style figures intentionally smooth or stylize the
same underlying surface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from pathlib import Path
import re

from hetkin.execution import OutputArtifactRef
from hetkin.plots.grid2d import DescriptorSurface2D, DescriptorSurfaceMatrix2D
from hetkin.schema import ReactorProfileResult

from .types import DataArtifactKind, SurfacePanel


def write_surface_data(
    surface: DescriptorSurface2D,
    output_dir: str | Path,
    *,
    stem: str = "surface",
) -> tuple[OutputArtifactRef, ...]:
    """Export one rectangular surface as long-form raw samples."""

    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, surface.title or "surface")
    output_path = resolved_dir / f"{resolved_stem}_surface_data.csv"

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("x", "y", "value"))
        for y_index, y_value in enumerate(surface.y_values):
            for x_index, x_value in enumerate(surface.x_values):
                writer.writerow((x_value, y_value, float(surface.values[y_index, x_index])))

    return (
        OutputArtifactRef(
            kind=DataArtifactKind.SURFACE_DATA_CSV.value,
            path=str(output_path),
            format="csv",
            description="Raw rectangular descriptor-grid samples.",
        ),
    )


def write_surface_panel_data(
    surfaces: Mapping[str, DescriptorSurface2D] | Sequence[SurfacePanel],
    output_dir: str | Path,
    *,
    stem: str = "surface_panel",
) -> tuple[OutputArtifactRef, ...]:
    """Export a named surface-panel collection as long-form raw samples."""

    panels = _normalize_panels(surfaces)
    if not panels:
        raise ValueError("write_surface_panel_data requires at least one panel")

    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, "surface_panel")
    output_path = resolved_dir / f"{resolved_stem}_surface_panel_data.csv"

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("panel", "x", "y", "value"))
        for panel in panels:
            for y_index, y_value in enumerate(panel.surface.y_values):
                for x_index, x_value in enumerate(panel.surface.x_values):
                    writer.writerow(
                        (
                            panel.label,
                            x_value,
                            y_value,
                            float(panel.surface.values[y_index, x_index]),
                        )
                    )

    return (
        OutputArtifactRef(
            kind=DataArtifactKind.SURFACE_PANEL_DATA_CSV.value,
            path=str(output_path),
            format="csv",
            description="Raw samples for a named multi-panel descriptor map.",
        ),
    )


def write_surface_matrix_data(
    matrix: DescriptorSurfaceMatrix2D,
    output_dir: str | Path,
    *,
    stem: str = "surface_matrix",
) -> tuple[OutputArtifactRef, ...]:
    """Export a structured matrix of surfaces as long-form raw samples."""

    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, matrix.title or "surface_matrix")
    output_path = resolved_dir / f"{resolved_stem}_surface_matrix_data.csv"

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row_label", "column_label", "x", "y", "value"))
        for row_label in matrix.row_labels:
            for column_label in matrix.column_labels:
                surface = matrix.surfaces[(row_label, column_label)]
                for y_index, y_value in enumerate(surface.y_values):
                    for x_index, x_value in enumerate(surface.x_values):
                        writer.writerow(
                            (
                                row_label,
                                column_label,
                                x_value,
                                y_value,
                                float(surface.values[y_index, x_index]),
                            )
                        )

    return (
        OutputArtifactRef(
            kind=DataArtifactKind.SURFACE_MATRIX_DATA_CSV.value,
            path=str(output_path),
            format="csv",
            description="Raw samples for a labelled matrix of descriptor surfaces.",
        ),
    )


def write_reactor_profile_data(
    profile: ReactorProfileResult,
    output_dir: str | Path,
    *,
    stem: str = "reactor_profile",
) -> tuple[OutputArtifactRef, ...]:
    """Export one canonical reactor profile as a wide CSV table."""

    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, profile.metadata.problem_name)
    output_path = resolved_dir / f"{resolved_stem}_reactor_profile_data.csv"
    coverage_columns = tuple(profile.surface_coverages)
    gas_columns = tuple(profile.gas_mole_fractions)
    amount_columns = tuple(profile.molar_amounts)
    flow_columns = tuple(profile.molar_flows)
    temp_header = ("gas_temperature_K",) if profile.gas_temperatures_k is not None else ()

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (profile.coordinate_name,)
            + tuple(f"surface_coverages.{name}" for name in coverage_columns)
            + tuple(f"gas_mole_fractions.{name}" for name in gas_columns)
            + tuple(f"molar_amounts.{name}" for name in amount_columns)
            + tuple(f"molar_flows.{name}" for name in flow_columns)
            + temp_header
        )
        for index, coordinate in enumerate(profile.coordinate_values):
            row: list[float] = [coordinate]
            row.extend(profile.surface_coverages[name][index] for name in coverage_columns)
            row.extend(profile.gas_mole_fractions[name][index] for name in gas_columns)
            row.extend(profile.molar_amounts[name][index] for name in amount_columns)
            row.extend(profile.molar_flows[name][index] for name in flow_columns)
            if profile.gas_temperatures_k is not None:
                row.append(profile.gas_temperatures_k[index])
            writer.writerow(row)

    return (
        OutputArtifactRef(
            kind=DataArtifactKind.REACTOR_PROFILE_DATA_CSV.value,
            path=str(output_path),
            format="csv",
            description="Wide reactor-profile coordinate, coverage, and gas composition table.",
        ),
    )


def _normalize_panels(
    surfaces: Mapping[str, DescriptorSurface2D] | Sequence[SurfacePanel],
) -> tuple[SurfacePanel, ...]:
    if isinstance(surfaces, Mapping):
        return tuple(
            SurfacePanel(label=label, surface=surface) for label, surface in surfaces.items()
        )
    return tuple(surfaces)


def _resolve_stem(stem: str | None, fallback: str) -> str:
    value = fallback if stem is None else stem
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("_")
    return normalized or "artifact"


__all__ = [
    "write_reactor_profile_data",
    "write_surface_data",
    "write_surface_matrix_data",
    "write_surface_panel_data",
]
