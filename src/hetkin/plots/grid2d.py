#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Structured 2D descriptor surface grids for volcano and panel plots.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class DescriptorSurface2D:
    """Rectangular 2D surface on an explicit coordinate grid.

    ``values`` is stored as ``(len(y_values), len(x_values))`` so it can be
    passed directly to ``pcolormesh`` / ``imshow`` style renderers.
    """

    x_values: tuple[float, ...]
    y_values: tuple[float, ...]
    values: np.ndarray
    x_label: str
    y_label: str
    value_label: str
    title: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x_values = tuple(float(value) for value in self.x_values)
        y_values = tuple(float(value) for value in self.y_values)
        value_array = np.asarray(self.values, dtype=float)
        if value_array.ndim != 2:
            raise ValueError("DescriptorSurface2D.values must be a 2D array")
        expected_shape = (len(y_values), len(x_values))
        if value_array.shape != expected_shape:
            raise ValueError(
                "DescriptorSurface2D.values shape "
                f"{value_array.shape!r} does not match expected {expected_shape!r}"
            )
        if not x_values or not y_values:
            raise ValueError("DescriptorSurface2D requires non-empty x_values and y_values")
        object.__setattr__(self, "x_values", x_values)
        object.__setattr__(self, "y_values", y_values)
        object.__setattr__(self, "values", value_array.copy())
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class DescriptorSurfaceMatrix2D:
    """Structured grid of descriptor surfaces (matrix of panels).

    Each cell is a :class:`DescriptorSurface2D` on the same coordinate axes.
    """

    row_labels: tuple[str, ...]
    column_labels: tuple[str, ...]
    surfaces: dict[tuple[str, str], DescriptorSurface2D]
    title: str | None = None
    value_label: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        row_labels = tuple(str(label).strip() for label in self.row_labels)
        column_labels = tuple(str(label).strip() for label in self.column_labels)
        if not row_labels:
            raise ValueError("DescriptorSurfaceMatrix2D.row_labels must be non-empty")
        if not column_labels:
            raise ValueError("DescriptorSurfaceMatrix2D.column_labels must be non-empty")
        if not all(row_labels):
            raise ValueError("DescriptorSurfaceMatrix2D.row_labels must not contain empty labels")
        if not all(column_labels):
            raise ValueError(
                "DescriptorSurfaceMatrix2D.column_labels must not contain empty labels"
            )

        normalized_surfaces: dict[tuple[str, str], DescriptorSurface2D] = {}
        expected_keys = {
            (row_label, column_label) for row_label in row_labels for column_label in column_labels
        }
        for key, surface in self.surfaces.items():
            if len(key) != 2:
                raise ValueError(
                    "DescriptorSurfaceMatrix2D surface keys must be (row_label, column_label)"
                )
            normalized_key = (str(key[0]).strip(), str(key[1]).strip())
            if normalized_key not in expected_keys:
                raise ValueError(f"unexpected matrix surface key {normalized_key!r}")
            normalized_surfaces[normalized_key] = surface

        missing = expected_keys.difference(normalized_surfaces)
        if missing:
            missing_label = ", ".join(f"{row}|{column}" for row, column in sorted(missing))
            raise ValueError(
                "DescriptorSurfaceMatrix2D requires a complete rectangular panel set; "
                f"missing {missing_label}"
            )

        reference_surface = next(iter(normalized_surfaces.values()))
        for surface in normalized_surfaces.values():
            if (
                surface.x_values != reference_surface.x_values
                or surface.y_values != reference_surface.y_values
            ):
                raise ValueError("all matrix surfaces must share the same descriptor grid")
            if (
                surface.x_label != reference_surface.x_label
                or surface.y_label != reference_surface.y_label
            ):
                raise ValueError("all matrix surfaces must share the same axis labels")

        object.__setattr__(self, "row_labels", row_labels)
        object.__setattr__(self, "column_labels", column_labels)
        object.__setattr__(self, "surfaces", normalized_surfaces)
        object.__setattr__(self, "metadata", dict(self.metadata))


__all__ = ["DescriptorSurface2D", "DescriptorSurfaceMatrix2D"]
