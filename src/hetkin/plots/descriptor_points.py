#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: DFT surface-point overlays for volcano and coverage maps.

Annotate a 2D descriptor map (volcano plot, coverage map, ...) with the
descriptor positions of real DFT-calculated surfaces (Pt(111), Rh(111),
...).  The points are overlayed on an existing axes, so they compose with
``plot_volcano``, ``plot_coverage_map``, ``plot_activity_volcano``, or any
other HetKin plot::

    from hetkin.plots.descriptor_points import (
        common_descriptor_points,
        plot_descriptor_points,
    )
    from hetkin.plots.sweep import plot_volcano

    ax = plot_volcano(result, species="CO2")
    plot_descriptor_points(ax, common_descriptor_points())
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.text

# ---------------------------------------------------------------------------
# Real DFT surfaces for the reference CO-oxidation example.
#
# Each value is the (O, CO) surface formation energy in eV on the (111)
# facet, taken from the reference table in
# ``.software/example_runs/catmap/2-creating_microkinetic_model/energies.txt``
# (O: Falsig et al., J. Catal. 2012; CO: Angew. Chem. Int. Ed. 47, 4835
# (2008)).  Co and Re are excluded: the table only lists their O entry.
# ---------------------------------------------------------------------------

_COMMON_DESCRIPTOR_POINTS: dict[str, tuple[float, float]] = {
    "Pt": (1.62, 1.70),
    "Rh": (0.55, 1.34),
    "Pd": (1.55, 1.55),
    "Cu": (1.07, 2.58),
    "Ag": (2.05, 2.99),
    "Au": (2.61, 3.04),
    "Ru": (-0.07, 1.30),
    "Ni": (0.35, 1.63),
}

# Points may be given as dict[label -> (x, y)] or as [(x, y, label), ...].
DescriptorPointCoords = tuple[float | None, float | None]
DescriptorPointDict = Mapping[str, DescriptorPointCoords | None]
DescriptorPointTuple = tuple[float | None, float | None, str]
DescriptorPoints = DescriptorPointDict | Sequence[DescriptorPointTuple]


def plot_descriptor_points(
    ax: matplotlib.axes.Axes,
    points: DescriptorPoints,
    *,
    marker: str = "o",
    color: str = "white",
    s: float = 60.0,
    edgecolors: str = "black",
    zorder: float = 15.0,
    annotate: bool = True,
    label_offset: tuple[float, float] = (5.0, 5.0),
    fontsize: float = 8.0,
    fontweight: str = "bold",
    scatter_kwargs: dict[str, Any] | None = None,
    annotate_kwargs: dict[str, Any] | None = None,
) -> list[matplotlib.text.Annotation]:
    """Overlay real DFT surface points onto an existing axes.

    For 2D descriptor maps: for every point a marker is placed at
    ``(x, y)`` and, unless ``annotate=False``, a label is attached next to
    it.  Points whose coordinates are ``None`` are silently skipped.

    Parameters
    ----------
    ax:
        Existing ``matplotlib.axes.Axes`` to draw into (e.g. the axes
        returned by ``plot_volcano`` or ``plot_coverage_map``).
    points:
        Either a mapping ``{label: (x, y)}`` (``descriptor_dict`` style)
        or a sequence of ``(x, y, label)`` tuples.  ``None`` coordinates
        are skipped.
    marker:
        Marker style for the surface points.  Default ``"o"``.
    color:
        Marker face color.  Default ``"white"`` for contrast on
        filled contour maps.
    s:
        Marker size (scatter ``s`` in points squared).
    edgecolors:
        Marker edge color.  Default ``"black"``.
    zorder:
        Z-order of the markers; labels are drawn one level above.
    annotate:
        Whether to annotate each point with its label.
    label_offset:
        ``(dx, dy)`` offset of the label from the point, in points.
    fontsize:
        Label font size.
    fontweight:
        Label font weight.
    scatter_kwargs:
        Extra keyword arguments merged into the ``ax.scatter`` call
        (overrides the explicit parameters above on conflict).
    annotate_kwargs:
        Extra keyword arguments merged into the ``ax.annotate`` call
        (overrides ``label_offset``/``fontsize``/``fontweight``/``zorder``).

    Returns
    -------
    list[matplotlib.text.Annotation]
        The annotation objects created (one per labelled point), in input
        order.  Empty when no points are labelled.

    Examples
    --------
    Overlay the reference CO-oxidation surfaces on a volcano plot::

        from hetkin.plots.descriptor_points import (
            common_descriptor_points,
            plot_descriptor_points,
        )
        from hetkin.plots.sweep import plot_volcano

        ax = plot_volcano(result, species="CO2")
        labels = plot_descriptor_points(ax, common_descriptor_points())
    """
    scatter_opts: dict[str, Any] = {
        "marker": marker,
        "s": s,
        "c": color,
        "edgecolors": edgecolors,
        "zorder": zorder,
    }
    if scatter_kwargs:
        scatter_opts.update(scatter_kwargs)

    ann_opts: dict[str, Any] = {
        "textcoords": "offset points",
        "xytext": label_offset,
        "fontsize": fontsize,
        "fontweight": fontweight,
        "zorder": zorder + 1,
    }
    if annotate_kwargs:
        ann_opts.update(annotate_kwargs)

    annotations: list[matplotlib.text.Annotation] = []
    for label, coords in _iter_points(points):
        if coords is None:
            continue
        x, y = coords
        if x is None or y is None:
            continue
        ax.scatter([x], [y], **scatter_opts)
        if annotate:
            annotations.append(ax.annotate(label, (x, y), **ann_opts))
    return annotations


# Alias: axes-first name that mirrors the ``add_*_to_axis`` naming used
# elsewhere in the codebase.
add_descriptor_points_to_axis = plot_descriptor_points


def _iter_points(
    points: DescriptorPoints,
) -> Sequence[tuple[str, DescriptorPointCoords | None]]:
    """Normalise both accepted point formats to ``(label, (x, y))`` items."""
    if isinstance(points, Mapping):
        return list(points.items())
    return [(label, (x, y)) for x, y, label in points]


def common_descriptor_points() -> dict[str, tuple[float, float]]:
    """Return real DFT descriptor points for the reference CO-oxidation surfaces.

    Each value is the ``(O, CO)`` surface formation energy in eV on the
    (111) facet for the corresponding metal, matching the descriptor table
    of the CatMAP tutorial model
    ``catmap/tutorials/2-creating_microkinetic_model/CO_oxidation.mkm``
    (Pt: (1.62, 1.70), Rh: (0.55, 1.34), Pd: (1.55, 1.55), ...).  Metals
    without both an O and a CO entry in the table (Co, Re) are excluded.

    Returns
    -------
    dict[str, tuple[float, float]]
        A fresh mapping ``{metal: (E_O, E_CO)}``; mutating it does not
        affect subsequent calls.
    """
    return dict(_COMMON_DESCRIPTOR_POINTS)
