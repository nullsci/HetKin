#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: CatMAP-style scaling-relation plots: one subplot per adsorbate
(diagonal fit line, per-surface data points, residual bars) plus a combined
residual-error histogram.

Mirrors ``catmap.analyze.scaling.ScalingAnalysis`` / ``ScalingPlot``:

- The x-axis of every panel is the descriptor-projected value
  ``E_pred = intercept + Σ c_d × E_descriptor`` reconstructed from
  ``LinearScalingResult.coefficients``, so the reconstructed scaling
  relation is the diagonal ``y = x``.
- Per-surface markers are drawn at ``(E_pred, E_actual)`` and residual bars
  show ``E_actual - E_pred``.
- An optional extra panel histograms the residuals across all adsorbates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib
from hetkin.plots.style import configure_matplotlib
from hetkin.scaling.linear import LinearScalingResult

from ._save import save_figure

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure


def _mpl() -> Any:
    return require_matplotlib(feature="scaling relation plots")


FloatArray: TypeAlias = np.ndarray

#: Per-surface marker colors (cycled when more surfaces than palette entries).
SURFACE_PALETTE: tuple[str, ...] = (
    "#2c7fb8",
    "#d7191c",
    "#1a9641",
    "#984ea3",
    "#f4a582",
    "#253494",
    "#e08214",
    "#878787",
)

#: A species entry in ``results``: fitted result or raw ``(coefficients, intercept)``.
ResultEntry: TypeAlias = LinearScalingResult | tuple[Mapping[str, float], float]

#: A species entry in ``data``: ``(descriptor_values, energies)`` where
#: ``descriptor_values`` maps descriptor name → per-material values, or a flat
#: per-material array of pre-projected x values.
DataEntry: TypeAlias = tuple[Mapping[str, Sequence[float]] | Sequence[float], Sequence[float]]


@dataclass(slots=True)
class _ScalingPanel:
    """Normalized per-adsorbate plot data."""

    species: str
    x: FloatArray  # x-axis values (projected / predicted energy per material)
    y: FloatArray  # actual adsorption energies per material
    slope: float  # drawn scaling line y = slope * x + intercept_line
    intercept_line: float
    r_squared: float
    rmse_ev: float
    x_label: str
    surfaces: Sequence[str] | None = None


def _save(fig: matplotlib.figure.Figure, filepath: str | Path | None) -> matplotlib.figure.Figure:
    return save_figure(fig, filepath)


def _placeholder_figure(
    text: str,
    filepath: str | Path | None,
) -> matplotlib.figure.Figure:
    """Render a single-axis placeholder when there is nothing to plot."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    return _save(fig, filepath)


def _result_map(
    results: Mapping[str, ResultEntry] | Sequence[ResultEntry] | None,
) -> dict[str, ResultEntry]:
    if results is None:
        return {}
    if isinstance(results, Mapping):
        return dict(results)
    mapped: dict[str, ResultEntry] = {}
    for entry in results:
        if not isinstance(entry, LinearScalingResult):
            raise TypeError(
                "sequence-form results must be LinearScalingResult instances "
                "(use a {species: entry} mapping for raw coefficient tuples)"
            )
        mapped[entry.species] = entry
    return mapped


def _fit_quality(y: FloatArray, residuals: FloatArray) -> tuple[float, float]:
    """Return (r_squared, rmse_ev) for the residuals of a fit."""
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-14 else 1.0
    rmse_ev = float(np.sqrt(ss_res / y.size)) if y.size else 0.0
    return r_squared, rmse_ev


def _energy_symbol(species: str) -> str:
    """Format adsorbate energy notation safely without hyphen-as-minus artifacts."""

    if "-" in species:
        return f"$E$({species})"
    return rf"$E_{{\mathrm{{{species}}}}}$"


def _formula_label(coefficients: Mapping[str, float], intercept: float) -> str:
    """Render the reconstructed LSR ``E_pred = sum(c*d) + b`` in Nature typography."""
    terms: list[str] = []
    for name, coeff in coefficients.items():
        c = float(coeff)
        if abs(c) < 1.0e-12:
            continue
        species_tex = rf"E_{{\mathrm{{{name}}}}}" if "-" not in name else rf"E(\mathrm{{{name}}})"
        if abs(c - 1.0) < 1.0e-12:
            terms.append(species_tex)
        elif abs(c + 1.0) < 1.0e-12:
            terms.append(f"-{species_tex}")
        else:
            terms.append(f"{c:.3g}{species_tex}")
    if terms:
        expression = terms[0]
        for term in terms[1:]:
            if term.startswith("-"):
                expression += " - " + term[1:]
            else:
                expression += " + " + term
    else:
        expression = "0"
    if abs(intercept) >= 1.0e-12:
        expression += f" + {intercept:.3g}" if intercept > 0 else f" - {-intercept:.3g}"
    return rf"$E_{{\mathrm{{pred}}}} = {expression}$ (eV)"


def _build_panel(
    species: str,
    entry: ResultEntry | None,
    data_entry: DataEntry | None,
    surface_names: Sequence[str] | None,
) -> _ScalingPanel:
    if data_entry is None:
        raise ValueError(f"no data points provided for species {species!r}")
    try:
        x_raw, y_raw = data_entry
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"data entry for species {species!r} must be (descriptor_values, energies)"
        ) from exc

    y = np.asarray(y_raw, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"energies for species {species!r} must be a non-empty 1-D array")

    if entry is None:
        coefficients: dict[str, float] = {}
        intercept = 0.0
        has_coefficients = False
    elif isinstance(entry, LinearScalingResult):
        coefficients = dict(entry.coefficients)
        intercept = entry.intercept
        has_coefficients = True
    else:
        raw_coefficients, intercept = entry
        coefficients = {name: float(c) for name, c in raw_coefficients.items()}
        intercept = float(intercept)
        has_coefficients = True

    if isinstance(x_raw, Mapping):
        # Descriptor-shaped data: project onto the scaling axis with the
        # reconstructed coefficients (CatMAP's plotter_x_axis_function).
        if not has_coefficients:
            raise ValueError(
                f"descriptor-shaped data for species {species!r} requires fit "
                "coefficients (results) to project onto the scaling axis"
            )
        projected: list[FloatArray] = []
        for descriptor, c in coefficients.items():
            if descriptor not in x_raw:
                raise ValueError(
                    f"descriptor {descriptor!r} missing from data for species {species!r}"
                )
            projected.append(c * np.asarray(x_raw[descriptor], dtype=float))
        x = np.sum(projected, axis=0) + intercept
    else:
        x = np.asarray(x_raw, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"descriptor values for species {species!r} must be 1-D")
    if x.shape != y.shape:
        raise ValueError(f"x and y length mismatch for species {species!r}: {x.size} vs {y.size}")

    if has_coefficients:
        # The reconstructed scaling relation in the projected coordinate is
        # the diagonal y = x.
        slope, intercept_line = 1.0, 0.0
        x_label = _formula_label(coefficients, intercept)
    else:
        if x.size < 2 or np.allclose(x, x[0]):
            slope, intercept_line = 0.0, float(np.mean(y))
        else:
            slope, intercept_line = np.polyfit(x, y, 1)
        x_label = "Descriptor value [eV]"

    residuals = y - (slope * x + intercept_line)
    r_squared, rmse_ev = _fit_quality(y, residuals)

    if surface_names is not None and len(surface_names) != y.size:
        raise ValueError(
            f"surface_names has {len(surface_names)} entries but species "
            f"{species!r} has {y.size} data points"
        )
    return _ScalingPanel(
        species=species,
        x=x,
        y=y,
        slope=slope,
        intercept_line=intercept_line,
        r_squared=r_squared,
        rmse_ev=rmse_ev,
        x_label=x_label,
        surfaces=tuple(surface_names) if surface_names is not None else None,
    )


def _collect_panels(
    results: Mapping[str, ResultEntry] | Sequence[ResultEntry] | None,
    data: Mapping[str, DataEntry] | None,
    surface_names: Sequence[str] | None,
) -> list[_ScalingPanel]:
    """Normalize (results, data) into one panel per adsorbate species."""
    result_map = _result_map(results)
    data_map = dict(data or {})
    species_order: list[str] = []
    for species in result_map:
        if species not in species_order:
            species_order.append(species)
    for species in data_map:
        if species not in species_order:
            species_order.append(species)
    return [
        _build_panel(species, result_map.get(species), data_map.get(species), surface_names)
        for species in species_order
    ]


def _draw_panel(
    ax: matplotlib.axes.Axes,
    panel: _ScalingPanel,
    colors: Sequence[str],
    *,
    show_residuals: bool,
    annotate_residuals: bool,
) -> list[float]:
    """Draw one adsorbate panel; returns the per-point residuals."""
    x, y = panel.x, panel.y
    residuals = y - (panel.slope * x + panel.intercept_line)
    x_span = float(x.max()) - float(x.min())
    pad = 0.1 * x_span if x_span > 0.0 else 0.1
    line_x = np.array([x.min() - pad, x.max() + pad])
    line_y = panel.slope * line_x + panel.intercept_line

    ax.plot(
        line_x,
        line_y,
        color=_mpl().rcParams["axes.edgecolor"],
        linewidth=2.0,
        zorder=2,
    )
    if show_residuals:
        ax.vlines(
            x,
            panel.slope * x + panel.intercept_line,
            y,
            colors=_mpl().rcParams["grid.color"],
            linewidth=0.75,
            alpha=0.8,
            zorder=1,
        )
    placed_norm: list[tuple[float, float]] = []
    y_span = max(
        float(
            max(float(np.max(y)), float(np.max(line_y)))
            - min(float(np.min(y)), float(np.min(line_y)))
        ),
        1.0e-6,
    )
    safe_x_span = max(x_span, 1.0e-6)
    order = np.argsort(x)
    up_left = [(-6.0, 8.0, "right"), (-8.0, 17.0, "right"), (-10.0, 26.0, "right")]
    down_right = [(6.0, -11.0, "left"), (8.0, -20.0, "left"), (10.0, -29.0, "left")]
    up_right = [(6.0, 8.0, "left"), (8.0, 17.0, "left")]
    down_left = [(-6.0, -11.0, "right"), (-8.0, -20.0, "right")]
    offsets_by_index: dict[int, tuple[float, float, str]] = {}

    def _label_box_center_x(nx: float, ha_align: str) -> float:
        if ha_align == "left":
            return nx + 0.14
        if ha_align == "right":
            return nx - 0.14
        return nx

    for rank, idx in enumerate(order):
        nx_val = float((x[idx] - float(np.min(x))) / safe_x_span)
        ny_val = float((y[idx] - min(float(np.min(y)), float(np.min(line_y)))) / y_span)
        resid = float(residuals[idx])
        above_first = resid > 0 or (abs(resid) < 1e-6 and rank % 2 == 0)
        if nx_val < 0.20 and panel.slope >= 0.0:
            pool = [(6.0, -13.0, "left"), (3.0, 22.0, "left"), (6.0, -24.0, "left")]
        elif nx_val > 0.80 and panel.slope >= 0.0:
            pool = up_left
        elif panel.slope >= 0.0:
            # Perpendicular quadrants for positive slopes: alternate up-left vs down-right.
            pool = [up_left[0], down_right[0], up_left[1], down_right[1], up_left[2], down_right[2]]
            if not above_first:
                pool = [
                    down_right[0],
                    up_left[0],
                    down_right[1],
                    up_left[1],
                    down_right[2],
                    up_left[2],
                ]
        else:
            pool = up_right + down_left if above_first else down_left + up_right
            if nx_val < 0.25:
                pool = [cand for cand in pool if cand[2] == "left"] or [(6.0, 8.0, "left")]
            elif nx_val > 0.80:
                pool = [cand for cand in pool if cand[2] == "right"] or [(-6.0, -11.0, "right")]
        chosen = pool[0]
        for cand in pool:
            cx = _label_box_center_x(nx_val, cand[2])
            cy = ny_val + cand[1] * 0.015
            if all(abs(cx - px) > 0.26 or abs(cy - py) > 0.14 for px, py in placed_norm):
                chosen = cand
                break
        placed_norm.append((_label_box_center_x(nx_val, chosen[2]), ny_val + chosen[1] * 0.015))
        offsets_by_index[int(idx)] = chosen

    for i in range(x.size):
        color = colors[i % len(colors)]
        dx, dy, ha = offsets_by_index[i]
        ax.plot(
            x[i],
            y[i],
            "o",
            color=color,
            markersize=6.5,
            markeredgecolor=_mpl().rcParams["axes.edgecolor"],
            markeredgewidth=0.45,
            zorder=3,
        )
        if panel.surfaces is not None:
            use_leader = (dx * dx + dy * dy) > 196.0
            ax.annotate(
                panel.surfaces[i],
                (x[i], y[i]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=7,
                color=color,
                arrowprops=(
                    {"arrowstyle": "-", "lw": 0.5, "color": color, "alpha": 0.65, "shrinkB": 2.5}
                    if use_leader
                    else None
                ),
                zorder=4,
            )
        if annotate_residuals:
            ax.annotate(
                f"{residuals[i]:+.2f}",
                (x[i], y[i]),
                textcoords="offset points",
                xytext=(dx, dy - 9.0 if dy < 0 else dy + 9.0),
                ha=ha,
                fontsize=7,
                color=_mpl().rcParams["text.color"],
                zorder=4,
            )

    ax.set_xlabel(panel.x_label)
    ax.set_ylabel(f"{_energy_symbol(panel.species)} (eV)")
    ax.set_title(rf"{panel.species} ($R^2$={panel.r_squared:.3f}, RMSE={panel.rmse_ev:.3f} eV)")
    ax.set_xlim(line_x[0], line_x[1])
    y_lo = float(min(float(np.min(y)), float(np.min(line_y))))
    y_hi = float(max(float(np.max(y)), float(np.max(line_y))))
    y_pad = 0.18 * (y_hi - y_lo) if y_hi > y_lo else 0.18
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
    return [float(r) for r in residuals]


def _draw_histogram(
    ax: matplotlib.axes.Axes,
    residuals: Sequence[float],
    *,
    bins: int = 15,
) -> None:
    """Draw the combined residual histogram (CatMAP's error-histogram panel)."""
    from matplotlib.ticker import MaxNLocator

    lo, hi = float(min(residuals)), float(max(residuals))
    if hi - lo < 1.0e-12:  # degenerate residuals (e.g. a perfect single-point fit)
        lo, hi = lo - 1.0, hi + 1.0
    counts, _, _ = ax.hist(
        residuals,
        bins=bins,
        range=(lo, hi),
        color=_mpl().rcParams["axes.prop_cycle"].by_key()["color"][0],
        edgecolor=_mpl().rcParams["axes.edgecolor"],
        linewidth=0.55,
    )
    ax.axvline(
        0.0,
        color=_mpl().rcParams["axes.edgecolor"],
        linewidth=1.0,
        linestyle="--",
    )
    max_count = float(np.max(counts)) if len(counts) else 1.0
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_ylim(0.0, max(1.0, max_count * 1.15))
    ax.set_xlabel(r"$E_{\mathrm{actual}} - E_{\mathrm{pred}}$ (eV)")
    ax.set_ylabel("Counts")
    ax.set_title("Scaling residuals")


def plot_scaling_relations(
    results: Mapping[str, ResultEntry] | Sequence[ResultEntry] | None = None,
    data: Mapping[str, DataEntry] | None = None,
    *,
    surface_names: Sequence[str] | None = None,
    surface_colors: Sequence[str] | None = None,
    include_error_histogram: bool = True,
    show_residuals: bool = True,
    annotate_residuals: bool = False,
    ncols: int | None = None,
    filepath: str | Path | None = None,
) -> matplotlib.figure.Figure:
    """CatMAP-style scaling-relation figure: one subplot per adsorbate.

    Parameters
    ----------
    results:
        Fitted scaling relations, either a mapping ``{species: result}``, a
        sequence of :class:`hetkin.scaling.linear.LinearScalingResult`, or a
        mapping of raw ``(coefficients, intercept)`` pairs.
    data:
        Raw data points, ``{species: (descriptor_values, energies)}``.
        ``descriptor_values`` maps descriptor name → per-material values
        (projected with the reconstructed coefficients), or a flat array of
        pre-projected x values per material.
    surface_names:
        Optional per-material surface labels annotated next to each marker.
    surface_colors:
        Marker colors cycled over surfaces. Defaults to
        :data:`SURFACE_PALETTE`.
    include_error_histogram:
        Append a panel histogramming residuals across all adsorbates
        (CatMAP's ``include_error_histogram``).
    show_residuals:
        Draw vertical bars from the fitted line to each data point.
    annotate_residuals:
        Additionally print the residual value next to each marker.
    ncols:
        Number of subplot columns; defaults to a square-ish grid like
        CatMAP's ``round(sqrt(n_panels))``.
    filepath:
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    theme = configure_matplotlib()
    panels = _collect_panels(results, data, surface_names)
    if not panels:
        return _placeholder_figure("No scaling relations to plot", filepath)

    import matplotlib.pyplot as plt

    n_panels = len(panels) + (1 if include_error_histogram else 0)
    if ncols is None:
        ncols = max(1, int(np.ceil(np.sqrt(n_panels))))
    nrows = max(1, -(-n_panels // ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.9 * ncols, 3.3 * nrows), squeeze=False, layout="constrained"
    )

    colors = list(surface_colors) if surface_colors else list(theme.categorical_colors)
    all_residuals: list[float] = []
    for idx, panel in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        all_residuals.extend(
            _draw_panel(
                ax,
                panel,
                colors,
                show_residuals=show_residuals,
                annotate_residuals=annotate_residuals,
            )
        )

    histogram_drawn = False
    if include_error_histogram and all_residuals:
        ax = axes[len(panels) // ncols][len(panels) % ncols]
        _draw_histogram(ax, all_residuals)
        histogram_drawn = True

    drawn_cells = len(panels) + (1 if histogram_drawn else 0)
    for idx in range(drawn_cells, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    return _save(fig, filepath)


def _is_results_argument(
    residuals: Sequence[float] | Mapping[str, ResultEntry] | Sequence[ResultEntry] | None,
) -> bool:
    """True when the histogram's first argument is results, not raw residuals."""
    if residuals is None or isinstance(residuals, Mapping):
        return True
    if isinstance(residuals, (str, bytes)) or not residuals:
        return False
    return isinstance(next(iter(residuals)), (LinearScalingResult, tuple))


def plot_scaling_error_histogram(
    residuals: Sequence[float] | Mapping[str, ResultEntry] | Sequence[ResultEntry] | None = None,
    data: Mapping[str, DataEntry] | None = None,
    *,
    bins: int = 15,
    filepath: str | Path | None = None,
) -> matplotlib.figure.Figure:
    """Histogram of all scaling-relation residuals across adsorbates.

    Parameters
    ----------
    residuals:
        Either a flat sequence of residual energies in eV, or the same
        ``results`` / ``data`` arguments accepted by
        :func:`plot_scaling_relations` (residuals are then computed as
        ``E_actual - E_pred`` for every material and species).
    data:
        Raw data points when ``residuals`` is a results mapping/sequence.
    bins:
        Number of histogram bins (CatMAP default: 15).
    filepath:
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    configure_matplotlib()
    if _is_results_argument(residuals):
        panels = _collect_panels(
            cast(Mapping[str, ResultEntry] | Sequence[ResultEntry] | None, residuals),
            data,
            None,
        )
        values: list[float] = []
        for panel in panels:
            predicted = panel.slope * panel.x + panel.intercept_line
            values.extend(float(r) for r in (panel.y - predicted))
    else:
        values = [float(r) for r in cast(Sequence[float], residuals)]
    if not values:
        return _placeholder_figure("No scaling residuals to plot", filepath)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    _draw_histogram(ax, values, bins=bins)
    return _save(fig, filepath)


__all__ = [
    "SURFACE_PALETTE",
    "plot_scaling_error_histogram",
    "plot_scaling_relations",
]
