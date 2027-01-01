#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Energetics, isotope-switch, and information-content plots:
reaction enthalpy/free-energy bars, SSITKA label-fraction transients, Fisher
information heatmaps, and sensitivity profiles.

Pure post-processing over existing analysis results; no solver is invoked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.plots.style import configure_matplotlib, place_legend, style_colorbar

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from hetkin.analysis.diagnostics import ReactionDiagnostics
    from hetkin.analysis.fim import FisherInformationResult
    from hetkin.meanfield.isotopes import IsotopeSwitchProfile


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="energetics and kinetics plots")


def _save(fig: Figure, filepath: str | Path | None) -> Figure:
    return save_figure(fig, filepath)


def _coerce_float(value: float | int, *, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc


def _as_energy_array(values: Sequence[float | None]) -> np.ndarray:
    """Convert per-reaction energies with ``None`` steps to float64/NaN."""
    return np.asarray(
        [
            _coerce_float(value, field="reaction energy") if value is not None else np.nan
            for value in values
        ],
        dtype=float,
    )


def plot_reaction_energetics_bars(
    diagnostics: ReactionDiagnostics,
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Grouped bar chart of reaction enthalpy and free-energy change per step.

    Uses :class:`hetkin.analysis.diagnostics.ReactionDiagnostics`
    (``reaction_enthalpies`` / ``reaction_free_energies`` in eV).
    """

    theme = configure_matplotlib()
    labels = list(diagnostics.labels)
    enthalpies = _as_energy_array(diagnostics.reaction_enthalpies)
    free_energies = _as_energy_array(diagnostics.reaction_free_energies)
    if enthalpies.shape != free_energies.shape:
        raise ValueError("enthalpy and free-energy arrays must have the same shape")
    width = 0.36
    x = np.arange(len(labels))
    color_h = theme.categorical_colors[0]
    color_g = (
        theme.categorical_colors[2] if len(theme.categorical_colors) > 2 else theme.negative_color
    )
    hatch_g = theme.bar_hatches[1] if theme.name == "print" else None

    fig, ax = _plt().subplots(
        figsize=(max(5.0, 0.65 * len(labels) + 1.8), 3.8),
        layout="constrained",
    )
    ax.bar(
        x - width / 2,
        enthalpies,
        width,
        color=color_h,
        edgecolor=theme.spine_color,
        linewidth=0.55,
        label=r"$\Delta H$",
    )
    ax.bar(
        x + width / 2,
        free_energies,
        width,
        color=color_g,
        edgecolor=theme.spine_color,
        linewidth=0.55,
        hatch=hatch_g,
        label=r"$\Delta G$",
    )
    ax.axhline(0.0, color=theme.spine_color, lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("Reaction energetics")
    place_legend(ax)
    return _save(fig, filepath)


def plot_isotope_switch(
    profile: IsotopeSwitchProfile,
    *,
    species: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Label-fraction transients of an SSITKA switch experiment.

    One panel per isotope variant: each line is the label fraction of one
    species versus time.  When ``species`` is given, only those species are
    plotted.
    """

    configure_matplotlib()
    time = np.asarray(profile.time, dtype=float)
    fractions = np.asarray(
        profile.label_fractions, dtype=float
    )  # (n_variants, n_points, n_species)
    labels = list(profile.species)
    if fractions.ndim != 3:
        raise ValueError("label_fractions must have shape (n_variants, n_points, n_species)")
    if species is not None:
        missing = [s for s in species if s not in labels]
        if missing:
            raise ValueError(f"unknown species in profile: {missing}")
        indices = [labels.index(s) for s in species]
        plot_labels = list(species)
        data = fractions[:, :, indices]
    else:
        plot_labels = labels
        data = fractions

    n_variants = data.shape[0]
    n_panels = max(1, n_variants)
    fig, axes = _plt().subplots(
        n_panels, 1, figsize=(5.8, 2.4 * n_panels), squeeze=False, layout="constrained"
    )
    for panel_idx in range(n_panels):
        ax = axes[panel_idx][0]
        for col, name in enumerate(plot_labels):
            ax.plot(time, data[panel_idx, :, col], label=name, lw=1.6)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Label fraction")
        ax.set_title(f"Label switch (variant {panel_idx})" if n_variants > 1 else "Label switch")
        place_legend(ax)
    fig.suptitle("Isotope switch transients")
    return _save(fig, filepath)


def plot_fisher_information(
    fim: FisherInformationResult,
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Heatmap of the Fisher information matrix over reactions.

    ``fim.matrix`` has shape ``(n_reactions, n_reactions)`` with row/column
    order matching the insertion order of ``fim.diagonal``. ``fim.ranking`` is
    a separate descending score order and must not be substituted as tick labels
    without reordering the matrix.
    """

    theme = configure_matplotlib()
    matrix = np.asarray(fim.matrix, dtype=float)
    labels = list(fim.diagonal)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("fisher information matrix must be square 2-D")
    if matrix.shape[0] != len(labels):
        raise ValueError("matrix size must match the reaction ranking length")

    fig, ax = _plt().subplots(
        figsize=(max(5.2, 0.7 * len(labels) + 1.8), 4.4),
        layout="constrained",
    )
    image = ax.imshow(matrix, cmap=theme.sequential_cmap, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Reaction")
    ax.set_ylabel("Reaction")
    ax.set_title("Fisher information matrix")
    cbar = fig.colorbar(image, ax=ax, label="Information")
    style_colorbar(cbar, spine_color=theme.spine_color)
    return _save(fig, filepath)


def plot_sensitivity_profile(
    profile: Mapping[str, Any],
    sensitivity: Mapping[str, Sequence[float]],
    *,
    coordinate_name: str = "position (m)",
    filepath: str | Path | None = None,
) -> Figure:
    """Per-step sensitivity traces along a reactor profile.

    ``sensitivity`` maps each step label to a per-coordinate series (as
    returned by ``hetkin.analysis.profile_sensitivity``); ``profile`` must
    carry the coordinate array under ``coordinate``.
    """

    theme = configure_matplotlib()
    coordinate = np.asarray(profile["coordinate"], dtype=float)
    series = {label: np.asarray(values, dtype=float) for label, values in sensitivity.items()}
    if not series:
        raise ValueError("sensitivity must contain at least one step")
    for label, values in series.items():
        if values.shape[0] != coordinate.shape[0]:
            raise ValueError(f"sensitivity series {label!r} must align with the coordinate length")

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    for label, values in series.items():
        ax.plot(coordinate, values, label=label, lw=1.6)
    ax.axhline(0.0, color=theme.spine_color, lw=0.75, linestyle="--")
    ax.set_xlabel(coordinate_name)
    ax.set_ylabel("Sensitivity")
    ax.set_title("Profile sensitivity")
    place_legend(ax)
    return _save(fig, filepath)


def plot_reaction_rate_decomposition(
    diagnostics: ReactionDiagnostics, *, filepath: str | Path | None = None
) -> Figure:
    """Forward, reverse, and net rates for every elementary step."""
    theme = configure_matplotlib()
    labels = list(diagnostics.labels)
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = _plt().subplots(
        figsize=(max(7.0, 0.75 * len(labels) + 3.0), 4.8), layout="constrained"
    )
    ax.bar(
        x - width,
        diagnostics.forward_rates,
        width,
        label="forward",
        color=theme.categorical_colors[0],
    )
    ax.bar(x, diagnostics.reverse_rates, width, label="reverse", color=theme.categorical_colors[1])
    ax.bar(x + width, diagnostics.net_rates, width, label="net", color=theme.categorical_colors[2])
    ax.axhline(0.0, color=theme.spine_color, lw=0.8)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Rate")
    ax.set_title("Reaction-rate decomposition")
    place_legend(ax)
    return _save(fig, filepath)


def plot_rate_constant_diagnostics(
    diagnostics: ReactionDiagnostics, *, filepath: str | Path | None = None
) -> Figure:
    """Forward/reverse rate constants and equilibrium constants on log scale."""
    theme = configure_matplotlib()
    labels = list(diagnostics.labels)
    x = np.arange(len(labels))
    kf = np.asarray(diagnostics.forward_rate_constants, dtype=float)
    kr = _as_energy_array(diagnostics.reverse_rate_constants)
    kc = _as_energy_array(diagnostics.equilibrium_constants)
    fig, axes = _plt().subplots(
        1, 2, figsize=(max(10, 0.8 * len(labels) + 5), 4.7), layout="constrained"
    )
    axes[0].semilogy(x, np.where(kf > 0, kf, np.nan), "o-", label="$k_f$")
    axes[0].semilogy(x, np.where(kr > 0, kr, np.nan), "s--", label="$k_r$")
    axes[0].set_title("Rate constants")
    axes[0].set_ylabel("Rate constant")
    axes[1].semilogy(
        x,
        np.where(kc > 0, kc, np.nan),
        "D-",
        color=theme.categorical_colors[3],
    )
    axes[1].set_title("Equilibrium constants")
    axes[1].set_ylabel("$K_c$")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.set_xlabel("Reaction")
    place_legend(axes[0])
    return _save(fig, filepath)


def plot_partial_equilibrium_indices(
    diagnostics: ReactionDiagnostics, *, filepath: str | Path | None = None
) -> Figure:
    """Partial-equilibrium index with equilibrium and direction reference lines."""
    theme = configure_matplotlib()
    values = _as_energy_array(diagnostics.partial_equilibrium_indices)
    labels = list(diagnostics.labels)
    fig, ax = _plt().subplots(figsize=(max(7, 0.55 * len(labels) + 3), 4.5), layout="constrained")
    ax.bar(
        np.arange(len(labels)),
        values,
        color=theme.positive_color,
        edgecolor=theme.spine_color,
        linewidth=0.5,
    )
    ax.axhline(0.0, color=theme.spine_color, lw=0.8)
    ax.axhline(
        1.0,
        color=theme.negative_color,
        lw=0.9,
        ls="--",
        label="forward-only limit",
    )
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Partial-equilibrium index")
    ax.set_title("Partial equilibrium")
    place_legend(ax)
    return _save(fig, filepath)


def plot_reaction_thermodynamics_panel(
    diagnostics: ReactionDiagnostics, *, filepath: str | Path | None = None
) -> Figure:
    """ΔH, TΔS, and ΔG for all reversible reactions."""
    theme = configure_matplotlib()
    h = _as_energy_array(diagnostics.reaction_enthalpies)
    s = _as_energy_array(diagnostics.reaction_entropies)
    g = _as_energy_array(diagnostics.reaction_free_energies)
    ts = s * _coerce_float(diagnostics.temperature_k, field="temperature_k")
    labels = list(diagnostics.labels)
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = _plt().subplots(figsize=(max(7.5, 0.8 * len(labels) + 3), 4.8), layout="constrained")
    ax.bar(x - width, h, width, label=r"$\Delta H$")
    ax.bar(x, ts, width, label=r"$T\Delta S$")
    ax.bar(x + width, g, width, label=r"$\Delta G$")
    ax.axhline(0.0, color=theme.spine_color, lw=0.8)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Energy (eV)")
    ax.set_title(f"Reaction thermodynamics at {diagnostics.temperature_k:g} K")
    place_legend(ax)
    return _save(fig, filepath)


def plot_fisher_information_ranking(
    fim: FisherInformationResult, *, filepath: str | Path | None = None
) -> Figure:
    """Descending Fisher diagonal ranking complementary to the matrix heatmap."""
    theme = configure_matplotlib()
    labels = list(fim.ranking)
    values = [
        _coerce_float(fim.diagonal[label], field=f"Fisher diagonal {label}") for label in labels
    ]
    fig, ax = _plt().subplots(
        figsize=(7.0, max(3.5, 0.36 * len(labels) + 1.6)), layout="constrained"
    )
    ax.barh(range(len(labels)), values, color=theme.positive_color)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Fisher diagonal $F_{ii}$")
    ax.set_title("Reaction identifiability ranking")
    return _save(fig, filepath)
