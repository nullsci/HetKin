#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reaction flux diagram and species-balance visualization.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot, require_networkx
from hetkin.plots.style import configure_matplotlib, place_legend

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure as FluxFigure

    from hetkin.analysis.flux import FluxAnalysisResult
    from hetkin.meanfield.model import MicrokineticModel


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="reaction flux plots")


def _nx() -> Any:
    return require_networkx(feature="reaction flux diagram")


def _save(fig: FluxFigure, filepath: str | Path | None) -> FluxFigure:
    return save_figure(fig, filepath)


def plot_flux_diagram(
    model: MicrokineticModel,
    flux: FluxAnalysisResult,
    *,
    filepath: str | Path | None = None,
    min_edge_width: float = 0.5,
    max_edge_width: float = 5.0,
    show_values: bool = True,
    highlight_dominant: bool = True,
) -> Any:
    """Plot reaction network with edge widths proportional to net flux.

    Species are nodes.  Each elementary reaction becomes directed edges from
    reactant species to product species.  Edge width scales with ``|net_rate|``.
    Blue edges are forward-dominated; red edges are reverse-dominated.
    """

    theme = configure_matplotlib()

    network = model.network
    species_names = list(network.species_names)
    reactant_matrix = np.asarray(network.reactant_matrix)
    product_matrix = np.asarray(network.product_matrix)
    dominant_labels = set(flux.dominant_pathway) if highlight_dominant else set()

    flux_by_label = {rf.label: rf for rf in flux.reaction_fluxes}
    abs_rates = np.array([abs(flux_by_label[lbl].net_rate) for lbl in network.reaction_labels])
    rate_max = np.max(abs_rates) if abs_rates.size and np.max(abs_rates) > 0 else 1.0

    graph = _nx().MultiDiGraph()
    for name in species_names:
        graph.add_node(name)

    edges: list[dict[str, Any]] = []
    for r_idx, label in enumerate(network.reaction_labels):
        rf = flux_by_label[label]
        reactants = [species_names[i] for i in np.where(reactant_matrix[:, r_idx] > 0)[0]]
        products = [species_names[i] for i in np.where(product_matrix[:, r_idx] > 0)[0]]
        abs_net = abs(rf.net_rate)
        width = min_edge_width + (max_edge_width - min_edge_width) * abs_net / rate_max
        color = theme.negative_color if rf.reverse_rate > rf.forward_rate else theme.positive_color
        if highlight_dominant and label in dominant_labels:
            color = (
                theme.categorical_colors[2]
                if len(theme.categorical_colors) > 2
                else theme.positive_color
            )
        for src in reactants:
            for dst in products:
                edge_data = {
                    "label": label,
                    "width": width,
                    "color": color,
                    "net_rate": rf.net_rate,
                }
                graph.add_edge(src, dst, **edge_data)
                edges.append(edge_data)

    pos = _nx().spring_layout(graph, seed=0)
    gas_set = set(network.gas_indices)
    gas_color = (
        theme.categorical_colors[2] if len(theme.categorical_colors) > 2 else theme.negative_color
    )
    node_colors = [
        gas_color if i in gas_set else theme.positive_color for i, _ in enumerate(species_names)
    ]

    fig, ax = _plt().subplots(figsize=(7.2, 5.4), layout="constrained")
    _nx().draw_networkx_nodes(
        graph,
        pos,
        node_size=750,
        node_color=node_colors,
        edgecolors=theme.spine_color,
        linewidths=0.75,
        ax=ax,
    )
    _nx().draw_networkx_labels(
        graph,
        pos,
        font_size=float(_plt().rcParams.get("font.size", 9.0)),
        font_color=theme.text_color,
        ax=ax,
    )

    edge_widths = [data.get("width", 1.0) for _, _, data in graph.edges(data=True)]
    edge_colors = [data.get("color", theme.spine_color) for _, _, data in graph.edges(data=True)]
    _nx().draw_networkx_edges(
        graph,
        pos,
        width=edge_widths,
        edge_color=edge_colors,
        arrows=True,
        arrowsize=14,
        connectionstyle="arc3,rad=0.12",
        ax=ax,
    )

    if show_values:
        grouped_labels: dict[tuple[str, str], list[str]] = {}
        for u, v, data in graph.edges(data=True):
            grouped_labels.setdefault((u, v), []).append(f"{data['label']}: {data['net_rate']:.2e}")
        edge_labels = {
            pair: labels[0].split(": ", 1)[-1] if len(labels) == 1 else "\n".join(labels)
            for pair, labels in grouped_labels.items()
        }
        _nx().draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=max(float(_plt().rcParams.get("font.size", 9.0)) - 2.0, 6.0),
            font_color=theme.text_color,
            ax=ax,
        )

    ax.set_title("Reaction flux diagram")
    ax.set_axis_off()
    return _save(fig, filepath)


def plot_flux_balance(
    result: FluxAnalysisResult, *, filepath: str | Path | None = None
) -> FluxFigure:
    """Species production/consumption and reaction reversibility summary."""
    theme = configure_matplotlib()
    fig, axes = _plt().subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    species = tuple(
        dict.fromkeys((*result.species_production_rates, *result.species_consumption_rates))
    )
    y = np.arange(len(species))
    production = [result.species_production_rates.get(name, 0.0) for name in species]
    consumption = [-result.species_consumption_rates.get(name, 0.0) for name in species]
    axes[0].barh(y, production, label="production", color=theme.positive_color)
    axes[0].barh(y, consumption, label="consumption", color=theme.negative_color)
    axes[0].set_yticks(y, species)
    axes[0].axvline(0.0, color=theme.spine_color, lw=0.75)
    axes[0].set_title("Species flux balance")
    axes[0].set_xlabel("Rate")
    place_legend(axes[0])
    labels = [flux.label for flux in result.reaction_fluxes]
    axes[1].barh(
        range(len(labels)),
        [flux.reversibility for flux in result.reaction_fluxes],
        color=theme.categorical_colors[3],
    )
    axes[1].set_yticks(range(len(labels)), labels)
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Reversibility")
    axes[1].set_title("Reaction reversibility")
    return _save(fig, filepath)
