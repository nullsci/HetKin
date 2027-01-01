#!/usr/bin/env python3
"""Reaction-network plots with readable parallel-edge routing."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot, require_networkx
from hetkin.plots.style import configure_matplotlib

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from hetkin.core import ReactionNetwork


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="reaction network plots")


def _nx() -> Any:
    return require_networkx(feature="reaction network diagram")


def plot_reaction_network(
    network: ReactionNetwork,
    *,
    node_sizes: Mapping[str, float] | None = None,
    edge_weights: Mapping[str, float] | None = None,
    layout: str = "spring",
    filepath: str | Path | None = None,
    title: str = "Reaction network",
) -> Figure:
    """Render species/reaction connectivity with curved, offset multiedges."""

    theme = configure_matplotlib()
    graph = _nx().MultiDiGraph()
    species_names = list(network.species_names)
    reaction_labels = list(network.reaction_labels)
    reactant_matrix = np.asarray(network.reactant_matrix)
    product_matrix = np.asarray(network.product_matrix)
    graph.add_nodes_from(species_names)
    for r_idx, label in enumerate(reaction_labels):
        reactants = [species_names[i] for i in np.where(reactant_matrix[:, r_idx] > 0)[0]]
        products = [species_names[i] for i in np.where(product_matrix[:, r_idx] > 0)[0]]
        weight = float(edge_weights.get(label, 1.0)) if edge_weights else 1.0
        for src in reactants:
            for dst in products:
                graph.add_edge(src, dst, label=label, weight=weight)
    if layout == "spring":
        pos = _nx().spring_layout(graph, seed=0, k=max(0.8, 1.8 / np.sqrt(max(len(graph), 1))))
    elif layout == "circular":
        pos = _nx().circular_layout(graph)
    elif layout == "kamada_kawai":
        pos = _nx().kamada_kawai_layout(graph)
    else:
        raise ValueError(f"Unknown layout={layout!r}")
    sizes = (
        [800.0] * len(graph.nodes)
        if node_sizes is None
        else [float(node_sizes.get(name, 400.0)) for name in graph.nodes]
    )
    fig, ax = _plt().subplots(figsize=(7.2, 5.4), layout="constrained")
    _nx().draw_networkx_nodes(
        graph,
        pos,
        node_size=sizes,
        node_color=theme.categorical_colors[0],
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
    grouped: dict[tuple[str, str], list[tuple[str, str, int, dict[str, object]]]] = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        grouped.setdefault((u, v), []).append((u, v, key, data))
    for edges in grouped.values():
        count = len(edges)
        for index, (u, v, key, data) in enumerate(edges):
            rad = (index - (count - 1) / 2.0) * 0.28
            raw_weight = data.get("weight", 1.0)
            if not isinstance(raw_weight, (int, float)):
                raise TypeError("reaction-network edge weight must be numeric")
            width = 0.9 + 1.6 * max(0.0, float(raw_weight))
            _nx().draw_networkx_edges(
                graph,
                pos,
                edgelist=[(u, v, key)],
                width=width,
                edge_color=theme.spine_color,
                arrows=True,
                arrowsize=14,
                connectionstyle=f"arc3,rad={rad}",
                ax=ax,
            )
            p1, p2 = np.asarray(pos[u]), np.asarray(pos[v])
            midpoint = 0.5 * (p1 + p2)
            direction = p2 - p1
            norm = max(float(np.linalg.norm(direction)), 1.0e-12)
            normal = np.asarray([-direction[1], direction[0]]) / norm
            label_pos = midpoint + normal * (rad * norm + 0.07 * (index + 1))
            ax.text(
                label_pos[0],
                label_pos[1],
                str(data["label"]),
                fontsize=max(float(_plt().rcParams.get("font.size", 9.0)) - 1.5, 6.0),
                ha="center",
                va="center",
                color=theme.text_color,
                bbox={
                    "boxstyle": "square,pad=0.1",
                    "facecolor": theme.axes_facecolor,
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
                zorder=4,
            )
    ax.set_title(title)
    ax.set_axis_off()
    return save_figure(fig, filepath)


__all__ = ["plot_reaction_network"]
