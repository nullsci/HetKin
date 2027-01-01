#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reactor plots: network topology diagrams, PFR profile panels,
and CSTR dynamics curves.

Pure post-processing over the reactor schema and mean-field reactor results;
no solver is invoked here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.plots.style import configure_matplotlib

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from hetkin.meanfield.reactor_network import NetworkSolution
    from hetkin.meanfield.reactors import ReactorProfile
    from hetkin.schema.reactor import ReactorNetworkDef


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="reactor plots")


_NODE_COLORS = {"cstr": "#2c7fb8", "pfr": "#2a7f62", "batch": "#d95f02"}
_DEVICE_STYLES = {
    "reservoir": ("grey", ":"),
    "mass_flow_controller": ("grey", "-"),
    "valve": ("black", "--"),
    "wall": ("#b23a48", "-."),
}


def _coerce_float(value: float | int, *, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc


def _save(fig: Figure, filepath: str | Path | None) -> Figure:
    return save_figure(fig, filepath)


def plot_reactor_network_topology(
    network_def: ReactorNetworkDef,
    solution: NetworkSolution | None = None,
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Draw the reactor network as a directed node/device diagram.

    Nodes are placed on a circle and colored by ``node_type`` (cstr / pfr /
    batch); flow devices become directed arrows with line styles per device
    type.  When ``solution`` is given, each node is annotated with its final
    total gas flow (mol/s, from ``molar_flows`` / ``molar_amounts``).
    """

    theme = configure_matplotlib()
    nodes = list(network_def.nodes)
    devices = list(network_def.devices)
    if not nodes:
        raise ValueError("network_def has no nodes to draw")

    node_ids = [node.id for node in nodes]
    angles = np.linspace(0.0, 2.0 * np.pi, len(nodes), endpoint=False)
    positions = {
        node_id: (np.cos(angle), np.sin(angle))
        for node_id, angle in zip(node_ids, angles, strict=True)
    }

    fig, ax = _plt().subplots(figsize=(8.0, 8.0))
    ax.set_aspect("equal")
    ax.axis("off")

    for device in devices:
        if str(device.device_type) == "wall" or device.upstream == device.downstream:
            continue
        if device.upstream is None or device.downstream is None:
            continue
        if device.upstream not in positions or device.downstream not in positions:
            raise ValueError(
                f"device references unknown node {device.upstream!r} / {device.downstream!r}"
            )
        (x1, y1), (x2, y2) = positions[device.upstream], positions[device.downstream]
        style = _DEVICE_STYLES.get(str(device.device_type), ("grey", "-"))
        edge_color = theme.spine_color if style[0] in {"grey", "black"} else style[0]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=edge_color,
                linestyle=style[1],
                lw=1.2,
                shrinkA=18,
                shrinkB=18,
            ),
        )

    for node in nodes:
        x, y = positions[node.id]
        color = _NODE_COLORS.get(str(node.node_type), "grey")
        ax.scatter(
            [x],
            [y],
            s=700,
            c=[color],
            edgecolors=theme.spine_color,
            linewidths=1.2,
            zorder=3,
        )
        annotation = str(node.id)
        if solution is not None:
            node_solution = solution.nodes.get(node.id)
            if node_solution is not None:
                inventory = _final_gas_inventory(node_solution)
                if inventory is not None:
                    value, unit = inventory
                    annotation = f"{node.id}\n{value:.3g} {unit}"
        ax.annotate(
            annotation,
            xy=(x, y),
            ha="center",
            va="center",
            fontsize=9,
            zorder=4,
        )

    for node_type, color in _NODE_COLORS.items():
        ax.scatter([], [], c=[color], edgecolors=theme.spine_color, label=str(node_type))
    for device_type, (color, linestyle) in _DEVICE_STYLES.items():
        display_color = theme.spine_color if color in {"grey", "black"} else color
        ax.plot([], [], color=display_color, linestyle=linestyle, label=str(device_type))
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_title("Reactor network topology")
    return _save(fig, filepath)


def _final_gas_inventory(node_solution: Any) -> tuple[float, str] | None:
    """Return final gas total and the physical unit actually recorded."""
    if node_solution.molar_flows is not None:
        value = np.asarray(node_solution.molar_flows)[-1].sum()
        unit = "mol/s"
    elif node_solution.molar_amounts is not None:
        value = np.asarray(node_solution.molar_amounts)[-1].sum()
        unit = "mol"
    else:
        return None
    try:
        return float(value), unit
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("reactor node final gas inventory must be numeric") from exc


def plot_reactor_profile_panel(
    profile: ReactorProfile,
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Adaptive profile panel with no empty or dropped optional observable."""

    configure_matplotlib()
    coordinate = np.asarray(profile.coordinate, dtype=float)
    coverages = np.asarray(profile.surface_coverages, dtype=float)
    surface_species = tuple(profile.surface_species)
    gas_species = tuple(profile.gas_species)
    has_flows = profile.molar_flows is not None
    temperatures = getattr(profile, "temperatures", None)
    pressure = getattr(profile, "total_pressure", None)
    volumetric = getattr(profile, "volumetric_flows_m3_s", None)
    is_axial = has_flows or str(getattr(profile, "coordinate_name", "")).startswith("axial")
    x_label = "Axial position (m)" if is_axial else "Time (s)"

    panels: list[tuple[str, str, dict[str, np.ndarray] | np.ndarray]] = []
    panels.append(
        (
            "Surface coverages",
            "Surface coverage",
            {name: coverages[:, idx] for idx, name in enumerate(surface_species)},
        )
    )
    source = profile.molar_flows if has_flows else profile.molar_amounts
    if source is not None:
        values = np.asarray(source, dtype=float)
        totals = values.sum(axis=1, keepdims=True)
        fractions = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0.0)
        panels.append(
            (
                "Gas mole fractions",
                "Gas mole fraction",
                {name: fractions[:, idx] for idx, name in enumerate(gas_species)},
            )
        )
        panels.append(
            (
                "Molar flows" if has_flows else "Molar amounts",
                "Molar flow (mol/s)" if has_flows else "Molar amount (mol)",
                {name: values[:, idx] for idx, name in enumerate(gas_species)},
            )
        )
    if temperatures is not None:
        panels.append(("Gas temperature", "Temperature (K)", np.asarray(temperatures, dtype=float)))
    if pressure is not None:
        panels.append(("Pressure", "Pressure", np.asarray(pressure, dtype=float)))
    if volumetric is not None:
        panels.append(
            (
                "Volumetric flow",
                r"Volumetric flow (m$^3$ s$^{-1}$)",
                np.asarray(volumetric, dtype=float),
            )
        )

    theme = configure_matplotlib()
    ncols = 2 if len(panels) > 1 else 1
    nrows = ceil(len(panels) / ncols)
    fig, axes = _plt().subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), layout="constrained", squeeze=False
    )
    flat = list(axes.ravel())
    from hetkin.plots.style import place_legend

    for ax, (panel_title, y_label, data) in zip(flat, panels, strict=False):
        if isinstance(data, dict):
            for label, values in data.items():
                ax.plot(coordinate, values, label=label, lw=1.6)
            place_legend(ax)
        else:
            ax.plot(coordinate, data, lw=1.6, color=theme.negative_color)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(panel_title)
    for ax in flat[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle("Reactor profile")
    return _save(fig, filepath)


def plot_cstr_dynamics(
    profile: ReactorProfile,
    *,
    species: tuple[str, ...] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Coverage time series of a CSTR/batch profile (coordinate = time).

    Pass ``species`` to restrict the plotted surface species.
    """

    configure_matplotlib()
    time = np.asarray(profile.coordinate, dtype=float)
    coverages = np.asarray(profile.surface_coverages, dtype=float)
    labels = list(profile.surface_species)
    if species is not None:
        missing = [s for s in species if s not in labels]
        if missing:
            raise ValueError(f"unknown surface species: {missing}")
        indices = [labels.index(s) for s in species]
        plot_labels = list(species)
        data = coverages[:, indices]
    else:
        plot_labels = labels
        data = coverages

    from hetkin.plots.style import place_legend

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    for idx, name in enumerate(plot_labels):
        ax.plot(time, data[:, idx], label=name, lw=1.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Surface coverage")
    ax.set_title("CSTR/batch dynamics")
    place_legend(ax)
    return _save(fig, filepath)


def plot_reactor_performance(
    coordinate: Sequence[float],
    *,
    conversion: Mapping[str, Sequence[float]],
    selectivity: Mapping[str, Sequence[float]] | None = None,
    yield_values: Mapping[str, Sequence[float]] | None = None,
    coordinate_label: str = "Reactor coordinate",
    coordinate_unit: str | None = None,
    basis: str | Mapping[str, str] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Conversion/selectivity/yield from an explicitly declared material basis.

    Legacy calls remain valid; when ``basis`` is omitted the figure states that
    the basis was not supplied rather than implying a particular definition.
    """
    from hetkin.plots.style import place_legend

    configure_matplotlib()
    x = np.asarray(coordinate, dtype=float)
    panels = [("Conversion", conversion)]
    if selectivity:
        panels.append(("Selectivity", selectivity))
    if yield_values:
        panels.append(("Yield", yield_values))
    if not conversion:
        raise ValueError("conversion must contain an explicitly computed series")
    fig, axes = _plt().subplots(
        1,
        len(panels),
        figsize=(min(14.0, max(6.2, 4.6 * len(panels))), 4.4),
        layout="constrained",
        squeeze=False,
    )
    x_label = coordinate_label + (f" ({coordinate_unit})" if coordinate_unit else "")
    if isinstance(basis, Mapping):
        basis_text = "; ".join(f"{key}: {value}" for key, value in sorted(basis.items()))
    else:
        basis_text = str(basis) if basis else "basis not supplied (caller-computed fractions)"
    for ax, (title, series) in zip(axes.ravel(), panels, strict=True):
        all_values: list[np.ndarray] = []
        for label, values in series.items():
            array = np.asarray(values, dtype=float)
            if array.shape != x.shape:
                raise ValueError(f"performance series {label!r} must align with coordinate")
            all_values.append(array)
            ax.plot(x, array, label=label, lw=1.6)
        combined = np.concatenate(all_values)
        finite = combined[np.isfinite(combined)]
        ax.set_xlabel(x_label)
        ax.set_ylabel("Fraction")
        if finite.size and float(np.min(finite)) < 0.25 and float(np.max(finite)) <= 1.0:
            ax.set_ylim(0.0, max(0.05, min(1.06, float(np.max(finite)) * 1.12)))
        elif finite.size and float(np.min(finite)) >= 0.0:
            span = max(0.05, float(np.max(finite) - np.min(finite)))
            lo = max(0.0, float(np.min(finite)) - 0.15 * span)
            hi = min(1.05, float(np.max(finite)) + 0.15 * span)
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(bottom=0.0)
        ax.set_title(title)
        place_legend(ax)
    fig.suptitle(f"Reactor performance — {basis_text}")
    return _save(fig, filepath)


def plot_reactor_flow_sankey(
    inlet: Mapping[str, float],
    outlet: Mapping[str, float],
    *,
    filepath: str | Path | None = None,
) -> Figure:
    """Compact flow Sankey from explicit inlet and outlet species flows."""
    from matplotlib.sankey import Sankey

    configure_matplotlib()
    species = tuple(dict.fromkeys((*inlet, *outlet)))
    flows = [
        _coerce_float(inlet.get(name, 0.0), field=f"inlet flow {name}") for name in species
    ] + [-_coerce_float(outlet.get(name, 0.0), field=f"outlet flow {name}") for name in species]
    if not any(abs(value) > 0.0 for value in flows):
        raise ValueError("Sankey requires at least one non-zero inlet or outlet flow")
    imbalance = sum(flows)
    if abs(imbalance) > 1.0e-10:
        flows.append(-imbalance)
        labels = (
            [f"{name} in" for name in species] + [f"{name} out" for name in species] + ["closure"]
        )
        orientations = [1] * len(species) + [-1] * len(species) + [0]
    else:
        labels = [f"{name} in" for name in species] + [f"{name} out" for name in species]
        orientations = [1] * len(species) + [-1] * len(species)
    fig, ax = _plt().subplots(figsize=(10.0, 5.5), layout="constrained")
    Sankey(ax=ax, scale=1.0 / max(abs(value) for value in flows), format="%.3g").add(
        flows=flows, labels=labels, orientations=orientations
    ).finish()
    ax.set_title("Reactor species-flow Sankey")
    return _save(fig, filepath)


def plot_reactor_mass_transfer_profile(
    profile: Any,
    *,
    species: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Plot coupled bulk/surface pressures, Carberry numbers, or effectiveness along bed."""
    from hetkin.plots.style import nature_figsize, place_legend

    configure_matplotlib()
    coord = np.asarray(profile.coordinate, dtype=float)
    gas_names = list(profile.gas_species)
    selected = gas_names if species is None else list(species)
    p_bulk = np.asarray(profile.bulk_pressures_bar, dtype=float)

    fig, axes = _plt().subplots(1, 2, figsize=nature_figsize(2, aspect=0.45), layout="constrained")
    ax_p, ax_diag = axes[0], axes[1]

    p_surf = getattr(profile, "surface_pressures_bar", None)
    if p_surf is None:
        p_surf = getattr(profile, "washcoat_surface_pressures_bar", None)

    for name in selected:
        idx = gas_names.index(name)
        line = ax_p.plot(coord, p_bulk[:, idx], lw=1.6, label=f"{name} (bulk)")
        if p_surf is not None:
            ps_arr = np.asarray(p_surf, dtype=float)
            ax_p.plot(
                coord,
                ps_arr[:, idx],
                lw=1.3,
                ls="--",
                color=line[0].get_color(),
                label=f"{name} (surf)",
            )
    ax_p.set_xlabel("Reactor coordinate")
    ax_p.set_ylabel("Partial pressure (bar)")
    ax_p.set_title("Bulk vs interfacial gas pressures")
    place_legend(ax_p)

    ca = getattr(profile, "carberry_numbers", None)
    eta = getattr(profile, "effectiveness_factors", None)
    flows = getattr(profile, "molar_flows", None)
    if ca is not None:
        ca_arr = np.asarray(ca, dtype=float)
        for name in selected:
            idx = gas_names.index(name)
            ax_diag.plot(coord, ca_arr[:, idx], lw=1.6, label=name)
        ax_diag.set_ylabel("Carberry number Ca")
        ax_diag.set_title("External film mass-transfer resistance")
    elif eta is not None:
        eta_arr = np.asarray(eta, dtype=float)
        for name in selected:
            idx = gas_names.index(name)
            ax_diag.plot(coord, eta_arr[:, idx], lw=1.6, label=name)
        ax_diag.set_ylabel(r"Effectiveness factor $\eta$")
        ax_diag.set_title("Intra-particle effectiveness along bed")
    elif flows is not None:
        fl_arr = np.asarray(flows, dtype=float)
        for name in selected:
            idx = gas_names.index(name)
            ax_diag.plot(coord, fl_arr[:, idx], lw=1.6, label=name)
        ax_diag.set_ylabel(r"Molar flow (mol s$^{-1}$)")
        ax_diag.set_title("Axially dispersed molar flow profile")
    ax_diag.set_xlabel("Reactor coordinate")
    place_legend(ax_diag)
    return _save(fig, filepath)


def plot_washcoat_effectiveness(
    profile: Any,
    *,
    species: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> Figure:
    """Plot 1D intra-particle reaction--diffusion pressures and coverages."""
    from hetkin.plots.style import nature_figsize, place_legend

    configure_matplotlib()
    r = np.asarray(profile.radius_m, dtype=float)
    r_max = max(float(np.max(r)), 1.0e-12)
    r_norm = r / r_max
    gas_names = list(profile.gas_species)
    selected = gas_names if species is None else list(species)
    pressures = np.asarray(profile.partial_pressures_bar, dtype=float)
    etas = np.asarray(profile.effectiveness_factors, dtype=float)
    coverages = np.asarray(profile.coverages, dtype=float)
    surf_names = list(profile.surface_species)

    fig, axes = _plt().subplots(1, 2, figsize=nature_figsize(2, aspect=0.45), layout="constrained")
    ax_p, ax_th = axes[0], axes[1]
    for name in selected:
        idx = gas_names.index(name)
        p_ext = max(float(pressures[-1, idx]), 1.0e-12)
        ax_p.plot(
            r_norm,
            pressures[:, idx] / p_ext,
            lw=1.6,
            label=f"{name} ($\\eta$={float(etas[idx]):.2f})",
        )
    ax_p.set_xlabel("Normalized radial coordinate $r / R$")
    ax_p.set_ylabel("Dimensionless pressure $p(r) / p(R)$")
    ax_p.set_title(f"Porous {profile.geometry} reaction-diffusion")
    place_legend(ax_p)

    for idx, name in enumerate(surf_names):
        ax_th.plot(r_norm, coverages[:, idx], lw=1.6, label=name)
    ax_th.set_xlabel("Normalized radial coordinate $r / R$")
    ax_th.set_ylabel("Surface coverage")
    ax_th.set_title("Intra-particle coverage profile")
    place_legend(ax_th)
    return _save(fig, filepath)
