#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Electrochemistry plots: polarization curves, current decomposition,
Faradaic efficiency, and Tafel fit diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.core.units import ELEMENTARY_CHARGE_C
from hetkin.electrochem import PolarizationResult, TafelFitResult
from hetkin.plots.style import configure_matplotlib, place_legend, publication_style

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure as MatplotlibFigure


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="electrochemistry plots")


def _save(fig: MatplotlibFigure, filepath: str | Path | None) -> MatplotlibFigure:
    return save_figure(fig, filepath)


def plot_polarization(
    result: PolarizationResult,
    *,
    log_scale: bool = True,
    filepath: str | Path | None = None,
    title: str = "Polarization curve",
) -> MatplotlibFigure:
    """Plot :math:`|j|` (or j) vs. potential.

    With ``log_scale=True`` (default), the y-axis is :math:`|j|` on a log
    scale — this is the standard electrochemistry convention.
    """

    theme = configure_matplotlib()
    potentials = np.asarray(result.potentials)
    j = np.asarray(result.current_densities)

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    if log_scale:
        magnitude = np.abs(j)
        mask = np.isfinite(potentials) & np.isfinite(magnitude) & (magnitude > 0.0)
        if not bool(mask.any()):
            raise ValueError("log polarization plot requires a positive finite current")
        ax.semilogy(potentials[mask], magnitude[mask], "o-", color=theme.positive_color, lw=1.5)
        ax.set_ylabel(r"$|j|$ (A cm$^{-2}$)")
    else:
        ax.plot(potentials, j, "o-", color=theme.positive_color, lw=1.5)
        ax.axhline(0.0, color=theme.spine_color, lw=0.6)
        ax.set_ylabel(r"$j$ (A cm$^{-2}$)")
    ax.set_xlabel(r"Potential $U$ (V vs. reference)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
    return _save(fig, filepath)


def plot_tafel(
    result: PolarizationResult,
    fit: TafelFitResult,
    *,
    equilibrium_potential: float = 0.0,
    filepath: str | Path | None = None,
    title: str = "Tafel plot",
) -> MatplotlibFigure:
    """Overpotential vs. ``log10(|j|)`` with the linear Tafel fit overlaid."""

    theme = configure_matplotlib()
    eta = np.asarray(result.potentials, dtype=float) - float(equilibrium_potential)
    j = np.asarray(result.current_densities, dtype=float)
    abs_j = np.abs(j)
    mask = np.isfinite(eta) & np.isfinite(abs_j) & (abs_j > 0.0)
    if not bool(mask.any()):
        raise ValueError("Tafel plot requires at least one positive finite current")

    fig, ax = _plt().subplots(figsize=(5.6, 3.9), layout="constrained")
    ax.plot(np.log10(abs_j[mask]), eta[mask], "o", color=theme.positive_color, label="data")

    lo, hi = fit.eta_window
    win_mask = mask & (eta >= lo) & (eta <= hi)
    if int(win_mask.sum()) >= 2:
        log_j_sel = np.log10(abs_j[win_mask])
        # slope in V / dec
        slope_v = fit.tafel_slope_mV_per_dec / 1000.0
        intercept_v = eta[win_mask].mean() - slope_v * log_j_sel.mean()
        log_j_line = np.linspace(log_j_sel.min(), log_j_sel.max(), 50)
        ax.plot(
            log_j_line,
            slope_v * log_j_line + intercept_v,
            "--",
            color=theme.negative_color,
            lw=1.6,
            label=f"Tafel slope {fit.tafel_slope_mV_per_dec:.1f} mV/dec",
        )
    ax.set_xlabel(r"log$_{10}$ $|j|$ (A cm$^{-2}$)")
    ax.set_ylabel(r"Overpotential $\eta$ (V)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
    place_legend(ax)
    return _save(fig, filepath)


def plot_current_decomposition(
    potentials: Sequence[float],
    step_rates: Mapping[str, Sequence[float]],
    *,
    n_electrons: Mapping[str, int],
    site_density_per_cm2: float,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Per-step Faradaic current contributions from explicit rates and electron counts."""
    from hetkin.plots.style import place_legend

    theme = configure_matplotlib()
    u = np.asarray(potentials, dtype=float)
    if not step_rates:
        raise ValueError("step_rates must contain explicit elementary-step rates")
    if not np.isfinite(site_density_per_cm2) or float(site_density_per_cm2) <= 0.0:
        raise ValueError("site_density_per_cm2 must be positive and finite")
    elementary_charge = ELEMENTARY_CHARGE_C
    fig, ax = _plt().subplots(figsize=(7.6, 4.8), layout="constrained")
    total = np.zeros_like(u)
    for label, rates in step_rates.items():
        if label not in n_electrons:
            raise ValueError(f"missing electron count for step {label!r}")
        array = np.asarray(rates, dtype=float)
        if array.shape != u.shape:
            raise ValueError(f"rate series {label!r} must align with potentials")
        contribution = (
            -elementary_charge * float(site_density_per_cm2) * int(n_electrons[label]) * array
        )
        total += contribution
        ax.plot(u, contribution, label=label, lw=1.5)
    ax.plot(u, total, color=theme.text_color, lw=2.2, label="sum")
    ax.axhline(0.0, color=theme.spine_color, lw=0.8)
    ax.set_xlabel("Potential (V)")
    ax.set_ylabel("Current density (A cm$^{-2}$)")
    ax.set_title("Elementary-step current decomposition")
    place_legend(ax)
    return _save(fig, filepath)


def plot_faradaic_efficiency(
    potentials: Sequence[float],
    product_currents: Mapping[str, Sequence[float]],
    *,
    current_convention: Literal["absolute", "signed"] = "absolute",
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Faradaic efficiencies from explicit product partial currents.

    ``absolute`` (default) normalizes ``abs(j_product)`` by the sum of absolute
    product currents. ``signed`` preserves current signs and normalizes by the
    signed total. Points whose denominator is zero are undefined and are shown
    as gaps, never as zero efficiency.
    """
    from hetkin.plots.style import place_legend

    theme = configure_matplotlib()
    u = np.asarray(potentials, dtype=float)
    raw_arrays = {
        label: np.asarray(values, dtype=float) for label, values in product_currents.items()
    }
    if current_convention not in {"absolute", "signed"}:
        raise ValueError("current_convention must be 'absolute' or 'signed'")
    arrays = (
        {label: np.abs(values) for label, values in raw_arrays.items()}
        if current_convention == "absolute"
        else raw_arrays
    )
    if not arrays:
        raise ValueError("product_currents must contain at least one product")
    if any(array.shape != u.shape for array in arrays.values()):
        raise ValueError("every product-current series must align with potentials")
    total = np.sum(list(arrays.values()), axis=0)
    defined = np.isfinite(total) & (np.abs(total) > np.finfo(float).tiny)
    fig, ax = _plt().subplots(figsize=(7.3, 4.7), layout="constrained")
    for label, array in arrays.items():
        efficiency = np.full_like(array, np.nan, dtype=float)
        np.divide(array, total, out=efficiency, where=defined)
        ax.plot(u, efficiency, label=label, lw=1.7)
    if np.any(~defined):
        ax.scatter(
            u[~defined],
            np.zeros(np.count_nonzero(~defined)),
            marker="x",
            color=theme.negative_color,
            label="undefined (zero total current)",
            zorder=4,
        )
    if current_convention == "absolute":
        ax.set_ylim(0.0, 1.02)
    else:
        finite_efficiencies: list[np.ndarray] = []
        for line in ax.lines:
            values = np.asarray(line.get_ydata(), dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                finite_efficiencies.append(finite)
        if finite_efficiencies:
            bound = max(1.0, float(np.max(np.abs(np.concatenate(finite_efficiencies)))))
            ax.set_ylim(-1.05 * bound, 1.05 * bound)
        ax.axhline(0.0, color=theme.spine_color, linewidth=0.8)
    ax.set_xlabel("Potential (V)")
    ax.set_ylabel("Faradaic efficiency")
    ax.set_title(f"Product Faradaic efficiency — {current_convention} current convention")
    place_legend(ax)
    return _save(fig, filepath)


def plot_tafel_diagnostics(
    potentials: Sequence[float],
    current_densities: Sequence[float],
    *,
    slope_mV_per_dec: float,
    equilibrium_potential: float = 0.0,
    eta_window: tuple[float, float] | None = None,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Tafel fit and residual panel from explicit fit metadata."""
    theme = configure_matplotlib()
    u = np.asarray(potentials, dtype=float)
    current = np.asarray(current_densities, dtype=float)
    eta = u - float(equilibrium_potential)
    mask = np.isfinite(eta) & np.isfinite(current) & (np.abs(current) > 0.0)
    if eta_window is not None:
        mask &= (eta >= eta_window[0]) & (eta <= eta_window[1])
    if int(mask.sum()) < 2:
        raise ValueError("Tafel diagnostics need at least two valid points in the fit window")
    log_j = np.log10(np.abs(current[mask]))
    eta_fit = eta[mask]
    slope = float(slope_mV_per_dec) / 1000.0
    intercept = float(np.mean(eta_fit - slope * log_j))
    predicted = slope * log_j + intercept
    residual = eta_fit - predicted
    fig, axes = _plt().subplots(1, 2, figsize=(11.0, 4.5), layout="constrained")
    axes[0].plot(log_j, eta_fit, "o", label="data")
    order = np.argsort(log_j)
    axes[0].plot(log_j[order], predicted[order], "--", label=f"{slope_mV_per_dec:.1f} mV/dec")
    axes[0].set_xlabel("log$_{10}|j|$")
    axes[0].set_ylabel("Overpotential (V)")
    axes[0].set_title("Tafel fit")
    place_legend(axes[0])
    axes[1].plot(log_j, residual, "o-")
    axes[1].axhline(0.0, color=theme.spine_color, ls="--", lw=0.8)
    axes[1].set_xlabel("log$_{10}|j|$")
    axes[1].set_ylabel("Fit residual (V)")
    axes[1].set_title("Tafel residuals")
    return _save(fig, filepath)


def plot_boundary_layer_profile(
    solution: Any,
    *,
    species: Sequence[str] | None = None,
    time_index: int = -1,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Plot 1D electrolyte boundary-layer concentration profiles in Nature style."""
    from hetkin.plots.style import nature_figsize, place_legend

    configure_matplotlib()
    grid_um = np.asarray(solution.grid, dtype=float) * 1.0e6
    sp_names = list(getattr(solution, "bl_species", getattr(solution, "species", ())))
    concs = np.asarray(solution.concentrations, dtype=float)
    prof = concs[int(time_index)] if concs.ndim == 3 else concs
    selected = list(sp_names) if species is None else list(species)
    has_ts = (
        concs.ndim == 3 and getattr(solution, "times", None) is not None and len(solution.times) > 1
    )

    if has_ts:
        fig, axes = _plt().subplots(
            1, 2, figsize=nature_figsize(2, aspect=0.45), layout="constrained"
        )
        ax_prof, ax_ts = axes[0], axes[1]
    else:
        fig, ax_prof = _plt().subplots(
            1, 1, figsize=nature_figsize(1, aspect=0.78), layout="constrained"
        )
        ax_ts = None

    for name in selected:
        idx = sp_names.index(name)
        ax_prof.plot(grid_um, prof[:, idx], lw=1.6, label=name)
    ax_prof.set_xlabel(r"Distance from electrode $x$ ($\mu$m)")
    ax_prof.set_ylabel(r"Concentration $c_i$ (mol m$^{-3}$)")
    ax_prof.set_title("Boundary-layer concentration profile")
    place_legend(ax_prof)

    if ax_ts is not None:
        times = np.asarray(solution.times, dtype=float)
        for name in selected:
            idx = sp_names.index(name)
            ax_ts.plot(times, concs[:, 0, idx], lw=1.6, label=f"{name}(0)")
        ax_ts.set_xlabel("Time (s)")
        ax_ts.set_ylabel(r"Surface concentration $c_i(0)$ (mol m$^{-3}$)")
        ax_ts.set_title("Interfacial concentration transient")
        place_legend(ax_ts)
    return _save(fig, filepath)


def plot_coupled_polarization(
    result: Any,
    *,
    species: Sequence[str] | None = None,
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Plot coupled diffusion--kinetics polarization and surface depletion."""
    from hetkin.plots.style import nature_figsize, place_legend

    theme = configure_matplotlib()
    potentials = np.asarray(result.potentials, dtype=float)
    j_coupled = np.asarray(result.current_densities, dtype=float) * 1.0e3
    j_kinetic = np.asarray(result.kinetic_current_densities, dtype=float) * 1.0e3
    limits = getattr(result, "limiting_current_densities", {}) or {}
    surf_concs = getattr(result, "surface_concentrations", {}) or {}

    fig, axes = _plt().subplots(1, 2, figsize=nature_figsize(2, aspect=0.45), layout="constrained")
    ax_j, ax_c = axes[0], axes[1]
    ax_j.plot(potentials, j_coupled, lw=1.8, color=theme.positive_color, label="Coupled")
    ax_j.plot(
        potentials,
        j_kinetic,
        lw=1.4,
        ls="--",
        color=theme.text_color,
        label="Kinetic (bulk $c_0$)",
    )
    for label, j_lim in limits.items():
        ax_j.axhline(
            float(j_lim) * 1.0e3,
            ls=":",
            lw=1.1,
            color=theme.negative_color,
            label=f"$j_{{\\mathrm{{lim}}}}$ ({label})",
        )
    ax_j.axhline(0.0, color=theme.spine_color, lw=0.7)
    ax_j.set_xlabel("Potential (V vs SHE)")
    ax_j.set_ylabel(r"Current density $j$ (mA cm$^{-2}$)")
    ax_j.set_title("Transport-coupled polarization curve")
    place_legend(ax_j)

    selected = list(surf_concs) if species is None else [s for s in species if s in surf_concs]
    for name in selected:
        ax_c.plot(potentials, np.asarray(surf_concs[name], dtype=float), lw=1.6, label=name)
    if getattr(result, "local_ph", None) is not None and ax_c.lines:
        ax_ph = ax_c.twinx()
        ax_ph.plot(
            potentials,
            np.asarray(result.local_ph, dtype=float),
            lw=1.3,
            ls="-.",
            color=theme.negative_color,
            label="Interfacial pH",
        )
        ax_ph.set_ylabel("Interfacial pH")
    ax_c.set_xlabel("Potential (V vs SHE)")
    ax_c.set_ylabel(r"Surface concentration $c_i(0)$ (mol m$^{-3}$)")
    ax_c.set_title("Interfacial concentrations & local pH")
    place_legend(ax_c)
    return _save(fig, filepath)


def plot_edl_profile(
    solution: Any,
    *,
    species: Sequence[str] | None = None,
    time_index: int = -1,
    title: str = "Electrical double layer & GMPNP profile",
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Plot 1D GMPNP EDL potential, concentrations/steric packing, and local pH."""
    # Local style context: identical rcParams to configure_matplotlib() during
    # figure creation and saving, but the caller's rcParams are restored after.
    with publication_style() as theme:
        sol = getattr(solution, "steady_solution", solution)
        grid_m = np.asarray(sol.grid, dtype=float)
        x_nm = np.maximum(grid_m * 1.0e9, 1.0e-2)
        concs_raw = np.asarray(sol.concentrations, dtype=float)
        concs = concs_raw[time_index] if concs_raw.ndim == 3 else concs_raw

        phi_raw = getattr(sol, "potentials_v", None)
        if phi_raw is None:
            raise ValueError(
                "solution does not contain electrostatic potential profile `potentials_v`"
            )
        phi_arr = np.asarray(phi_raw, dtype=float)
        phi = phi_arr[time_index] if phi_arr.ndim == 2 else phi_arr

        raw_sp = getattr(sol, "bl_species", None) or getattr(sol, "species", None) or ()
        sp_names = tuple(str(name) for name in raw_sp)
        selected = tuple(species) if species is not None else sp_names

        fig, axes = _plt().subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
        ax_phi, ax_conc, ax_ph = axes

        # Panel (a): Potential & Stern screening
        ax_phi.plot(x_nm, phi, color="#0072B2", lw=2.0, label=r"$\phi(x)$")
        phi_ohp = getattr(sol, "phi_ohp_v", None)
        if phi_ohp is not None:
            ohp_val = float(np.asarray(phi_ohp).flat[time_index])
            ax_phi.axhline(
                ohp_val,
                color="#D55E00",
                ls="--",
                lw=1.1,
                label=rf"$\phi_{{\mathrm{{OHP}}}} = {ohp_val:+.3f}\ \mathrm{{V}}$",
            )
        ax_phi.axhline(0.0, color=theme.spine_color, lw=0.7, ls=":")
        ax_phi.set_xscale("log")
        ax_phi.set_xlabel("Distance from OHP $x$ (nm)")
        ax_phi.set_ylabel(r"Electrostatic potential $\phi(x)$ (V)")
        ax_phi.set_title("(a) EDL potential profile")
        ax_phi.grid(True, which="both", ls="--", lw=0.4, alpha=0.35)
        place_legend(ax_phi)

        # Panel (b): Ion concentrations + Bikerman steric fraction
        for sp in selected:
            if sp in sp_names:
                idx = sp_names.index(sp)
                ax_conc.plot(x_nm, np.maximum(concs[:, idx], 1.0e-12), lw=1.7, label=sp)
        ax_conc.set_xscale("log")
        ax_conc.set_yscale("log")
        ax_conc.set_xlabel("Distance from OHP $x$ (nm)")
        ax_conc.set_ylabel(r"Concentration $c_i(x)$ (mol m$^{-3}$)")
        ax_conc.set_title("(b) EDL ions & steric packing")
        ax_conc.grid(True, which="both", ls="--", lw=0.4, alpha=0.35)
        steric_raw = getattr(sol, "steric_fraction", None)
        if steric_raw is not None:
            s_arr = np.asarray(steric_raw, dtype=float)
            s_prof = s_arr[time_index] if s_arr.ndim == 2 else s_arr
            ax_st = ax_conc.twinx()
            ax_st.plot(
                x_nm,
                s_prof,
                color=theme.spine_color,
                ls="-.",
                lw=1.3,
                label=r"$\phi_{\mathrm{steric}}$",
            )
            ax_st.set_ylim(0.0, 1.05)
            ax_st.set_ylabel(r"Steric fraction $\phi_{\mathrm{steric}}$")
        place_legend(ax_conc)

        # Panel (c): Local pH or screening diagnostic
        if "OH-" in sp_names:
            oh_idx = sp_names.index("OH-")
            local_ph = 14.0 + np.log10(np.maximum(concs[:, oh_idx] / 1000.0, 1.0e-14))
            ax_ph.plot(x_nm, local_ph, color="#009E73", lw=2.0, label="Local pH (OH$^-$)")
            ax_ph.set_ylabel("Local pH")
            ax_ph.set_title("(c) Microenvironment pH(x)")
        elif "H+" in sp_names:
            h_idx = sp_names.index("H+")
            local_ph = -np.log10(np.maximum(concs[:, h_idx] / 1000.0, 1.0e-14))
            ax_ph.plot(x_nm, local_ph, color="#009E73", lw=2.0, label="Local pH (H$^+$)")
            ax_ph.set_ylabel("Local pH")
            ax_ph.set_title("(c) Microenvironment pH(x)")
        else:
            denom = max(abs(float(phi[0])), 1.0e-9)
            ax_ph.plot(x_nm, np.abs(phi) / denom, color="#CC79A7", lw=2.0, label=r"$|\phi/\phi_0|$")
            ax_ph.set_ylabel(r"Normalized potential $|\phi(x)/\phi(0)|$")
            ax_ph.set_title("(c) Diffuse-layer decay")
        ax_ph.set_xscale("log")
        ax_ph.set_xlabel("Distance from OHP $x$ (nm)")
        ax_ph.grid(True, which="both", ls="--", lw=0.4, alpha=0.35)
        place_legend(ax_ph)

        fig.suptitle(title, fontsize=11)
        return _save(fig, filepath)


def plot_apparent_reaction_orders(
    result: PolarizationResult,
    *,
    title: str = "Potential-dependent apparent reaction orders",
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Plot gas-species and pH reaction orders versus electrode potential."""
    from hetkin.plots.style import nature_figsize, place_legend

    orders = getattr(result, "reaction_orders", None) or {}
    ph_order = getattr(result, "ph_reaction_order", None)
    if not orders and ph_order is None:
        raise ValueError("PolarizationResult contains no reaction_orders or ph_reaction_order")
    theme = configure_matplotlib()
    potentials = np.asarray(result.potentials, dtype=float)
    fig, ax = _plt().subplots(1, 1, figsize=nature_figsize(1, aspect=0.78), layout="constrained")
    for label, vals in orders.items():
        ax.plot(potentials, np.asarray(vals, dtype=float), lw=1.7, label=f"$\\alpha_{{{label}}}$")
    if ph_order is not None:
        ax.plot(
            potentials,
            np.asarray(ph_order, dtype=float),
            lw=1.7,
            ls="--",
            color=theme.negative_color,
            label=r"$\partial\ln|j|/\partial\,\mathrm{pH}$",
        )
    ax.axhline(0.0, color=theme.spine_color, ls=":", lw=0.8)
    ax.set_xlabel("Potential (V)")
    ax.set_ylabel("Apparent reaction order")
    ax.set_title(title)
    place_legend(ax)
    return _save(fig, filepath)


def plot_polarization_drc(
    result: PolarizationResult,
    *,
    threshold: float = 1.0e-2,
    title: str = "Potential-dependent Degree of Rate Control",
    filepath: str | Path | None = None,
) -> MatplotlibFigure:
    """Plot elementary-step Campbell DRC curves across the polarization sweep."""
    from hetkin.plots.style import nature_figsize, place_legend

    drc_map = getattr(result, "drc", None)
    if not drc_map:
        raise ValueError("PolarizationResult contains no potential-dependent DRC values")
    theme = configure_matplotlib()
    potentials = np.asarray(result.potentials, dtype=float)
    fig, ax = _plt().subplots(1, 1, figsize=nature_figsize(1, aspect=0.78), layout="constrained")
    plotted = False
    for label, vals in drc_map.items():
        arr = np.asarray(vals, dtype=float)
        if float(np.max(np.abs(arr))) >= float(threshold):
            ax.plot(potentials, arr, lw=1.7, label=label)
            plotted = True
    if not plotted:
        for label, vals in list(drc_map.items())[:5]:
            ax.plot(potentials, np.asarray(vals, dtype=float), lw=1.4, label=label)
    ax.axhline(0.0, color=theme.spine_color, ls=":", lw=0.8)
    ax.axhline(1.0, color=theme.spine_color, ls="--", lw=0.7, alpha=0.6)
    ax.set_xlabel("Potential (V)")
    ax.set_ylabel(r"Campbell DRC $X_{\mathrm{RC},i}$")
    ax.set_title(title)
    place_legend(ax)
    return _save(fig, filepath)
