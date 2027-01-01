#!/usr/bin/env python3
"""Thermodynamic consistency report visualization."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hetkin.plots.style import add_empty_state, configure_matplotlib, make_figure

from ._save import save_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from hetkin.analysis.consistency import ConsistencyReport


def plot_consistency_report(
    report: ConsistencyReport, *, filepath: str | Path | None = None
) -> Figure:
    """Cycle-closure deviations and detailed-balance kinetic/thermo parity."""
    theme = configure_matplotlib()
    fig, raw_axes = make_figure(nrows=1, ncols=2, panel_width=5.2)
    axes = np.asarray(raw_axes).ravel()
    cycles = report.cycle_violations
    if cycles:
        labels = [" + ".join(item.cycle_reactions) for item in cycles]
        axes[0].barh(
            range(len(cycles)), [item.deviation_ev for item in cycles], color=theme.negative_color
        )
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Cycle deviation (eV)")
    else:
        add_empty_state(axes[0], "No cycle violations")
    axes[0].set_title("Free-energy cycle closure")
    violations = report.detailed_balance_violations
    if violations:
        kinetic = np.asarray([item.keq_kinetic for item in violations], dtype=float)
        thermo = np.asarray([item.keq_thermodynamic for item in violations], dtype=float)
        positive = (kinetic > 0) & (thermo > 0) & np.isfinite(kinetic) & np.isfinite(thermo)
        axes[1].loglog(thermo[positive], kinetic[positive], "o", color=theme.negative_color)
        if positive.any():
            lo = min(thermo[positive].min(), kinetic[positive].min())
            hi = max(thermo[positive].max(), kinetic[positive].max())
            axes[1].plot([lo, hi], [lo, hi], "--", color=theme.spine_color)
        for item, x, y in zip(violations, thermo, kinetic, strict=True):
            if x > 0 and y > 0 and np.isfinite(x) and np.isfinite(y):
                axes[1].annotate(
                    item.reaction_label,
                    (x, y),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
        axes[1].set_xlabel("Thermodynamic $K_{eq}$")
        axes[1].set_ylabel("Kinetic $K_{eq}$")
    else:
        add_empty_state(axes[1], "No detailed-balance violations")
    axes[1].set_title("Detailed balance")
    fig.suptitle("Thermodynamic consistency: " + ("PASS" if report.is_consistent else "VIOLATIONS"))
    return save_figure(fig, filepath)


__all__ = ["plot_consistency_report"]
