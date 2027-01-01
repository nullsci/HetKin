#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Shared save helpers for high-level plot modules.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from hetkin.plots.style import finalize_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def save_figure(
    fig: Figure,
    filepath: str | Path | None,
    *,
    dpi: int | None = None,
    transparent: bool = False,
) -> Figure:
    finalize_figure(fig)
    if filepath is None:
        return fig
    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if dpi is not None and output_path.suffix.lower() not in {".pdf", ".svg", ".eps", ".ps"}:
        fig.savefig(
            output_path,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor=fig.get_facecolor(),
            transparent=transparent,
            dpi=dpi,
        )
    else:
        fig.savefig(
            output_path,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor=fig.get_facecolor(),
            transparent=transparent,
        )
    return fig
