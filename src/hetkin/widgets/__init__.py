#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Interactive visualization widgets for HetKin (Panel/Bokeh-based).

Provides Jupyter-friendly and standalone-servable interactive viewers for
KMC lattice snapshots, descriptor-space volcano plots, and coverage/rate
time series.  All widgets degrade gracefully when Panel/Bokeh are not
installed: the module itself always imports, but widget constructors raise
a descriptive ``ImportError`` guiding the user to ``pip install hetkin[gui]``.
"""

from __future__ import annotations

from hetkin.widgets._compat import HAS_PANEL
from hetkin.widgets.dashboard import HetKinDashboard
from hetkin.widgets.lattice_viewer import LatticeViewer
from hetkin.widgets.timeseries_viewer import TimeseriesViewer
from hetkin.widgets.volcano_explorer import VolcanoExplorer

__all__ = [
    "HAS_PANEL",
    "HetKinDashboard",
    "LatticeViewer",
    "TimeseriesViewer",
    "VolcanoExplorer",
]
