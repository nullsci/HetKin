#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Combined interactive dashboard for HetKin execution results.

Assembles multiple widget viewers (lattice, volcano, time series) into a single
Panel ``Tabs`` layout that can be displayed in Jupyter or served standalone via
``panel serve``.
"""

from __future__ import annotations

# pyright: reportMissingImports=false
from typing import Any

from hetkin.widgets._compat import import_panel, require_panel


class HetKinDashboard:
    """Combined dashboard showing multiple viewers.

    Parameters
    ----------
    tabs:
        Ordered list of ``(title, panel_object)`` pairs to display.
    """

    def __init__(self, tabs: list[tuple[str, Any]] | None = None) -> None:
        require_panel()
        self._tabs: list[tuple[str, Any]] = tabs or []
        self._layout: Any | None = None

    # ------------------------------------------------------------------
    # Factory: build from an ExecutionResult
    # ------------------------------------------------------------------

    @classmethod
    def from_execution_result(cls, result: Any) -> HetKinDashboard:
        """Build a dashboard from a HetKin ``ExecutionResult``.

        Inspects the result type and constructs the appropriate viewer tabs:

        * **MeanfieldTransientResult** -> coverage time-series tab (+ rates).
        * **LatticeTrajectoryResult** -> coverage time-series tab.
        * Other result types -> minimal status tab.

        Parameters
        ----------
        result:
            Any HetKin ``ExecutionResult`` (mean-field steady-state, transient,
            reactor-profile, polarization, or lattice trajectory).

        Returns
        -------
        HetKinDashboard
        """
        require_panel()
        pn = import_panel()

        tabs: list[tuple[str, Any]] = []

        # Attempt transient viewer
        obs = getattr(result, "observables", None)

        if obs is not None and hasattr(obs, "times_s") and hasattr(obs, "surface_coverages"):
            from hetkin.widgets.timeseries_viewer import TimeseriesViewer

            times = list(obs.times_s)
            coverages = {str(k): list(v) for k, v in obs.surface_coverages.items()}
            secondary = None
            if hasattr(obs, "net_rates") and obs.net_rates:
                secondary = {str(k): list(v) for k, v in obs.net_rates.items()}
            viewer = TimeseriesViewer(
                times,
                coverages,
                ylabel="Coverage",
                secondary_data=secondary,
                secondary_ylabel="Net rate (1/s)",
            )
            tabs.append(("Coverage / Rates", viewer.panel()))

        elif obs is not None and hasattr(obs, "times_s") and hasattr(obs, "coverages"):
            # LatticeTrajectoryObservables
            from hetkin.widgets.timeseries_viewer import TimeseriesViewer

            times = list(obs.times_s)
            coverages = {str(k): list(v) for k, v in obs.coverages.items()}
            viewer = TimeseriesViewer(times, coverages, ylabel="Coverage")
            tabs.append(("Coverage", viewer.panel()))

        # Status summary tab (always)
        status_text = getattr(result, "status", None)
        status_value = getattr(status_text, "value", None)
        status_val = str(status_text if status_value is None else status_value)
        converged = getattr(result, "converged", None)
        status_md = (
            f"**Execution status:** {status_val}\n\n"
            f"**Converged:** {converged}\n\n"
            f"**Result type:** {type(result).__name__}"
        )
        tabs.append(("Status", pn.pane.Markdown(status_md, sizing_mode="stretch_width")))

        return cls(tabs=tabs)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> Any:
        pn = import_panel()

        pn.extension()
        if not self._tabs:
            return pn.pane.Markdown("*No data available for dashboard.*")
        tab_panel = pn.Tabs(*self._tabs, sizing_mode="stretch_width")
        return pn.Column(
            pn.pane.Markdown("# HetKin Dashboard"),
            tab_panel,
            sizing_mode="stretch_width",
        )

    def panel(self) -> Any:
        """Return the Panel layout."""
        if self._layout is None:
            self._layout = self._build()
        return self._layout

    def serve(self, port: int = 5006) -> None:
        """Launch a local Panel server on the given port.

        This is a blocking call.  In Jupyter notebooks, prefer
        ``.panel().servable()`` or ``.panel().show()`` instead.

        Parameters
        ----------
        port:
            TCP port for the Panel server (default ``5006``).
        """
        pn = import_panel()

        pn.serve(self.panel(), port=port, show=True, title="HetKin Dashboard")

    def _repr_html_(self) -> str:
        """Jupyter auto-display."""
        pn = import_panel()
        from io import StringIO

        pn.extension()
        layout = self.panel()
        buf = StringIO()
        layout.save(buf)
        return buf.getvalue()


__all__ = ["HetKinDashboard"]
