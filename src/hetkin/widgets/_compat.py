#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Shared Panel/Bokeh availability check for widgets.
"""

from __future__ import annotations

# Optional GUI dependencies deliberately remain outside the base installation.
# pyright: reportMissingImports=false
from importlib.util import find_spec
from typing import Any, Final

from hetkin._optional_deps import require_optional_module


def _panel_available() -> bool:
    return find_spec("panel") is not None and find_spec("bokeh") is not None


HAS_PANEL: Final = _panel_available()

_INSTALL_MSG = (
    "Interactive widgets require Panel and Bokeh.  Install them with:  pip install hetkin[gui]"
)


def require_panel() -> None:
    """Raise ``ImportError`` with install instructions when Panel is missing."""
    if not HAS_PANEL:
        raise ImportError(_INSTALL_MSG)


def import_panel() -> Any:
    """Lazily import ``panel`` for interactive GUI widgets."""
    require_panel()
    return require_optional_module("panel", extra="gui", feature="HetKin interactive widgets")


def import_bokeh_models() -> Any:
    """Lazily import ``bokeh.models`` for interactive GUI widgets."""
    require_panel()
    return require_optional_module(
        "bokeh.models", extra="gui", feature="HetKin interactive widgets"
    )


def import_bokeh_plotting() -> Any:
    """Lazily import ``bokeh.plotting`` for interactive GUI widgets."""
    require_panel()
    return require_optional_module(
        "bokeh.plotting", extra="gui", feature="HetKin interactive widgets"
    )
