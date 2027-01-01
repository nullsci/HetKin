#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Enforce JAX float64 (import side effect of the JAX-backed packages).
"""

from __future__ import annotations

import os
import sys
import warnings

_FALSE_VALUES = {"0", "false", "no", "off"}
_FLOAT32_REFUSED_MESSAGE = (
    "JAX_ENABLE_X64=0 is not supported: HetKin requires float64, and the flag was reset to 1."
)
_LATE_X64_MESSAGE = (
    "JAX was imported before HetKin with float64 disabled. HetKin requires float64 and "
    "enabled jax_enable_x64; import hetkin first or set JAX_ENABLE_X64=1 to avoid this warning."
)
_X64_UNAVAILABLE_MESSAGE = (
    "HetKin requires JAX float64 (jax_enable_x64), but it cannot be enabled in this "
    "process. Set JAX_ENABLE_X64=1 before importing JAX."
)


def ensure_jax_x64() -> bool:
    """Enable JAX float64 and report whether it is active.

    JAX reads ``JAX_ENABLE_X64`` when it is first imported, and the package root
    sets that default. The default has no effect when another module imported
    JAX first, so the flag is set again here as soon as a JAX-backed HetKin
    module is loaded. Importing this module runs the check.
    """

    requested_off = os.environ.get("JAX_ENABLE_X64", "").strip().lower() in _FALSE_VALUES
    os.environ["JAX_ENABLE_X64"] = "1"
    jax = sys.modules.get("jax")
    if jax is None:
        if requested_off:
            warnings.warn(_FLOAT32_REFUSED_MESSAGE, RuntimeWarning, stacklevel=3)
        return True
    if jax.config.jax_enable_x64:
        return True
    jax.config.update("jax_enable_x64", True)
    if jax.config.jax_enable_x64:
        warnings.warn(_LATE_X64_MESSAGE, RuntimeWarning, stacklevel=3)
        return True
    return False


if not ensure_jax_x64():
    raise RuntimeError(_X64_UNAVAILABLE_MESSAGE)
