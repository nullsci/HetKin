#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Execution-layer error types.

The execution layer is intentionally thin: it only accepts compile-layer
artifacts and orchestrates runtime calls. These errors therefore focus on
contract mismatches at the execution boundary, not schema validation or solver
internals.
"""

from __future__ import annotations

from hetkin.core.errors import HetKinError


class ExecutionError(HetKinError):
    """Base class for execution-layer contract failures.

    Rooted in :class:`~hetkin.core.errors.HetKinError` so every HetKin
    domain error shares one catchable base alongside the layer taxonomies.
    """


class UnsupportedCompiledProblemError(ExecutionError):
    """Raised when prepare_run() receives an unsupported compiled problem type."""


class FamilyMismatchError(ExecutionError):
    """Raised when a family-specific runner receives the wrong prepared family."""


class ModeMismatchError(ExecutionError):
    """Raised when a prepared run is executed with the wrong solve mode."""


class ExecutionOutputAdapterError(ExecutionError):
    """Raised when an execution result cannot be adapted into canonical outputs."""
