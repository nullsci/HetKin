#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Result objects returned by the new modeling APIs.
"""

from dataclasses import dataclass, field


@dataclass(slots=True)
class MicrokineticSteadyStateResult:
    """Steady-state solution container returned by public mean-field APIs.

    ``residual_norm`` is optional to keep older compatibility call sites stable
    while exposing the convergence diagnostic needed by the execution layer.
    """

    converged: bool
    coverages: dict[str, float] = field(default_factory=dict)
    net_rates: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    residual_norm: float | None = None
    dynamically_stable: bool | None = None
    leading_jacobian_eigenvalue: float | None = None
    jacobian_condition_number: float | None = None
    jacobian_rank: int | None = None


SteadyStateResult = MicrokineticSteadyStateResult
