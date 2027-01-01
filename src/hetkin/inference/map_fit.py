"""Reusable deterministic MAP optimization utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]

ArrayObjective = Callable[[np.ndarray], float]
ArrayGradient = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MAPOptimizationResult:
    """Stable, serializable optimizer diagnostics."""

    x: np.ndarray
    objective: float
    converged: bool
    method: str
    n_iterations: int
    n_function_evals: int
    message: str
    starts: tuple[dict[str, object], ...] = ()
    diagnostics: dict[str, object] = field(default_factory=dict)

    @property
    def parameters(self) -> np.ndarray:
        return self.x


def _finite_difference_gradient(
    objective: ArrayObjective, x: np.ndarray, step: float
) -> np.ndarray:
    result = np.empty_like(x, dtype=float)
    for i in range(x.size):
        delta = np.zeros_like(x)
        delta[i] = step * max(1.0, abs(x[i]))
        result[i] = (objective(x + delta) - objective(x - delta)) / (2.0 * delta[i])
    return result


def check_gradient(
    objective: ArrayObjective,
    gradient: ArrayGradient,
    x: np.ndarray,
    *,
    step: float = 1.0e-6,
) -> dict[str, object]:
    """Compare an analytic gradient with a central finite difference."""
    analytic = np.asarray(gradient(np.asarray(x, dtype=float)), dtype=float)
    finite = _finite_difference_gradient(objective, np.asarray(x, dtype=float), step)
    difference = analytic - finite
    return {
        "analytic": analytic.tolist(),
        "finite_difference": finite.tolist(),
        "max_abs_error": float(np.max(np.abs(difference))) if difference.size else 0.0,
        "relative_error": float(
            np.linalg.norm(difference)
            / max(np.linalg.norm(analytic), np.linalg.norm(finite), 1e-15)
        ),
    }


def check_hessian(matrix: np.ndarray) -> dict[str, object]:
    """Report symmetry and spectrum diagnostics for a Hessian matrix."""
    raw = np.asarray(matrix, dtype=float)
    symmetric = 0.5 * (raw + raw.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    return {
        "symmetry_error": float(np.max(np.abs(raw - raw.T))) if raw.size else 0.0,
        "eigenvalues": eigenvalues.tolist(),
        "positive_semidefinite": bool(np.all(eigenvalues >= -1.0e-8)),
    }


def optimize_map(
    objective: ArrayObjective,
    x0: np.ndarray,
    *,
    gradient: ArrayGradient | None = None,
    bounds: tuple[tuple[float | None, float | None], ...] | None = None,
    starts: tuple[np.ndarray, ...] | list[np.ndarray] = (),
    n_starts: int = 1,
    start_scale: float = 1.0,
    adam_steps: int = 0,
    adam_learning_rate: float = 1.0e-2,
    maxiter: int = 200,
    max_fun: int | None = None,
    method: str = "L-BFGS-B",
    seed: int = 0,
    callback: Callable[[dict[str, object]], None] | None = None,
    hessian: Callable[[np.ndarray], np.ndarray] | None = None,
) -> MAPOptimizationResult:
    """Optimize an objective with optional Adam warm-up and deterministic starts.

    The callback receives checkpoint metadata (stage, iteration, objective,
    gradient norm, and seed).  ``method='gauss-newton'`` is accepted as an alias
    and uses L-BFGS-B after the warm-up; callers may provide a Hessian for checks.
    ``max_fun`` caps the total objective evaluations of the L-BFGS-B refinement
    (scipy's ``maxfun``; the default keeps scipy's unbounded 15000, which is
    pathologically slow when objective evaluations involve stiff steady-state
    solves that occasionally fail their line-search points).
    """

    if adam_steps < 0 or maxiter < 1 or n_starts < 1 or start_scale < 0.0:
        raise ValueError(
            "adam_steps/maxiter/n_starts must be positive and start_scale must be nonnegative"
        )
    candidates = [np.asarray(x0, dtype=float).copy()]
    if n_starts > 1:
        rng = np.random.default_rng(seed)
        candidates.extend(
            np.asarray(x0, dtype=float).copy() + start_scale * rng.normal(size=np.asarray(x0).size)
            for _ in range(n_starts - 1)
        )
    candidates.extend(np.asarray(value, dtype=float).copy() for value in starts)
    if not candidates:
        raise ValueError("at least one starting point is required")
    records: list[dict[str, object]] = []
    best: MAPOptimizationResult | None = None

    def eval_gradient(x: np.ndarray) -> np.ndarray:
        return np.asarray(
            (
                gradient(x)
                if gradient is not None
                else _finite_difference_gradient(objective, x, 1e-6)
            ),
            dtype=float,
        )

    for start_index, start in enumerate(candidates):
        x = start.copy()
        if bounds is not None:
            for i, bound in enumerate(bounds):
                lo, hi = bound
                if lo is not None:
                    x[i] = max(x[i], lo)
                if hi is not None:
                    x[i] = min(x[i], hi)
        if adam_steps:
            m = np.zeros_like(x)
            v = np.zeros_like(x)
            beta1, beta2 = 0.9, 0.999
            for iteration in range(1, adam_steps + 1):
                grad = eval_gradient(x)
                m = beta1 * m + (1.0 - beta1) * grad
                v = beta2 * v + (1.0 - beta2) * grad * grad
                step = (
                    adam_learning_rate
                    * (m / (1.0 - beta1**iteration))
                    / (np.sqrt(v / (1.0 - beta2**iteration)) + 1e-8)
                )
                x -= step
                if bounds is not None:
                    for i, bound in enumerate(bounds):
                        lo, hi = bound
                        if lo is not None:
                            x[i] = max(x[i], lo)
                        if hi is not None:
                            x[i] = min(x[i], hi)
                if callback is not None:
                    callback(
                        {
                            "stage": "adam",
                            "start": start_index,
                            "iteration": iteration,
                            "objective": float(objective(x)),
                            "gradient_norm": float(np.linalg.norm(grad)),
                            "seed": seed,
                        }
                    )

        scipy_method = "L-BFGS-B" if method.lower() in {"gauss-newton", "gn"} else method
        scipy_options: dict[str, int] = {"maxiter": maxiter}
        if max_fun is not None:
            scipy_options["maxfun"] = int(max_fun)
        iteration_counter = [0]

        def scipy_callback(
            value: np.ndarray,
            *,
            _start_index: int = start_index,
            _iteration_counter: list[int] = iteration_counter,
        ) -> None:
            _iteration_counter[0] += 1
            if callback is not None:
                callback(
                    {
                        "stage": "refine",
                        "start": _start_index,
                        "iteration": _iteration_counter[0],
                        "objective": float(objective(value)),
                        "gradient_norm": float(np.linalg.norm(eval_gradient(value))),
                        "seed": seed,
                    }
                )

        result = minimize(
            objective,
            x,
            jac=eval_gradient,
            bounds=bounds,
            method=scipy_method,
            options=scipy_options,
            callback=scipy_callback if callback is not None else None,
        )
        candidate = MAPOptimizationResult(
            x=np.asarray(result.x, dtype=float),
            objective=float(result.fun),
            converged=bool(result.success),
            method=str(method),
            n_iterations=int(getattr(result, "nit", 0)),
            n_function_evals=int(getattr(result, "nfev", 0)),
            message=str(result.message),
            starts=tuple(records),
        )
        records.append(
            {
                "start": start_index,
                "objective": candidate.objective,
                "converged": candidate.converged,
                "message": candidate.message,
            }
        )
        if best is None or candidate.objective < best.objective:
            best = candidate

    assert best is not None
    gradient_norm = float(np.linalg.norm(eval_gradient(best.x)))
    diagnostics: dict[str, object] = {
        "gradient_norm": gradient_norm,
        "n_starts": len(candidates),
        "start_scale": start_scale,
        "adam_steps": adam_steps,
        "seed": seed,
    }
    if hessian is not None:
        matrix = np.asarray(hessian(best.x), dtype=float)
        matrix = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(matrix)
        diagnostics["hessian_check"] = check_hessian(matrix)
        diagnostics["hessian_eigenvalues"] = eigenvalues.tolist()
        diagnostics["hessian_psd"] = bool(np.min(eigenvalues) >= -1.0e-8)
    return MAPOptimizationResult(
        x=best.x,
        objective=best.objective,
        converged=best.converged,
        method=best.method,
        n_iterations=best.n_iterations,
        n_function_evals=best.n_function_evals,
        message=best.message,
        starts=tuple(records),
        diagnostics=diagnostics,
    )


# Compatibility alias used by some downstream studies.
MAPOptimizer = optimize_map

__all__ = [
    "MAPOptimizationResult",
    "MAPOptimizer",
    "check_gradient",
    "check_hessian",
    "optimize_map",
]
