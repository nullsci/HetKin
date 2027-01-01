"""Structural identifiability: can the experiments distinguish the parameters?

:func:`structural_identifiability` answers a key scientific question: given a set
of experiments (protocols), can the data distinguish the parameters being
estimated? It computes the Fisher information matrix (FIM) summed over the
experiments and analyses its spectrum:

* a **full-rank** FIM (all eigenvalues above a tolerance) means every estimated
  parameter is *structurally identifiable* from the data;
* a **rank-deficient** FIM means some linear combination of parameters is
  unidentifiable (a flat direction in the likelihood), which is exactly the
  degeneracy that optimal experiment design (:mod:`hetkin.inference.design`)
  targets.

This is the "structural identifiability" half of the parameter-posterior
criterion: the posterior reports *how uncertain* the parameters are, while this
reports *whether they can be determined at all* by the available experiments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import jax.numpy as jnp
import numpy as np

from .design import _fisher_information_matrix
from .problem import InferenceProblem
from .protocol import ExperimentProtocol


@dataclass(frozen=True)
class IdentifiabilityResult:
    """The structural identifiability analysis."""

    is_identifiable: bool
    rank: int
    n_parameters: int
    condition_number: float
    eigenvalues: tuple[float, ...]
    # The unidentifiable directions (eigenvectors with eigenvalues below the
    # tolerance), as linear combinations of the parameter slots.
    unidentifiable_directions: tuple[dict[str, float], ...] = field(default_factory=tuple)
    # Per-parameter identifiability (True if the parameter has a non-negligible
    # component along every identifiable direction).
    parameter_identifiable: dict[str, bool] = field(default_factory=dict)
    # Parameter-level diagnostics for remediation of rank deficiencies.
    correlated_with: dict[str, tuple[str, ...]] = field(default_factory=dict)
    recommendations: dict[str, str] = field(default_factory=dict)


def structural_identifiability(
    problem: InferenceProblem,
    experiments: Sequence[ExperimentProtocol],
    *,
    tolerance: float = 1.0e-8,
) -> IdentifiabilityResult:
    """Analyse whether ``experiments`` can identify the estimated parameters.

    Parameters
    ----------
    problem:
        The inference problem (provides the parameter slots and the model).
    experiments:
        The set of experiments to pool (their FIMs are summed).
    tolerance:
        Eigenvalues below ``tolerance * max(eigenvalue)`` are treated as zero.

    Returns
    -------
    IdentifiabilityResult
    """

    if not experiments:
        raise ValueError("structural_identifiability requires at least one experiment")
    names = problem.slot_names()
    n = len(names)

    # One MAP evaluation for the whole analysis; the FIM is local at the MAP.
    map_result = problem.map_estimate()
    map_vector = jnp.asarray(list(map_result.parameters.values()), dtype=float)
    fim = np.zeros((n, n), dtype=float)
    for protocol in experiments:
        fim += _fisher_information_matrix(problem, protocol, map_vector)
    fim = 0.5 * (fim + fim.T)

    eigenvalues = np.linalg.eigvalsh(fim)
    eigenvectors = np.linalg.eigh(fim)[1]
    max_eigenvalue = float(np.max(eigenvalues)) if eigenvalues.size else 0.0
    threshold = tolerance * max_eigenvalue if max_eigenvalue > 0 else tolerance
    positive = eigenvalues > threshold
    rank = int(np.sum(positive))
    condition_number = float(max_eigenvalue / max(float(np.min(eigenvalues)), 1.0e-300))

    # Unidentifiable directions: eigenvectors with eigenvalues below the threshold.
    unidentifiable: list[dict[str, float]] = []
    for i in range(n):
        if not positive[i]:
            direction = {names[j]: float(eigenvectors[j, i]) for j in range(n)}
            unidentifiable.append(direction)

    # A parameter is individually identifiable only when its coordinate has no
    # material projection onto the FIM null space.  A nonzero component in an
    # identifiable direction is insufficient when the same coordinate also
    # participates in a flat combination.
    parameter_identifiable: dict[str, bool] = {}
    for j, name in enumerate(names):
        null_component = 0.0
        for i in range(n):
            if not positive[i]:
                null_component += eigenvectors[j, i] ** 2
        parameter_identifiable[name] = bool(null_component <= tolerance)

    correlated_with: dict[str, tuple[str, ...]] = {}
    recommendations: dict[str, str] = {}
    if n:
        covariance = np.linalg.pinv(fim + 1.0e-12 * np.eye(n))
        scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        corr = np.divide(
            covariance,
            np.outer(scale, scale),
            out=np.zeros_like(covariance),
            where=np.outer(scale, scale) > 0.0,
        )
        for j, name in enumerate(names):
            if not parameter_identifiable[name]:
                peers = tuple(names[k] for k in range(n) if k != j and abs(corr[j, k]) >= 0.5)
                correlated_with[name] = peers
                recommendations[name] = (
                    "Add an experiment or observable that changes the sensitivity "
                    "to this parameter independently of its correlated partners."
                )

    return IdentifiabilityResult(
        is_identifiable=rank == n,
        rank=rank,
        n_parameters=n,
        condition_number=condition_number,
        eigenvalues=tuple(float(value) for value in eigenvalues),
        unidentifiable_directions=tuple(unidentifiable),
        parameter_identifiable=parameter_identifiable,
        correlated_with=correlated_with,
        recommendations=recommendations,
    )


def fisher_information(
    problem: InferenceProblem,
    experiments: Sequence[ExperimentProtocol] | None = None,
) -> np.ndarray:
    """Return the pooled Fisher information matrix for one or more protocols."""
    protocols = tuple(experiments or (problem.protocol,))
    if not protocols:
        raise ValueError("at least one experiment is required")
    map_result = problem.map_estimate()
    map_vector = jnp.asarray(list(map_result.parameters.values()), dtype=float)
    matrix = np.zeros_like(_fisher_information_matrix(problem, protocols[0], map_vector))
    for protocol in protocols:
        matrix = matrix + _fisher_information_matrix(problem, protocol, map_vector)
    return cast(np.ndarray, 0.5 * (matrix + matrix.T))


def structural_rank(matrix: np.ndarray, *, tolerance: float = 1.0e-8) -> int:
    """Compute numerical structural rank from the singular-value spectrum."""
    values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    if not values.size or values[0] == 0.0:
        return 0
    return int(np.sum(values > tolerance * values[0]))


def profile_likelihood(
    problem: InferenceProblem,
    parameter: str,
    values: Sequence[float],
    *,
    maxiter: int = 100,
) -> dict[str, object]:
    """Profile one parameter by refitting all other slots at fixed values."""
    names = problem.slot_names()
    if parameter not in names:
        raise KeyError(parameter)
    index = names.index(parameter)
    profiles: list[float] = []
    optima: list[dict[str, float]] = []
    reference = problem.reference_vector()
    for value in values:
        start = reference.copy()
        start[index] = float(value)
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * len(names)
        bounds[index] = (float(value), float(value))
        result = problem.map_estimate(maxiter=maxiter, x0=start, bounds=tuple(bounds))
        profiles.append(float(result.log_likelihood))
        optima.append(result.parameters)
    return {
        "parameter": parameter,
        "values": [float(v) for v in values],
        "log_likelihood": profiles,
        "optima": optima,
    }


def fim_spectrum(matrix: np.ndarray) -> dict[str, object]:
    """Return sorted FIM eigenvalues and a numerical rank."""
    values = np.linalg.eigvalsh(0.5 * (np.asarray(matrix) + np.asarray(matrix).T))
    return {"eigenvalues": values.tolist(), "rank": structural_rank(matrix)}


def parameter_correlations(matrix: np.ndarray) -> np.ndarray:
    """Convert a positive-semidefinite information matrix to correlations."""
    covariance = np.linalg.pinv(0.5 * (np.asarray(matrix) + np.asarray(matrix).T))
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denominator = np.outer(scale, scale)
    return np.divide(
        covariance, denominator, out=np.zeros_like(covariance), where=denominator > 0.0
    )


def identifiability_summary(result: IdentifiabilityResult) -> dict[str, object]:
    """A JSON-serializable summary of an identifiability analysis."""
    return {
        "is_identifiable": result.is_identifiable,
        "rank": result.rank,
        "n_parameters": result.n_parameters,
        "condition_number": result.condition_number,
        "eigenvalues": list(result.eigenvalues),
        "parameter_identifiable": result.parameter_identifiable,
        "unidentifiable_directions": list(result.unidentifiable_directions),
        "correlated_with": {name: list(values) for name, values in result.correlated_with.items()},
        "recommendations": result.recommendations,
    }
