"""Fisher-information and practical-identifiability diagnostics.

This module assembles the Fisher information matrix (FIM) of an
:class:`~hetkin.inference.problem.InferenceProblem` from the
implicit-function-theorem observable Jacobian,

    ``F = J^T Sigma^-1 J``,

optionally pooled over several experiment protocols, plus the scalar
diagnostics used in identifiability studies:

* the eigenvalue spectrum of the (symmetrized) FIM,
* the *effective number of free parameters* under a Gaussian prior of standard
  deviation ``sigma_0``,

    ``d_eff = tr( F (F + sigma_0^-2 I)^-1 )``,

  which counts the parameter directions the data actually constrain (a
  precision-weighted participation-ratio; it lies between 0 and
  ``n_parameters`` and never counts directions dominated by the prior).

Unlike :func:`hetkin.inference.identifiability.fisher_information` (which
evaluates at the MAP), :func:`fisher_information_matrix` evaluates at an
*explicit* parameter vector, so controlled experiments can report information
at a fixed, reproducible point (e.g. a synthetic ground truth).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import jax.numpy as jnp
import numpy as np

from .problem import InferenceProblem
from .protocol import ExperimentProtocol


def fisher_information_matrix(
    problem: InferenceProblem,
    protocols: Sequence[ExperimentProtocol] | None = None,
    parameter_vector: jnp.ndarray | np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Pooled Fisher information ``F = J^T Sigma^-1 J`` at an explicit point.

    Parameters
    ----------
    problem:
        The inference problem providing the model, slots, observation operator,
        data and noise model.
    protocols:
        Experiments to pool (each contributes ``J_i^T Sigma_i^-1 J_i`` at its
        own protocol conditions). Defaults to the problem's own protocol.
    parameter_vector:
        The parameter point at which the IFT Jacobian is evaluated. Defaults to
        the problem's reference vector (the slot values of the base
        parameters).
    """

    if parameter_vector is None:
        vector = jnp.asarray(problem.reference_vector(), dtype=float)
    else:
        vector = jnp.asarray(parameter_vector, dtype=float)
    candidate_protocols: tuple[ExperimentProtocol, ...] = (
        (problem.protocol,) if not protocols else tuple(protocols)
    )
    n = int(vector.shape[0])
    fim = np.zeros((n, n), dtype=float)
    noise = np.asarray(problem.gaussian_noise_vector(), dtype=float)
    for protocol in candidate_protocols:
        candidate = problem
        if protocol is not problem.protocol:
            candidate = InferenceProblem(
                model=problem.model,
                protocol=protocol,
                observation=problem.observation,
                data=problem.data,
                noise_std=problem.noise_std,
                parameter_slots=problem.parameter_slots,
                base_parameters=problem.base_parameters,
                allow_inconsistent_kinetics=problem.allow_inconsistent_kinetics,
                prior=problem.prior,
                prior_mean=problem.prior_mean,
                prior_std=problem.prior_std,
                likelihood=problem.likelihood,
            )
        jacobian = np.asarray(candidate._ift_observable_jacobian(vector), dtype=float)
        scaled = jacobian / noise[:, None]
        fim += scaled.T @ scaled
    return cast(np.ndarray, 0.5 * (fim + fim.T))


def fisher_spectrum(matrix: np.ndarray) -> dict[str, object]:
    """Sorted eigenvalues (descending) and the numerical rank of an FIM."""

    dense = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    eigenvalues = np.linalg.eigvalsh(dense)
    eigenvalues = eigenvalues[::-1]
    values = np.maximum(eigenvalues, 0.0)
    if values.size and values[0] > 0.0:
        rank = int(np.sum(values > 1.0e-10 * values[0]))
        condition_number = float(values[0] / max(values[-1], 1.0e-300))
    else:
        rank = 0
        condition_number = float("inf")
    return {
        "eigenvalues": eigenvalues.tolist(),
        "rank": rank,
        "condition_number": condition_number,
    }


def effective_free_parameters(matrix: np.ndarray, prior_std: float) -> float:
    """Effective number of free parameters ``tr(F (F + sigma_0^-2 I)^-1)``.

    ``prior_std`` is the Gaussian prior standard deviation in the same units as
    the parameters (e.g. eV). Directions with eigenvalues far below
    ``sigma_0^-2`` are prior-dominated and do not count; directions far above
    count fully.
    """

    dense = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    precision_prior = 1.0 / float(prior_std) ** 2
    eigenvalues = np.linalg.eigvalsh(dense)
    contributions = eigenvalues / (eigenvalues + precision_prior)
    return float(np.sum(contributions))


def identifiable_subspace(
    matrix: np.ndarray,
    *,
    prior_std: float,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the FIM spectrum into data-constrained and prior-dominated parts.

    Returns ``(constrained_directions, constrained_eigenvalues)`` where a
    direction counts as constrained when ``lambda / (lambda + sigma_0^-2)`` is
    at least ``threshold``. The directions are the eigenvectors (columns, in
    descending eigenvalue order, slot coordinates).
    """

    dense = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    eigenvalues, eigenvectors = np.linalg.eigh(dense)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    precision_prior = 1.0 / float(prior_std) ** 2
    mask = eigenvalues / (eigenvalues + precision_prior) >= threshold
    return eigenvectors[:, mask], eigenvalues[mask]
