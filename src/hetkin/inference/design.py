"""Optimal experiment design: choose the next experiment to maximize information.

:func:`design_next` takes the current posterior (from an
:class:`~hetkin.inference.problem.InferenceProblem`) and a set of candidate
:class:`~hetkin.inference.protocol.ExperimentProtocol` s, and ranks them by the
expected reduction in posterior uncertainty (the **information gain**).

The information gain of a candidate is computed from its Fisher information
matrix (FIM) -- the Gaussian-likelihood information ``J^T Sigma^{-1} J`` at the
MAP -- via the D-optimal criterion in the numerically stable form of the paper's
Eq. (4)::

    gain = 0.5 * log det(I + L_prior^T FIM_candidate L_prior),  C_prior = L L^T

which equals ``0.5 * (log det C_prior + log det(C_prior^{-1} + FIM))`` (i.e.
``0.5 * (log det C_prior - log det C_post)``) without ever inverting an
ill-conditioned prior covariance. A candidate that
probes a currently-flat (unidentifiable) direction has a large FIM there and
therefore a large gain, so the design naturally targets the experiments that
break the parameter degeneracies. This is the
``hetkin design-next --objective information_gain`` command.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import jax.numpy as jnp
import numpy as np

from .problem import InferenceProblem
from .protocol import ExperimentProtocol


@dataclass(frozen=True)
class DesignCandidate:
    """A ranked candidate experiment."""

    protocol: ExperimentProtocol
    information_gain: float
    expected_log_det_covariance: float


def _log_det(covariance: np.ndarray) -> float:
    sign, logabsdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        # Fall back to the product of eigenvalues for a (near-)singular matrix.
        eigenvalues = np.linalg.eigvalsh(0.5 * (covariance + covariance.T))
        positive = eigenvalues[eigenvalues > 0.0]
        return float(np.sum(np.log(positive))) if positive.size else 0.0
    return float(logabsdet)


def _prior_root(prior_covariance: np.ndarray) -> np.ndarray:
    """A matrix ``L`` with ``C_prior = L L^T`` (Cholesky, eigendecomposition fallback)."""
    try:
        return cast(np.ndarray, np.linalg.cholesky(prior_covariance))
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(0.5 * (prior_covariance + prior_covariance.T))
        return cast(np.ndarray, vectors @ np.diag(np.sqrt(np.maximum(values, 0.0))))


def _fisher_information_matrix(
    problem: InferenceProblem,
    protocol: ExperimentProtocol,
    map_vector: jnp.ndarray | None = None,
) -> np.ndarray:
    """The FIM for a candidate protocol, via the IFT Jacobian (no solve backprop).

    For a Gaussian likelihood the FIM is ``J^T Sigma^{-1} J`` where ``J`` is the
    implicit-function-theorem Jacobian of the predicted observables w.r.t. the
    parameters, evaluated at the supplied MAP vector. This avoids
    differentiating through the Newton ``lax.while_loop``.
    """
    if map_vector is None:
        map_vector = jnp.asarray(list(problem.map_estimate().parameters.values()), dtype=float)
    candidate = InferenceProblem(
        model=problem.model,
        protocol=protocol,
        observation=problem.observation,
        data=problem.data,
        noise_std=problem.noise_std,
        parameter_slots=problem.parameter_slots,
        base_parameters=problem.base_parameters,
        allow_inconsistent_kinetics=problem.allow_inconsistent_kinetics,
        likelihood=problem.likelihood,
    )
    jacobian = np.asarray(candidate._ift_observable_jacobian(map_vector), dtype=float)
    noise = np.asarray(candidate.gaussian_noise_vector(), dtype=float)
    scaled = jacobian / noise[:, None]
    return cast(np.ndarray, scaled.T @ scaled)


def design_next(
    problem: InferenceProblem,
    candidates: Sequence[ExperimentProtocol],
    *,
    objective: str = "information_gain",
) -> list[DesignCandidate]:
    """Rank candidate experiments by expected information gain.

    The current posterior covariance (from one Laplace ``problem.posterior()``
    call) is the prior for the design step; the MAP is computed once, not per
    candidate. The gain uses the numerically stable D-optimal form

        ``gain = 0.5 * log det(I + L_prior^T FIM L_prior)``,  ``C_prior = L L^T``,

    and the expected posterior log determinant follows from the identity
    ``det(C_post) = det(C_prior) / det(I + L^T FIM L)``, so no ill-conditioned
    ``pinv(C_prior) + FIM`` inversion is formed.

    Parameters
    ----------
    problem:
        The current inference problem (provides the prior posterior).
    candidates:
        Candidate protocols to evaluate.
    objective:
        ``"information_gain"`` (D-optimal). Other objectives raise
        ``NotImplementedError``.

    Returns
    -------
    list[DesignCandidate]
        Candidates ranked by descending information gain.
    """

    if objective != "information_gain":
        raise NotImplementedError(f"design objective {objective!r} is not implemented")
    if not candidates:
        return []

    names = problem.slot_names()
    posterior_result = problem.posterior()
    map_vector = jnp.asarray(list(posterior_result.map.parameters.values()), dtype=float)
    # Current posterior covariance (the prior for the design step).
    prior_covariance = np.asarray(
        [
            [posterior_result.covariance[names[i]][names[j]] for j in range(len(names))]
            for i in range(len(names))
        ],
        dtype=float,
    )
    prior_log_det = _log_det(prior_covariance)
    prior_root = _prior_root(prior_covariance)

    ranked: list[DesignCandidate] = []
    for protocol in candidates:
        fim = _fisher_information_matrix(problem, protocol, map_vector)
        fim_symmetric = 0.5 * (fim + fim.T)
        # log det(I + L^T FIM L): the stable form of 0.5*(prior - posterior).
        information_argument = (
            np.eye(prior_root.shape[0]) + prior_root.T @ fim_symmetric @ prior_root
        )
        information_log_det = max(_log_det(information_argument), 0.0)
        posterior_log_det = prior_log_det - information_log_det
        gain = 0.5 * information_log_det
        ranked.append(
            DesignCandidate(
                protocol=protocol,
                information_gain=float(gain),
                expected_log_det_covariance=float(posterior_log_det),
            )
        )
    ranked.sort(key=lambda candidate: candidate.information_gain, reverse=True)
    return ranked


def information_gain_summary(ranked: list[DesignCandidate]) -> dict[str, object]:
    """A JSON-serializable summary of a design ranking."""
    return {
        "objective": "information_gain",
        "candidates": [
            {
                "label": candidate.protocol.label,
                "temperature_k": candidate.protocol.temperature_k,
                "potential_v": candidate.protocol.potential_v,
                "gas_partial_pressures": dict(candidate.protocol.gas_partial_pressures),
                "information_gain": candidate.information_gain,
                "expected_log_det_covariance": candidate.expected_log_det_covariance,
            }
            for candidate in ranked
        ],
    }
