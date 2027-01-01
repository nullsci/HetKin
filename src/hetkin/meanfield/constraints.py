"""Differentiable, feasibility-preserving coverage parameterisations.

The helpers in this module keep the vacancy explicit.  They are intentionally
independent from :class:`MicrokineticModel` so they can also be used by custom
residual callbacks and inverse problems.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

_DEFAULT_EPSILON = 1.0e-12


def _validate_epsilon(epsilon: float) -> float:
    value = float(epsilon)
    if not 0.0 < value < 0.5:
        raise ValueError("epsilon must satisfy 0 < epsilon < 0.5")
    return value


def softmax_coverages(logits: jax.Array, *, epsilon: float = _DEFAULT_EPSILON) -> jax.Array:
    """Map adsorbate logits to ``(vacancy, adsorbates...)`` coverages.

    The vacancy has a fixed zero logit.  A max-shifted augmented softmax is
    used instead of an explicit ``1 + sum(exp(logits))`` denominator, making
    the transform stable for both very large positive and negative logits.
    ``epsilon`` reserves an interior margin when requested.
    """

    epsilon = _validate_epsilon(epsilon) if epsilon else 0.0
    logits = jnp.asarray(logits)
    if epsilon and (logits.size + 1) * epsilon >= 1.0:
        raise ValueError("epsilon is too large for the number of simplex entries")
    augmented = jnp.concatenate((jnp.zeros((1,), dtype=logits.dtype), logits))
    shifted = augmented - jnp.max(augmented)
    values = jax.nn.softmax(shifted)
    if epsilon:
        values = epsilon + (1.0 - values.size * epsilon) * values
    return values


def inverse_softmax_coverages(
    coverages: jax.Array, *, epsilon: float = _DEFAULT_EPSILON
) -> jax.Array:
    """Invert :func:`softmax_coverages` with an explicit interior policy.

    Inputs are ordered ``(vacancy, adsorbates...)``.  Values are clipped to
    ``epsilon`` and renormalised before taking log ratios to the vacancy.
    """

    epsilon = _validate_epsilon(epsilon)
    values = jnp.asarray(coverages)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("coverages must be a one-dimensional vector including vacancy")
    values = jnp.maximum(values, epsilon)
    values = values / jnp.sum(values)
    interior = jnp.maximum((values - epsilon) / (1.0 - values.size * epsilon), epsilon)
    interior = interior / jnp.sum(interior)
    return jnp.log(interior[1:]) - jnp.log(interior[0])


def logits_to_coverages(logits: jax.Array, *, epsilon: float = 0.0) -> jax.Array:
    """Alias for :func:`softmax_coverages`."""

    return softmax_coverages(logits, epsilon=epsilon)


def coverages_to_logits(coverages: jax.Array, *, epsilon: float = _DEFAULT_EPSILON) -> jax.Array:
    """Alias for :func:`inverse_softmax_coverages`."""

    return inverse_softmax_coverages(coverages, epsilon=epsilon)


@dataclass(frozen=True, slots=True)
class FeasibilityDiagnostics:
    """Occupancy and conservation diagnostics for a constrained state."""

    occupancy: jax.Array
    residual: jax.Array
    feasible: bool | jax.Array
    barrier: jax.Array


class MultiSiteConstraintMap:
    """Feasible map for adsorbates occupying one or more site types.

    ``occupancy_matrix`` has shape ``(n_sites, n_species)`` and non-negative
    entries.  The map uses positive numbers followed by a common occupancy
    scale, which guarantees ``B @ theta <= 1`` without post-solve clipping.
    A nullspace basis is exposed for equality-constrained corrections and
    diagnostics; the map itself remains well-defined for rank-deficient ``B``.
    """

    def __init__(self, occupancy_matrix: jax.Array, *, epsilon: float = _DEFAULT_EPSILON):
        self.epsilon = _validate_epsilon(epsilon)
        matrix = jnp.asarray(occupancy_matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("occupancy_matrix must be a non-empty 2-D matrix")
        if bool(jnp.any(~jnp.isfinite(matrix))) or bool(jnp.any(matrix < 0.0)):
            raise ValueError("occupancy_matrix must contain finite non-negative values")
        if bool(jnp.any(jnp.sum(matrix, axis=1) <= 0.0)):
            raise ValueError("every site row in occupancy_matrix must contain occupancy")
        self.occupancy_matrix = matrix
        self.n_sites, self.n_species = matrix.shape
        self._nullspace = self._compute_nullspace(matrix)

    @staticmethod
    def _compute_nullspace(matrix: jax.Array) -> jax.Array:
        _, singular_values, vh = jnp.linalg.svd(matrix, full_matrices=True)
        scale = jnp.maximum(singular_values[0], 1.0) if singular_values.size else 1.0
        rank = int(jnp.sum(singular_values > 1.0e-10 * scale))
        return vh[rank:, :].T

    @property
    def nullspace_basis(self) -> jax.Array:
        """Columns spanning ``null(B)`` (possibly an empty matrix)."""

        return self._nullspace

    def occupancy(self, coverages: jax.Array) -> jax.Array:
        return self.occupancy_matrix @ jnp.asarray(coverages)

    def residual(self, coverages: jax.Array) -> jax.Array:
        return jnp.maximum(self.occupancy(coverages) - 1.0, 0.0)

    def feasible(self, coverages: jax.Array, *, tolerance: float = 1.0e-10) -> bool | jax.Array:
        values = jnp.asarray(coverages)
        if values.shape != (self.n_species,):
            raise ValueError(f"coverages must have shape {(self.n_species,)}")
        return bool(jnp.all(values >= 0.0)) and bool(
            jnp.all(self.occupancy(values) <= 1.0 + tolerance)
        )

    def __call__(self, coordinates: jax.Array) -> jax.Array:
        """Map unconstrained coordinates to an occupancy-feasible state."""

        coordinates = jnp.asarray(coordinates)
        if coordinates.shape != (self.n_species,):
            raise ValueError(f"coordinates must have shape {(self.n_species,)}")
        positive = self.epsilon + jax.nn.softplus(coordinates)
        occupancy = self.occupancy(positive)
        scale = (1.0 - self.epsilon) / jnp.maximum(jnp.max(occupancy), 1.0)
        return positive * scale

    def inverse(self, coverages: jax.Array) -> jax.Array:
        """Return finite coordinates for a feasible interior state.

        The forward map applies ``epsilon + softplus(coordinates)`` before any
        occupancy scaling.  Interior feasible states do not activate that
        scaling, so invert the shifted softplus directly.  The numerically
        stable expression below avoids both ``expm1`` overflow for ordinary
        coverages and ``log(0)`` at the reserved interior margin.
        """

        values = jnp.asarray(coverages)
        if values.shape != (self.n_species,):
            raise ValueError(f"coverages must have shape {(self.n_species,)}")
        if not self.feasible(values):
            raise ValueError("coverages violate occupancy constraints")
        shifted = jnp.maximum(values - self.epsilon, jnp.finfo(values.dtype).tiny)
        return shifted + jnp.log(-jnp.expm1(-shifted))

    def diagnostics(self, coverages: jax.Array) -> FeasibilityDiagnostics:
        occupancy = self.occupancy(coverages)
        residual = occupancy - 1.0
        barrier = -jnp.sum(jnp.log(jnp.maximum(1.0 - occupancy, self.epsilon)))
        return FeasibilityDiagnostics(
            occupancy=occupancy,
            residual=residual,
            feasible=self.feasible(coverages),
            barrier=barrier,
        )

    def nullspace_reduce(
        self, coverages: jax.Array, reference: jax.Array | None = None
    ) -> jax.Array:
        """Represent a state relative to ``reference`` in the occupancy nullspace."""

        values = jnp.asarray(coverages)
        anchor = jnp.zeros_like(values) if reference is None else jnp.asarray(reference)
        if anchor.shape != values.shape:
            raise ValueError("reference and coverages must have matching shapes")
        if self.nullspace_basis.shape[1] == 0:
            return jnp.zeros((0,), dtype=values.dtype)
        return self.nullspace_basis.T @ (values - anchor)


def validate_occupancy_matrix(occupancy_matrix: jax.Array) -> jax.Array:
    """Validate and return an occupancy matrix suitable for a constraint map."""

    return MultiSiteConstraintMap(occupancy_matrix).occupancy_matrix


def occupancy_diagnostics(
    occupancy_matrix: jax.Array, coverages: jax.Array, *, epsilon: float = _DEFAULT_EPSILON
) -> FeasibilityDiagnostics:
    """Convenience wrapper returning occupancy, residual, feasibility and barrier."""

    return MultiSiteConstraintMap(occupancy_matrix, epsilon=epsilon).diagnostics(coverages)


__all__ = [
    "FeasibilityDiagnostics",
    "MultiSiteConstraintMap",
    "coverages_to_logits",
    "inverse_softmax_coverages",
    "logits_to_coverages",
    "occupancy_diagnostics",
    "softmax_coverages",
    "validate_occupancy_matrix",
]
