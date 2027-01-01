"""Parameter specifications and differentiable unconstrained transforms.

The inference layer keeps optimization in an unconstrained vector while exposing
named, physically meaningful parameter categories.  All transforms are pure
NumPy/JAX-compatible expressions; the small ``ParameterTransform`` wrapper also
provides Jacobians for diagnostics and change-of-variables calculations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np


class ParameterCategory(str, Enum):
    """Supported parameter groups in an inversion study."""

    FIXED = "fixed"
    CALIBRATION = "calibration"
    KINETIC = "kinetic"
    DYNAMIC_SURFACE = "dynamic_surface"
    TRANSPORT = "transport"


class TransformKind(str, Enum):
    """Names of supported unconstrained parameterizations."""

    IDENTITY = "identity"
    EXP = "exp"
    LOG = "log"
    SIGMOID = "sigmoid"
    LOGIT = "logit"
    SCALED_SIGMOID = "scaled_sigmoid"
    SIMPLEX_SOFTMAX = "simplex_softmax"
    CHOLESKY = "cholesky"


def _as_kind(kind: TransformKind | str) -> TransformKind:
    if isinstance(kind, TransformKind):
        return kind
    return TransformKind(str(kind).strip().lower())


@dataclass(frozen=True)
class ParameterTransform:
    """A bijection (or simplex map) between unconstrained and physical values.

    ``lower`` and ``upper`` are used by ``scaled_sigmoid``.  ``size`` controls
    the square matrix represented by a Cholesky transform.  For a simplex map,
    ``forward`` appends a reference component so an input of length ``n-1``
    produces ``n`` probabilities summing to one.
    """

    kind: TransformKind | str = TransformKind.IDENTITY
    lower: float = 0.0
    upper: float = 1.0
    size: int | None = None

    def __post_init__(self) -> None:
        kind = _as_kind(self.kind)
        object.__setattr__(self, "kind", kind)
        if kind is TransformKind.SCALED_SIGMOID and not self.upper > self.lower:
            raise ValueError("scaled sigmoid requires upper > lower")
        if kind is TransformKind.CHOLESKY and (self.size is None or self.size < 1):
            raise ValueError("Cholesky transform requires a positive size")
        if kind is TransformKind.SIMPLEX_SOFTMAX and self.size is not None and self.size < 2:
            raise ValueError("simplex transform requires at least two categories when size is set")

    def forward(self, unconstrained: Any) -> jax.Array:
        """Map unconstrained values to physical values."""
        x = jnp.asarray(unconstrained, dtype=float)
        kind = self.kind
        if kind is TransformKind.IDENTITY:
            return x
        if kind in (TransformKind.EXP, TransformKind.LOG):
            return jnp.exp(x)
        if kind in (TransformKind.SIGMOID, TransformKind.LOGIT):
            return jax.nn.sigmoid(x)
        if kind is TransformKind.SCALED_SIGMOID:
            return self.lower + (self.upper - self.lower) * jax.nn.sigmoid(x)
        if kind is TransformKind.SIMPLEX_SOFTMAX:
            return jax.nn.softmax(jnp.concatenate([x, jnp.zeros((1,), dtype=x.dtype)]))
        if kind is TransformKind.CHOLESKY:
            n = int(self.size or 0)
            expected = n * (n + 1) // 2
            if x.size != expected:
                raise ValueError(f"Cholesky size {n} requires {expected} values, got {x.size}")
            matrix = jnp.zeros((n, n), dtype=x.dtype)
            indices = np.tril_indices(n)
            matrix = matrix.at[indices].set(x)
            diagonal = jnp.diag_indices(n)
            matrix = matrix.at[diagonal].set(jnp.exp(matrix[diagonal]))
            return matrix @ matrix.T
        raise AssertionError(f"unhandled transform {kind}")

    def inverse(self, physical: Any) -> jax.Array:
        """Map physical values back to unconstrained coordinates."""
        y = jnp.asarray(physical, dtype=float)
        kind = self.kind
        eps = jnp.finfo(y.dtype).eps
        if kind is TransformKind.IDENTITY:
            return y
        if kind in (TransformKind.EXP, TransformKind.LOG):
            return jnp.log(jnp.maximum(y, eps))
        if kind in (TransformKind.SIGMOID, TransformKind.LOGIT):
            clipped = jnp.clip(y, eps, 1.0 - eps)
            return jnp.log(clipped) - jnp.log1p(-clipped)
        if kind is TransformKind.SCALED_SIGMOID:
            scaled = (y - self.lower) / (self.upper - self.lower)
            clipped = jnp.clip(scaled, eps, 1.0 - eps)
            return jnp.log(clipped) - jnp.log1p(-clipped)
        if kind is TransformKind.SIMPLEX_SOFTMAX:
            if y.ndim != 1 or y.size < 2:
                raise ValueError("simplex inverse requires at least two probabilities")
            clipped = jnp.clip(y, eps, 1.0)
            return jnp.log(clipped[:-1]) - jnp.log(clipped[-1])
        if kind is TransformKind.CHOLESKY:
            n = int(self.size or 0)
            matrix = jnp.linalg.cholesky(y)
            indices = np.tril_indices(n)
            values = matrix[indices]
            diagonal_positions = np.cumsum(np.arange(1, n + 1)) - 1
            return cast(
                jax.Array,
                values.at[diagonal_positions].set(
                    jnp.log(jnp.maximum(values[diagonal_positions], eps))
                ),
            )
        raise AssertionError(f"unhandled transform {kind}")

    def jacobian(self, unconstrained: Any) -> jax.Array:
        """Return the dense Jacobian of flattened physical values."""
        value = jnp.asarray(unconstrained, dtype=float)
        return cast(jax.Array, jax.jacfwd(lambda x: jnp.ravel(self.forward(x)))(value))

    def log_abs_det_jacobian(self, unconstrained: Any) -> jax.Array:
        """Return the change-of-variables log determinant on parameter coordinates.

        For ``SIMPLEX_SOFTMAX`` (``K - 1`` logits mapping to ``K`` simplex
        weights), this returns the exact ``(K - 1) x (K - 1)`` Jacobian
        log-determinant ``sum_i log p_i``. For ``CHOLESKY`` (``Sigma = L @ L.T``
        where ``L`` has ``exp`` diagonal entries), this returns the exact
        symmetric lower-triangular volume element ``n * log(2) + sum_i (n - i + 1) x_ii``
        without failing on the ``(n^2, n(n+1)/2)`` redundant upper triangle.
        """
        if self.kind is TransformKind.SIMPLEX_SOFTMAX:
            probs = self.forward(unconstrained)
            tiny = jnp.finfo(probs.dtype).tiny
            return cast(jax.Array, jnp.sum(jnp.log(jnp.maximum(probs, tiny))))
        if self.kind is TransformKind.CHOLESKY:
            n = int(self.size or 0)
            x = jnp.ravel(jnp.asarray(unconstrained, dtype=float))
            diagonal_positions = np.cumsum(np.arange(1, n + 1)) - 1
            multipliers = jnp.asarray([n - i + 1 for i in range(n)], dtype=x.dtype)
            return cast(
                jax.Array,
                n * jnp.log(jnp.asarray(2.0, dtype=x.dtype))
                + jnp.sum(multipliers * x[diagonal_positions]),
            )
        jac = self.jacobian(unconstrained)
        sign, logdet = jnp.linalg.slogdet(jnp.atleast_2d(jac))
        return cast(jax.Array, jnp.where(sign != 0, logdet, -jnp.inf))

    __call__ = forward


# Friendly functional API for callers that do not need a wrapper.
def transform(value: Any, kind: TransformKind | str, **kwargs: Any) -> jax.Array:
    return ParameterTransform(kind, **kwargs).forward(value)


def inverse_transform(value: Any, kind: TransformKind | str, **kwargs: Any) -> jax.Array:
    return ParameterTransform(kind, **kwargs).inverse(value)


@dataclass(frozen=True)
class ParameterSpec:
    """One named parameter and its optimization transform."""

    name: str
    category: ParameterCategory | str = ParameterCategory.KINETIC
    transform: ParameterTransform = ParameterTransform()
    fixed: bool = False

    def __post_init__(self) -> None:
        category = (
            self.category
            if isinstance(self.category, ParameterCategory)
            else ParameterCategory(str(self.category))
        )
        object.__setattr__(self, "category", category)


@dataclass(frozen=True)
class ParameterVector:
    """Collection of parameter specs with vectorized encode/decode helpers."""

    specs: tuple[ParameterSpec, ...]

    def encode(self, physical: Mapping[str, Any]) -> jax.Array:
        return jnp.concatenate(
            [jnp.ravel(spec.transform.inverse(physical[spec.name])) for spec in self.specs]
        )

    def decode(self, unconstrained: Any) -> dict[str, jax.Array]:
        values = jnp.ravel(jnp.asarray(unconstrained, dtype=float))
        output: dict[str, jax.Array] = {}
        offset = 0
        for spec in self.specs:
            # Scalar specs are the common case; matrix/simplex transforms infer
            # their width from the transform metadata or supplied values.
            width = 1
            if spec.transform.kind is TransformKind.CHOLESKY:
                n = int(spec.transform.size or 0)
                width = n * (n + 1) // 2
            elif spec.transform.kind is TransformKind.SIMPLEX_SOFTMAX:
                width = (
                    int(spec.transform.size) - 1
                    if spec.transform.size is not None
                    else max(1, int(values.size - offset))
                )
            output[spec.name] = spec.transform.forward(values[offset : offset + width])
            offset += width
        if offset != values.size:
            raise ValueError(f"unused unconstrained values: consumed {offset}, got {values.size}")
        return output


__all__ = [
    "ParameterCategory",
    "ParameterSpec",
    "ParameterTransform",
    "ParameterVector",
    "TransformKind",
    "inverse_transform",
    "transform",
]
