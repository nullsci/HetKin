#!/usr/bin/env python3
"""Ensemble-aware scan utilities and uncertainty summaries for HetKin ML.

These helpers sit above the surrogate models in ``hetkin.ml.models``:

- ``vmap_over_members`` applies a pure member function across a leading
  ensemble-member axis, using ``jax.vmap`` (one trace, batched member axis)
  when available and an identical serial member loop otherwise.
- ``summarize_ensemble`` turns a dense ``(n_members, n_outputs)`` stack into
  per-output mean / std / quantile / min-max statistics that can be rendered
  into machine-readable reports.

Nothing here makes parity or production claims: the summaries are descriptive
uncertainty statistics, and callers decide what they are allowed to claim.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias
import warnings

import numpy as np
from numpy.typing import ArrayLike

FloatArray: TypeAlias = np.ndarray


@dataclass(frozen=True, slots=True)
class EnsembleSummary:
    """Per-output uncertainty summary of an ensemble of predictions.

    ``samples`` has shape ``(n_members, n_outputs)``; every statistic below is
    one value per output column.
    """

    names: tuple[str, ...]
    mean: FloatArray  # (n_outputs,)
    std: FloatArray  # (n_outputs,) bias-corrected (ddof=1) sample std
    lower: FloatArray  # (n_outputs,) lower quantile
    upper: FloatArray  # (n_outputs,) upper quantile
    min_values: FloatArray  # (n_outputs,)
    max_values: FloatArray  # (n_outputs,)
    n_members: int
    quantiles: tuple[float, float]

    def to_mapping(self) -> dict[str, dict[str, float]]:
        """Return per-output statistics as a JSON-serializable mapping."""
        return {
            name: {
                "mean": float(mean),
                "std": float(std),
                "lower": float(lower),
                "upper": float(upper),
                "min": float(min_value),
                "max": float(max_value),
            }
            for name, mean, std, lower, upper, min_value, max_value in zip(
                self.names,
                self.mean.tolist(),
                self.std.tolist(),
                self.lower.tolist(),
                self.upper.tolist(),
                self.min_values.tolist(),
                self.max_values.tolist(),
                strict=True,
            )
        }


def summarize_ensemble(
    samples: ArrayLike,
    *,
    names: Sequence[str] | None = None,
    quantiles: tuple[float, float] = (0.05, 0.95),
    ddof: int = 1,
) -> EnsembleSummary:
    """Summarize a dense ``(n_members, n_outputs)`` prediction stack.

    Parameters
    ----------
    samples:
        ``(n_members, n_outputs)`` array of per-member predictions.
    names:
        Output names for each column; defaults to ``"output_0" ...``.
    quantiles:
        ``(lower, upper)`` empirical quantiles reported on the summary.
    ddof:
        Delta degrees of freedom for the sample standard deviation
        (``1`` = bias-corrected, matching ``numpy.cov``/``numpy.std`` usage
        elsewhere in HetKin).
    """
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"samples must have shape (n_members, n_outputs); got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(
            f"samples needs at least 2 ensemble members to estimate statistics; "
            f"got {arr.shape[0]}"
        )
    if not 0 <= ddof < arr.shape[0]:
        raise ValueError(f"ddof must satisfy 0 <= ddof < {arr.shape[0]}; got {ddof}")
    if not (0.0 <= quantiles[0] <= 1.0 and 0.0 <= quantiles[1] <= 1.0):
        raise ValueError("quantiles must both lie between 0 and 1")
    if quantiles[0] > quantiles[1]:
        raise ValueError("lower quantile cannot exceed upper quantile")
    n_outputs = arr.shape[1]
    if names is None:
        resolved_names = tuple(f"output_{index}" for index in range(n_outputs))
    else:
        resolved_names = tuple(str(name) for name in names)
        if len(resolved_names) != n_outputs:
            raise ValueError(
                f"names must provide one label per output column; got "
                f"{len(resolved_names)} for {n_outputs} columns"
            )
    lower, upper = np.quantile(arr, quantiles, axis=0)
    return EnsembleSummary(
        names=resolved_names,
        mean=np.asarray(np.mean(arr, axis=0), dtype=float),
        std=np.asarray(np.std(arr, axis=0, ddof=ddof), dtype=float),
        lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float),
        min_values=np.asarray(np.min(arr, axis=0), dtype=float),
        max_values=np.asarray(np.max(arr, axis=0), dtype=float),
        n_members=int(arr.shape[0]),
        quantiles=(float(quantiles[0]), float(quantiles[1])),
    )


def vmap_over_members(
    fn: Callable[[ArrayLike], ArrayLike],
    member_inputs: ArrayLike,
    *,
    use_vmap: bool = True,
    fallback_serial: bool = True,
) -> FloatArray:
    """Apply ``fn`` across a leading ensemble-member axis.

    ``member_inputs`` has shape ``(n_members, ...)``; the result stacks the
    per-member ``fn`` outputs along a new leading axis::

        result[j] = fn(member_inputs[j])

    When ``use_vmap`` is true and JAX is importable, the member axis is
    batched with ``jax.vmap`` (a single trace; ``fn`` must then be a pure,
    JAX-compatible function).  On JAX import failure or a vmap trace error the
    helper reruns the loop serially -- which always produces identical
    results -- and emits a ``RuntimeWarning``, unless ``fallback_serial`` is
    false, in which case the original error propagates.

    Parameters
    ----------
    fn:
        Pure per-member function (NumPy- or JAX-compatible for the serial
        path; JAX-compatible when the vmap path is exercised).
    member_inputs:
        ``(n_members, ...)`` input stack shared by every member.
    use_vmap:
        Prefer the ``jax.vmap`` batched path when JAX is available.
    fallback_serial:
        Fall back to the serial member loop when the vmap path fails.
    """
    arr = np.asarray(member_inputs, dtype=float)
    if arr.ndim == 0:
        raise ValueError("member_inputs must have shape (n_members, ...); got a scalar")
    n_members = int(arr.shape[0])
    if n_members < 1:
        raise ValueError(f"member_inputs must contain at least one member; got {arr.shape}")

    def _serial() -> FloatArray:
        out = [np.asarray(fn(arr[member_index]), dtype=float) for member_index in range(n_members)]
        return np.stack(out, axis=0)

    def _vmapped() -> FloatArray:
        import jax
        import jax.numpy as jnp

        return np.asarray(jax.vmap(fn)(jnp.asarray(arr)), dtype=float)

    if use_vmap:
        try:
            return _vmapped()
        except Exception as exc:  # noqa: BLE001 - degraded to serial loop
            if not fallback_serial:
                raise
            warnings.warn(
                f"jax.vmap over members failed ({type(exc).__name__}: {exc}); "
                "falling back to a serial member loop",
                RuntimeWarning,
                stacklevel=2,
            )
            return _serial()
    return _serial()


def ensemble_summary_mapping(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Coerce any summary mapping into the canonical per-output form.

    Accepts the output of ``EnsembleSummary.to_mapping`` or a plain
    ``{name: {stat: value}}`` payload, normalizing numeric values.
    """

    def _numbers(values: dict[str, Any]) -> dict[str, float]:
        return {
            key: float(value)
            for key, value in values.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
        }

    return {str(name): _numbers(dict(entry)) for name, entry in payload.items()}


__all__ = [
    "EnsembleSummary",
    "ensemble_summary_mapping",
    "summarize_ensemble",
    "vmap_over_members",
]
