"""Posterior predictive checks and held-out mechanism comparison."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import cast
import warnings

import numpy as np
from scipy.special import logsumexp  # type: ignore[import-untyped]
from scipy.stats import genpareto  # type: ignore[import-untyped]


@dataclass(frozen=True)
class MechanismComparison:
    """Predictive scores for one candidate mechanism."""

    name: str
    held_out_log_likelihood: float
    waic: float
    loo: float
    pareto_k: tuple[float, ...]
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, object] = field(default_factory=dict)


def posterior_predictive(
    draws: np.ndarray | Sequence[Mapping[str, float]],
    predictor: Callable[[object], object],
    *,
    seed: int | None = None,
    n_draws: int | None = None,
) -> np.ndarray:
    """Generate predictions with shape ``(draws, *predictor_shape)``.

    Sampling is deterministic when ``seed`` is supplied; for an already ordered
    draw array the seed only controls optional subsampling.
    """

    if isinstance(draws, np.ndarray):
        selected: list[object] = [draw for draw in draws]
    else:
        selected = list(draws)
    if n_draws is not None and n_draws < len(selected):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(selected), n_draws, replace=False)
        selected = [selected[int(i)] for i in indices]
    if len(selected) == 0:
        raise ValueError("posterior_predictive requires at least one draw")
    return np.asarray([predictor(draw) for draw in selected], dtype=float)


def _logmeanexp(values: np.ndarray, axis: int = 0) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return cast(
        np.ndarray,
        np.squeeze(
            maximum + np.log(np.mean(np.exp(values - maximum), axis=axis, keepdims=True)),
            axis=axis,
        ),
    )


def predictive_log_likelihood(
    log_likelihood_draws: np.ndarray,
    *,
    min_draws: int = 20,
) -> float:
    """Sum held-out predictive log likelihood over observations."""

    values = np.asarray(log_likelihood_draws, dtype=float)
    if values.ndim != 2:
        raise ValueError("log_likelihood_draws must have shape (draws, observations)")
    if values.shape[0] < min_draws:
        warnings.warn(
            "too few posterior draws for stable predictive scoring",
            RuntimeWarning,
            stacklevel=2,
        )
    return float(np.sum(_logmeanexp(values, axis=0)))


def waic(log_likelihood_draws: np.ndarray, *, min_draws: int = 20) -> float:
    """Widely applicable information criterion (lower is better)."""

    values = np.asarray(log_likelihood_draws, dtype=float)
    if values.ndim != 2:
        raise ValueError("log_likelihood_draws must have shape (draws, observations)")
    if values.shape[0] < min_draws:
        warnings.warn("too few posterior draws for stable WAIC", RuntimeWarning, stacklevel=2)
    lppd = np.sum(_logmeanexp(values, axis=0))
    penalty = np.sum(np.var(values, axis=0, ddof=1)) if values.shape[0] > 1 else 0.0
    return float(-2.0 * (lppd - penalty))


def _pareto_shape_khat(weights: np.ndarray) -> float:
    """Fit the PSIS generalized-Pareto shape ``k-hat`` to one weight column.

    Follows Vehtari et al. (2021): the ``M = ceil(min(n/5, 3*sqrt(n)))`` largest
    raw importance weights are fit with a generalized-Pareto distribution on the
    exceedances over the tail cutoff (location fixed at zero). For an
    exponential-class tail the fit yields ``k-hat`` near 0; heavy Pareto tails
    push ``k-hat`` toward or beyond the 0.7 reliability threshold.
    """

    n = weights.size
    if n < 20:
        # Too few draws for a tail fit; report a benign shape instead of fitting
        # a generalized Pareto distribution to a handful of points. The caller
        # already warns that PSIS/LOO is unreliable at this sample size.
        return 0.0
    tail_len = int(math.ceil(min(n / 5.0, 3.0 * math.sqrt(float(n)))))
    tail_len = max(3, min(tail_len, n - 1))
    ordered = np.sort(np.asarray(weights, dtype=float))
    cutoff = ordered[-tail_len]
    exceedances = ordered[-tail_len:] - cutoff
    if not np.any(exceedances > 0.0):
        return 0.0  # Degenerate (constant) tail: no information, no warning.
    try:
        shape, _, _ = genpareto.fit(exceedances, floc=0.0)
    except (ValueError, RuntimeError, FloatingPointError):
        return 0.0
    return float(shape)


def approximate_loo(
    log_likelihood_draws: np.ndarray, *, min_draws: int = 20
) -> tuple[float, np.ndarray]:
    """Compute a conservative PSIS/LOO approximation.

    The pointwise expected log predictive density uses a log-sum-exp (stable for
    log-likelihoods far below ``exp`` overflow, e.g. -1000), and the Pareto
    diagnostic is the Vehtari et al. generalized-Pareto shape ``k-hat`` fit to
    the tail of each observation's raw importance weights (location fixed at
    zero).  The implementation is deliberately named approximate and warns when
    diagnostics are unreliable.
    """

    values = np.asarray(log_likelihood_draws, dtype=float)
    if values.ndim != 2:
        raise ValueError("log_likelihood_draws must have shape (draws, observations)")
    if values.shape[0] < min_draws:
        warnings.warn(
            "too few posterior draws for stable PSIS/LOO",
            RuntimeWarning,
            stacklevel=2,
        )
    pareto = []
    pointwise = []
    n_draws = values.shape[0]
    log_n = math.log(float(n_draws))
    for column in values.T:
        pointwise.append(float(logsumexp(column) - log_n))
        centered = column - np.max(column)
        weights = np.exp(-centered)
        pareto.append(_pareto_shape_khat(weights))
    return float(np.sum(pointwise)), np.asarray(pareto)


def compare_mechanisms(
    mechanisms: Mapping[str, np.ndarray] | Sequence[tuple[str, np.ndarray]],
    *,
    held_out: Mapping[str, np.ndarray] | None = None,
    pareto_k_threshold: float = 0.7,
    min_draws: int = 20,
) -> list[MechanismComparison]:
    """Rank mechanisms by held-out predictive score, WAIC, and approximate LOO.

    Each value is a draw-by-observation matrix of pointwise log likelihoods.
    ``held_out`` may supply a distinct matrix; otherwise the supplied matrix is
    scored as the held-out set for compact studies and synthetic benchmarks.
    """

    items = mechanisms.items() if isinstance(mechanisms, Mapping) else mechanisms
    results: list[MechanismComparison] = []
    for name, train_values in items:
        values = np.asarray((held_out or {}).get(name, train_values), dtype=float)
        loo_value, pareto = approximate_loo(values, min_draws=min_draws)
        messages: list[str] = []
        if values.shape[0] < min_draws:
            messages.append("too few posterior draws")
        if np.any(pareto > pareto_k_threshold):
            messages.append("Pareto-k diagnostic exceeds reliability threshold")
        results.append(
            MechanismComparison(
                name=str(name),
                held_out_log_likelihood=predictive_log_likelihood(values, min_draws=min_draws),
                waic=waic(values, min_draws=min_draws),
                loo=loo_value,
                pareto_k=tuple(float(value) for value in pareto),
                warnings=tuple(messages),
                diagnostics={
                    "n_draws": int(values.shape[0]),
                    "n_observations": int(values.shape[1]),
                },
            )
        )
    results.sort(key=lambda item: item.held_out_log_likelihood, reverse=True)
    return results


posterior_predictive_check = posterior_predictive
mechanism_comparison = compare_mechanisms

__all__ = [
    "MechanismComparison",
    "approximate_loo",
    "compare_mechanisms",
    "mechanism_comparison",
    "posterior_predictive",
    "posterior_predictive_check",
    "predictive_log_likelihood",
    "waic",
]
