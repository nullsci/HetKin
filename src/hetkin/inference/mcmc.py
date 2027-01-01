"""Small-dimensional HMC and NUTS samplers with explicit diagnostics.

This module intentionally implements genuine Hamiltonian transitions.  It does
not relabel random-walk Metropolis as NUTS.  For larger studies, callers can
use an acceleration library while retaining this deterministic reference path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class SamplingResult:
    """Posterior draws and convergence diagnostics."""

    samples: np.ndarray
    method: str
    seed: int
    warmup: int
    diagnostics: dict[str, object]
    summary: dict[str, dict[str, float]]

    @property
    def draws(self) -> np.ndarray:
        return self.samples


def r_hat(chains: np.ndarray) -> np.ndarray:
    """Return the split-chain potential scale reduction (split-R-hat).

    Each chain is split into two halves before the between/within comparison
    (Gelman et al., *Bayesian Data Analysis*; Vehtari et al. 2021), so within-chain
    non-stationarity (e.g. a shared drift trend in every chain) inflates R-hat
    instead of passing undetected. For fewer than 4 draws per chain the split is
    skipped and the classical (unsplit) statistic is returned.
    """
    values = np.asarray(chains, dtype=float)
    if values.ndim == 2:
        values = values[:, :, None]
    if values.ndim != 3 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("r_hat requires shape (chains, draws, parameters) with >=2 chains")
    n = values.shape[1]
    if n >= 4:
        half = n // 2
        values = np.concatenate([values[:, :half, :], values[:, half : 2 * half, :]], axis=0)
        n = half
    chain_means = np.mean(values, axis=1)
    between = n * np.var(chain_means, axis=0, ddof=1)
    within = np.mean(np.var(values, axis=1, ddof=1), axis=0)
    variance = ((n - 1.0) / n) * within + between / n
    return cast(
        np.ndarray,
        np.sqrt(np.divide(variance, within, out=np.ones_like(variance), where=within > 0.0)),
    )


def summarize_chains(chains: np.ndarray) -> dict[str, object]:
    """Summarize independent chains with R-hat and pooled ESS estimates."""
    values = np.asarray(chains, dtype=float)
    if values.ndim == 2:
        values = values[:, :, None]
    pooled = values.reshape((-1, values.shape[-1]))
    diagnostics = _stats(pooled, [], 0)
    diagnostics["r_hat"] = r_hat(values).tolist()
    diagnostics["n_chains"] = int(values.shape[0])
    return diagnostics


def _stats(samples: np.ndarray, accept: list[float], divergences: int) -> dict[str, object]:
    n, d = samples.shape
    centered = samples - samples.mean(axis=0)
    variance = np.var(samples, axis=0, ddof=1) if n > 1 else np.ones(d)
    ess = np.empty(d)
    for j in range(d):
        series = centered[:, j]
        max_lag = min(n - 1, 1000)
        rho_sum = 0.0
        for lag in range(1, max_lag + 1):
            a, b = series[:-lag], series[lag:]
            if a.size < 2 or variance[j] <= 0:
                break
            rho = float(np.dot(a, b) / ((a.size) * variance[j]))
            if rho <= 0:
                break
            rho_sum += rho
        ess[j] = n / max(1.0 + 2.0 * rho_sum, 1.0)
    return {
        "acceptance_rate": float(np.mean(accept)) if accept else 0.0,
        "divergences": int(divergences),
        "effective_sample_size": ess.tolist(),
        # A single-chain sampler cannot estimate between-chain R-hat.  Returning
        # one is an explicit single-chain convention, not a convergence claim.
        "r_hat": [1.0] * d,
        "r_hat_note": "single-chain convention; run independent chains for diagnostic R-hat",
        "n_draws": n,
    }


def _summary(samples: np.ndarray, diagnostics: dict[str, object]) -> dict[str, dict[str, float]]:
    means = samples.mean(axis=0)
    std = samples.std(axis=0, ddof=1) if len(samples) > 1 else np.zeros(samples.shape[1])
    raw_ess = diagnostics.get("effective_sample_size")
    ess = (
        np.asarray(raw_ess, dtype=float)
        if isinstance(raw_ess, (list, tuple, np.ndarray))
        else np.full(samples.shape[1], float(len(samples)))
    )
    return {
        str(i): {"mean": float(means[i]), "std": float(std[i]), "ess": float(ess[i])}
        for i in range(samples.shape[1])
    }


def _make_grad(log_prob: Callable[[np.ndarray], float], grad_log_prob: Callable | None) -> Callable:
    if grad_log_prob is not None:
        return lambda x: np.asarray(grad_log_prob(x), dtype=float)
    jax_fn = jax.grad(lambda value: log_prob(value))

    def grad(x: np.ndarray) -> np.ndarray:
        try:
            return np.asarray(jax_fn(jnp.asarray(x, dtype=float)), dtype=float)
        except (RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            warnings.warn(
                "jax.grad failed on the target log-probability; HMC/NUTS fall back to a "
                f"central finite-difference gradient ({type(exc).__name__}: {exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            eps = 1e-6
            result = np.empty_like(x)
            for i in range(x.size):
                delta = np.zeros_like(x)
                delta[i] = eps * max(1.0, abs(x[i]))
                result[i] = (log_prob(x + delta) - log_prob(x - delta)) / (2.0 * delta[i])
            return result

    return grad


def _leapfrog(
    x: np.ndarray, p: np.ndarray, step: float, grad: Callable
) -> tuple[np.ndarray, np.ndarray]:
    p_half = p + 0.5 * step * grad(x)
    new_x = x + step * p_half
    new_p = p_half + 0.5 * step * grad(new_x)
    return new_x, new_p


def sample_hmc(
    log_prob: Callable[[np.ndarray], float],
    initial_position: np.ndarray,
    *,
    grad_log_prob: Callable | None = None,
    n_samples: int = 1000,
    warmup: int = 500,
    step_size: float = 0.05,
    n_steps: int = 10,
    seed: int = 0,
    target_accept: float = 0.8,
) -> SamplingResult:
    """Draw from a small posterior with HMC and dual-averaging warmup.

    The step size adapts on the continuous accept probability
    ``min(1, exp(log_alpha))`` (Hoffman & Gelman Algorithm 5), and
    ``diagnostics["acceptance_rate"]`` reports the post-warmup mean of that
    probability rather than the mean of the 0/1 Metropolis coins.
    """

    if n_samples < 1 or warmup < 0 or n_steps < 1 or step_size <= 0:
        raise ValueError("invalid HMC sample, warmup, n_steps, or step_size")
    rng = np.random.default_rng(seed)
    grad = _make_grad(log_prob, grad_log_prob)
    x = np.asarray(initial_position, dtype=float).copy()
    current_lp = float(log_prob(x))
    draws: list[np.ndarray] = []
    accepts: list[float] = []
    divergences = 0
    log_step = np.log(step_size)
    mu = np.log(10.0 * step_size)
    hbar = 0.0
    log_step_bar = log_step
    gamma, t0, kappa = 0.05, 10.0, 0.75
    total = warmup + n_samples
    for iteration in range(1, total + 1):
        momentum = rng.normal(size=x.size)
        old_energy = -current_lp + 0.5 * float(np.dot(momentum, momentum))
        proposal_x, proposal_p = x.copy(), momentum.copy()
        # Jitter the trajectory length around n_steps (Neal 2011). A fixed length
        # can resonate with the leapfrog frequency of a stiff direction, where the
        # trajectory returns to its starting point with almost no energy error --
        # so the acceptance stays high while the chain barely moves.
        half = max(1, n_steps // 2)
        trajectory_steps = int(rng.integers(max(1, n_steps - half), n_steps + half + 1))
        try:
            step = float(np.exp(log_step))
            g = grad(proposal_x)
            if not np.all(np.isfinite(g)):
                accept_probability = 0.0
                divergences += 1
            else:
                proposal_p = proposal_p + 0.5 * step * g
                finite_traj = True
                for step_idx in range(trajectory_steps):
                    proposal_x = proposal_x + step * proposal_p
                    if not np.all(np.isfinite(proposal_x)):
                        finite_traj = False
                        break
                    g = grad(proposal_x)
                    if not np.all(np.isfinite(g)):
                        finite_traj = False
                        break
                    if step_idx < trajectory_steps - 1:
                        proposal_p = proposal_p + step * g
                    else:
                        proposal_p = proposal_p + 0.5 * step * g
                if not finite_traj or not np.all(np.isfinite(proposal_p)):
                    accept_probability = 0.0
                    divergences += 1
                else:
                    proposal_lp = float(log_prob(proposal_x))
                    new_energy = -proposal_lp + 0.5 * float(np.dot(proposal_p, proposal_p))
                    if not np.isfinite(new_energy):
                        accept_probability = 0.0
                        divergences += 1
                    else:
                        energy_diff = old_energy - new_energy
                        log_alpha = min(0.0, energy_diff)
                        accept_probability = float(np.exp(log_alpha))
                        if np.log(rng.random()) < log_alpha:
                            x, current_lp = proposal_x, proposal_lp
                        if energy_diff < -1000.0:
                            divergences += 1
        except (FloatingPointError, ValueError, OverflowError):
            accept_probability = 0.0
            divergences += 1
        if iteration <= warmup:
            weight = 1.0 / (iteration + t0)
            # Dual averaging adapts on the continuous accept probability
            # min(1, exp(log_alpha)), matching Hoffman & Gelman Algorithm 5;
            # the 0/1 Metropolis coin only decides the state update.
            hbar = (1.0 - weight) * hbar + weight * (target_accept - accept_probability)
            log_step = mu - np.sqrt(iteration) / gamma * hbar
            eta = iteration ** (-kappa)
            log_step_bar = eta * log_step + (1.0 - eta) * log_step_bar
            if iteration == warmup:
                # Freeze the averaged step before the first sampling iteration.
                log_step = log_step_bar
        else:
            draws.append(x.copy())
            accepts.append(accept_probability)
    samples = np.asarray(draws)
    diagnostics = _stats(samples, accepts, divergences)
    diagnostics["step_size"] = float(np.exp(log_step))
    return SamplingResult(samples, "hmc", seed, warmup, diagnostics, _summary(samples, diagnostics))


def _uturn_interval(
    x_minus: np.ndarray,
    x_plus: np.ndarray,
    p_minus: np.ndarray,
    p_plus: np.ndarray,
) -> bool:
    """Return whether a doubly-extended Hamiltonian interval satisfies the U-turn stop criterion."""
    delta = x_plus - x_minus
    return bool(np.dot(delta, p_minus) < 0.0 or np.dot(delta, p_plus) < 0.0)


def _build_nuts_tree(
    x: np.ndarray,
    p: np.ndarray,
    log_u: float,
    direction: float,
    depth: int,
    step_size: float,
    old_joint: float,
    log_prob: Callable[[np.ndarray], float],
    grad: Callable,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    float,
    int,
    bool,
]:
    """Build one symmetric Hoffman-Gelman NUTS binary tree subtree."""
    if depth == 0:
        try:
            x_next, p_next = _leapfrog(x, p, direction * step_size, grad)
            lp_next = float(log_prob(x_next))
            joint = lp_next - 0.5 * float(np.dot(p_next, p_next))
            divergent = (
                (not np.all(np.isfinite(x_next)))
                or (not np.isfinite(joint))
                or (joint - old_joint < -1000.0)
            )
        except (FloatingPointError, ValueError, OverflowError):
            return x.copy(), p.copy(), x.copy(), p.copy(), x.copy(), 0, 0, 0.0, 1, True
        if divergent:
            return x_next, p_next, x_next, p_next, x.copy(), 0, 0, 0.0, 1, True
        valid = 1 if log_u <= joint else 0
        stop = 1 if joint >= log_u - 1000.0 else 0
        alpha = float(np.exp(min(0.0, joint - old_joint)))
        return x_next, p_next, x_next, p_next, x_next, valid, stop, alpha, 1, False

    (
        x_minus,
        p_minus,
        x_plus,
        p_plus,
        proposal,
        n_valid,
        stop,
        alpha,
        n_alpha,
        divergent,
    ) = _build_nuts_tree(
        x, p, log_u, direction, depth - 1, step_size, old_joint, log_prob, grad, rng
    )
    if stop == 1:
        if direction < 0.0:
            x_minus, p_minus, _, _, proposal2, n2, s2, a2, na2, div2 = _build_nuts_tree(
                x_minus,
                p_minus,
                log_u,
                direction,
                depth - 1,
                step_size,
                old_joint,
                log_prob,
                grad,
                rng,
            )
        else:
            _, _, x_plus, p_plus, proposal2, n2, s2, a2, na2, div2 = _build_nuts_tree(
                x_plus,
                p_plus,
                log_u,
                direction,
                depth - 1,
                step_size,
                old_joint,
                log_prob,
                grad,
                rng,
            )
        total = n_valid + n2
        if total > 0 and rng.random() < (n2 / total):
            proposal = proposal2
        alpha += a2
        n_alpha += na2
        n_valid = total
        divergent = divergent or div2
        stop = s2 * int(not _uturn_interval(x_minus, x_plus, p_minus, p_plus))
    return x_minus, p_minus, x_plus, p_plus, proposal, n_valid, stop, alpha, n_alpha, divergent


def sample_nuts(
    log_prob: Callable[[np.ndarray], float],
    initial_position: np.ndarray,
    *,
    grad_log_prob: Callable | None = None,
    n_samples: int = 1000,
    warmup: int = 500,
    step_size: float = 0.05,
    max_tree_depth: int = 8,
    seed: int = 0,
    target_accept: float = 0.8,
) -> SamplingResult:
    """Draw using recursive tree-doubling No-U-Turn Hamiltonian trajectories.

    Follows Algorithm 3 of Hoffman & Gelman (2014) with symmetric forward/backward
    tree doubling, slice sampling over valid leaves, divergence rejection, and
    dual-averaging warmup step-size adaptation.
    """

    if n_samples < 1 or warmup < 0 or step_size <= 0 or max_tree_depth < 1:
        raise ValueError("invalid NUTS sample, warmup, step_size, or max_tree_depth")
    rng = np.random.default_rng(seed)
    grad = _make_grad(log_prob, grad_log_prob)
    x = np.asarray(initial_position, dtype=float).copy()
    current_lp = float(log_prob(x))
    log_step = np.log(step_size)
    log_step_bar = log_step
    hbar = 0.0
    mu = np.log(10.0 * step_size)
    gamma, t0, kappa = 0.05, 10.0, 0.75
    draws: list[np.ndarray] = []
    accepts: list[float] = []
    divergences = 0
    tree_depths: list[int] = []
    total = warmup + n_samples
    for iteration in range(1, total + 1):
        momentum = rng.normal(size=x.size)
        old_joint = current_lp - 0.5 * float(np.dot(momentum, momentum))
        log_u = old_joint + np.log(rng.random())
        x_minus, p_minus = x.copy(), momentum.copy()
        x_plus, p_plus = x.copy(), momentum.copy()
        proposal_x = x.copy()
        n_valid = 1
        stop = 1
        alpha_sum = 0.0
        n_alpha = 0
        depth_reached = 0
        divergent = False
        current_step = float(np.exp(log_step))
        for depth in range(max_tree_depth):
            if stop != 1:
                break
            direction = -1.0 if rng.random() < 0.5 else 1.0
            if direction < 0.0:
                x_minus, p_minus, _, _, x_sub, n_sub, s_sub, a_sub, na_sub, div_sub = (
                    _build_nuts_tree(
                        x_minus,
                        p_minus,
                        log_u,
                        direction,
                        depth,
                        current_step,
                        old_joint,
                        log_prob,
                        grad,
                        rng,
                    )
                )
            else:
                _, _, x_plus, p_plus, x_sub, n_sub, s_sub, a_sub, na_sub, div_sub = (
                    _build_nuts_tree(
                        x_plus,
                        p_plus,
                        log_u,
                        direction,
                        depth,
                        current_step,
                        old_joint,
                        log_prob,
                        grad,
                        rng,
                    )
                )
            if s_sub == 1 and rng.random() < min(1.0, n_sub / max(n_valid, 1)):
                proposal_x = x_sub
            n_valid += n_sub
            alpha_sum += a_sub
            n_alpha += na_sub
            divergent = divergent or div_sub
            stop = s_sub * int(not _uturn_interval(x_minus, x_plus, p_minus, p_plus))
            depth_reached = depth + 1
        x = proposal_x
        current_lp = float(log_prob(x))
        accept_probability = alpha_sum / max(n_alpha, 1)
        if divergent:
            divergences += 1
        if iteration <= warmup:
            weight = 1.0 / (iteration + t0)
            hbar = (1.0 - weight) * hbar + weight * (target_accept - accept_probability)
            log_step = mu - np.sqrt(iteration) / gamma * hbar
            eta = iteration ** (-kappa)
            log_step_bar = eta * log_step + (1.0 - eta) * log_step_bar
            if iteration == warmup:
                # Freeze the dual-averaged step size before the first sampling
                # iteration; previously the first post-warmup trajectory still
                # used the last raw dual-averaging iterate.
                log_step = log_step_bar
        else:
            draws.append(x.copy())
            accepts.append(accept_probability)
            tree_depths.append(depth_reached)
    samples = np.asarray(draws)
    diagnostics = _stats(samples, accepts, divergences)
    diagnostics["step_size"] = float(np.exp(log_step))
    diagnostics["max_tree_depth"] = max_tree_depth
    diagnostics["mean_tree_depth"] = float(np.mean(tree_depths)) if tree_depths else 0.0
    return SamplingResult(
        samples, "nuts", seed, warmup, diagnostics, _summary(samples, diagnostics)
    )


hmc_sample = sample_hmc
nuts_sample = sample_nuts

__all__ = [
    "SamplingResult",
    "hmc_sample",
    "nuts_sample",
    "r_hat",
    "sample_hmc",
    "sample_nuts",
    "summarize_chains",
]
