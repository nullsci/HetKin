#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Fisher-information screening of elementary steps for large mechanisms.

For a mechanism whose steady-state observables ``r_j`` (per-reaction net rates
or species production rates) are measured with log-normal noise, the Fisher
information matrix with respect to the per-reaction forward-rate scaling
parameters ``delta_i`` (``k_f,i -> k_f,i * exp(delta_i)``) is

    F_ij = sum_obs (d ln r_obs / d delta_i) * (d ln r_obs / d delta_j)

computed via ``jax.jacfwd`` (the batched equivalent of ``jax.vmap`` over
``jax.grad``) through the implicit-function-theorem differentiable steady
state.  The diagonal ``F_ii`` ranks how identifiable each step's rate constant
is from net-rate measurements; for a linear mechanism all net rates coincide at
steady state, so ``F_ii`` is proportional to ``(d ln r_net / d ln k_f,i)^2`` and
the ranking complements the degree of rate control (the rate-limiting step is
both the largest |DRC| and the most identifiable).  Experimental: intended for
pre-screening large mechanisms (hundreds of steps) before a full DRC sweep.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp

from hetkin.core import ThermoKineticParameters

from .drc import _ift_log_observable_jacobian
from .sensitivity import (
    _resolve_gas_pressures,
    _resolve_runtime_parameters,
    _resolve_temperature,
)

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel


@dataclass(frozen=True, slots=True)
class FisherInformationResult:
    """Fisher information of the observable set w.r.t. per-reaction scaling."""

    matrix: jax.Array
    """Fisher information matrix, shape ``(n_reactions, n_reactions)``."""

    diagonal: dict[str, float]
    """Diagonal ``F_ii`` per reaction label."""

    ranking: tuple[str, ...]
    """Reaction labels sorted by descending diagonal."""


def _log_observables(
    model: MicrokineticModel,
    theta_diff: jax.Array,
    parameters: ThermoKineticParameters,
    *,
    temperature: float,
    gas_pressures: jax.Array,
    observables: str,
) -> jax.Array:
    if observables == "net_rates":
        rates = model.net_rates_array(
            theta_diff,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        return jnp.log(jnp.abs(rates) + 1.0e-300)
    if observables == "species_rates":
        gas = model.gas_source_terms(
            theta_diff,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        surface = model.surface_source_terms(
            theta_diff,
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        rates = jnp.concatenate([gas, surface])
        # At steady state the surface production rates vanish (they are the
        # solver residual), so they carry no information: keep only
        # observables whose magnitude is resolvable above the residual scale.
        scale = jnp.max(jnp.abs(rates))
        keep = jnp.abs(rates) > 1.0e-8 * jnp.maximum(scale, 1.0e-300)
        return jnp.where(keep, jnp.log(jnp.abs(rates) + 1.0e-300), 0.0)
    raise ValueError(f"observables must be 'net_rates' or 'species_rates', got {observables!r}")


def fisher_information(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
    observables: Literal["net_rates", "species_rates"] = "net_rates",
) -> FisherInformationResult:
    """Fisher information of steady-state observables w.r.t. per-reaction scaling.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    parameters:
        Optional runtime parameters; defaults to ``model.build_runtime_parameters``.
    temperature:
        Overrides the model temperature (K).
    gas_partial_pressures:
        Overrides the gas partial pressures (bar).
    initial_guess:
        Initial coverage guess for the steady-state solve.
    observables:
        ``"net_rates"`` (default) uses the log net rate of every elementary
        step; ``"species_rates"`` uses the log gas + surface production rates.

    Returns
    -------
    FisherInformationResult
        Full matrix, per-reaction diagonal, and descending ranking.  The
        diagonal is the recommended reaction-screening score for large
        mechanisms.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)

    def log_observables(
        model: MicrokineticModel,
        theta: jax.Array,
        perturbed: ThermoKineticParameters,
    ) -> jax.Array:
        return _log_observables(
            model,
            theta,
            perturbed,
            temperature=temperature,
            gas_pressures=gas_pressures,
            observables=observables,
        )

    jacobian = _ift_log_observable_jacobian(
        model,
        parameters=parameters,
        temperature=temperature,
        gas_pressures=gas_pressures,
        initial_guess=initial_guess,
        perturbed_parameters_fn=lambda params, delta: replace(
            params, prefactor_log=params.prefactor_log + delta
        ),
        log_observables_fn=log_observables,
    )  # (n_observables, n_reactions)
    matrix = jacobian.T @ jacobian
    diagonal_array = jnp.diag(matrix)
    labels = tuple(model.network.reaction_labels)
    diagonal = {label: float(diagonal_array[i]) for i, label in enumerate(labels)}
    order = tuple(labels[i] for i in jnp.argsort(-diagonal_array))
    return FisherInformationResult(
        matrix=jnp.asarray(matrix, dtype=float),
        diagonal=diagonal,
        ranking=order,
    )
