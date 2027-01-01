#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Thermodynamic degree of rate control (TDRC) for mean-field models.

The kinetic DRC (``degree_rate_control``, see :mod:`hetkin.analysis.sensitivity`)
perturbs transition-state energies, which scales ``k_f,i`` and ``k_r,i`` by
equal factors and therefore holds the equilibrium constant ``K_i`` fixed.  The
thermodynamic DRC is the complementary probe: it perturbs reaction free
energies through the least-norm species-energy displacement satisfying

    delta G_i = -kT * delta_i

so that ``K_i -> K_i * exp(delta_i)``.  This representation remains effective
when reverse barriers are derived from the ``NaN`` detailed-balance sentinel.
This is the reaction-level analogue of Campbell's
intermediate-level thermodynamic DRC (Campbell, JACS 2009, 131, 8077):

    X_TDRC,i = d ln(r_target) / d ln K_i

evaluated at ``delta = 0`` via ``jax.grad`` through the implicit-function-theorem
differentiable steady state.  For a reversible step this equals
``1/2 * (d ln r / d ln k_f,i - d ln r / d ln k_r,i)``; for an irreversible step
the reverse constant is masked and only the halved forward shift survives.

Convention: ``X_TDRC,i > 0`` means that making step ``i`` more exergonic
(increasing ``K_i``) increases the target rate.

Implementation note: the perturbation is applied to species free energies.
This is the only representation that remains thermodynamically effective when
the reverse barrier is the ``NaN`` detailed-balance sentinel, because runtime
reverse-barrier derivation intentionally cancels arbitrary prefactor changes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp

from hetkin.core import (
    ReactionNetwork,
    ThermoKineticParameters,
    activation_barriers,
    reverse_activation_barriers,
)

from .sensitivity import (
    _K_B_EV,
    _resolve_gas_pressures,
    _resolve_runtime_parameters,
    _resolve_temperature,
    _solve_ift_linear,
    _solve_steady_state_robust,
    _target_index,
)

if TYPE_CHECKING:
    from hetkin.meanfield.model import MicrokineticModel


def _ift_log_observable_jacobian(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters,
    temperature: float,
    gas_pressures: jax.Array,
    initial_guess: jax.Array | None,
    perturbed_parameters_fn: Callable[
        [ThermoKineticParameters, jax.Array], ThermoKineticParameters
    ],
    log_observables_fn: Callable[
        [MicrokineticModel, jax.Array, ThermoKineticParameters], jax.Array
    ],
) -> jax.Array:
    """Implicit-function-theorem Jacobian with concrete solves only.

    The steady-state coverage is solved once at the reference parameters
    (eager, concrete), then ``d theta / d delta = -J^{-1} dF/ddelta`` is
    evaluated in closed form (``F`` the surface source terms, ``J`` its
    coverage Jacobian) and chained through the log-observable function.  The
    result is the exact steady-state sensitivity ``d log-observables /
    d delta`` with no solve inside the traced region, so it is immune to
    Newton stalls of the traced solver.
    """

    zero = jnp.zeros((int(parameters.base_activation_energy.shape[0]),), dtype=float)
    theta_ss = _solve_steady_state_robust(
        model,
        parameters=parameters,
        temperature=temperature,
        gas_pressures=gas_pressures,
        initial_guess=initial_guess,
    )
    if model.n_adsorbates == 0:
        d_theta = jnp.zeros((0, zero.shape[0]), dtype=float)
    else:

        def residual(theta: jax.Array) -> jax.Array:
            return model.surface_source_terms(
                theta,
                parameters=parameters,
                temperature=temperature,
                gas_partial_pressures=gas_pressures,
            )

        jacobian = jax.jacfwd(residual)(theta_ss)

        def residual_at_perturbed(delta: jax.Array) -> jax.Array:
            return model.surface_source_terms(
                theta_ss,
                parameters=perturbed_parameters_fn(parameters, delta),
                temperature=temperature,
                gas_partial_pressures=gas_pressures,
            )

        d_f_d_delta = jax.jacfwd(residual_at_perturbed)(zero)
        d_theta = -_solve_ift_linear(jacobian, d_f_d_delta)

    def log_observables(delta: jax.Array) -> jax.Array:
        theta_linearized = theta_ss + d_theta @ delta
        perturbed = perturbed_parameters_fn(parameters, delta)
        return cast(jax.Array, log_observables_fn(model, theta_linearized, perturbed))

    return cast(jax.Array, jax.jacfwd(log_observables)(zero))


def _apply_equilibrium_shift(
    parameters: ThermoKineticParameters,
    *,
    species_shift: jax.Array,
    desired_delta_ln_k: jax.Array,
    kT: float,
    network: ReactionNetwork,
) -> ThermoKineticParameters:
    """Apply a species shift plus any residual rate-level equilibrium correction."""

    reversible = jnp.asarray(network.reversible_mask, dtype=float)
    coverages = jnp.zeros((network.n_species,), dtype=float)
    temperature = kT / _K_B_EV
    shifted = replace(parameters, species_energies=parameters.species_energies + species_shift)

    forward_before = activation_barriers(network, parameters, coverages)
    reverse_before = reverse_activation_barriers(
        network,
        parameters,
        coverages,
        temperature=temperature,
    )
    forward_after = activation_barriers(network, shifted, coverages)
    reverse_after = reverse_activation_barriers(
        network,
        shifted,
        coverages,
        temperature=temperature,
    )
    natural_delta_ln_k = -((forward_after - reverse_after) - (forward_before - reverse_before)) / kT
    # A NaN reverse-barrier sentinel derives k_r from thermodynamics, including
    # the prefactor ratio; a prefactor correction would therefore cancel
    # itself. Dependent cycles are intentionally projected onto the
    # thermodynamically realizable species-energy manifold. Only finite,
    # explicitly configured reverse channels need a residual rate-level split.
    explicit_reverse = jnp.isfinite(
        jnp.asarray(parameters.reverse_activation_energy, dtype=float)
    ).astype(float)
    residual = (
        (jnp.asarray(desired_delta_ln_k, dtype=float) - natural_delta_ln_k)
        * reversible
        * explicit_reverse
    )
    half_residual = 0.5 * residual
    reverse_prefactor_log = (
        parameters.prefactor_log
        if parameters.reverse_prefactor_log is None
        else parameters.reverse_prefactor_log
    )
    return replace(
        shifted,
        prefactor_log=parameters.prefactor_log + half_residual,
        reverse_prefactor_log=reverse_prefactor_log - half_residual,
    )


def _tdrc_perturbed_params(
    parameters: ThermoKineticParameters,
    delta: jax.Array,
    kT: float,
    network: ReactionNetwork | None = None,
) -> ThermoKineticParameters:
    """Paired constant transformation for a pure equilibrium-constant shift.

    ``delta[i]`` requests an equilibrium-constant displacement. For runtime-
    derived reverse channels the request is projected onto the species-energy,
    thermodynamically realizable manifold (so dependent reaction cycles remain
    consistent). Finite explicit reverse channels receive a residual paired
    prefactor correction when species energies alone do not realize the
    requested displacement.
    """

    if network is None:
        raise ValueError("network is required for thermodynamic DRC perturbations")
    stoich = jnp.asarray(network.stoichiometric_matrix, dtype=float)
    reversible = jnp.asarray(network.reversible_mask, dtype=float)
    target_delta_g = -jnp.asarray(delta, dtype=float) * kT * reversible
    species_shift = jnp.linalg.pinv(stoich.T) @ target_delta_g
    return _apply_equilibrium_shift(
        parameters,
        species_shift=species_shift,
        desired_delta_ln_k=jnp.asarray(delta, dtype=float) * reversible,
        kT=kT,
        network=network,
    )


def thermodynamic_degree_rate_control(
    model: MicrokineticModel,
    *,
    parameters: ThermoKineticParameters | None = None,
    target_reaction: str | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
    initial_guess: jax.Array | None = None,
) -> dict[str, float]:
    """Thermodynamic degree of rate control ``X_TDRC,i = d ln r / d ln K_i``.

    Complementary to :func:`hetkin.analysis.degree_rate_control` (which holds
    ``K_i`` fixed and probes the transition states): the TDRC probes the
    equilibrium constants via the paired constant transformation.

    Parameters
    ----------
    model:
        Mean-field microkinetic model.
    parameters:
        Optional runtime parameters; defaults to ``model.build_runtime_parameters``.
    target_reaction:
        Reaction whose net rate is the observable; defaults to the first
        reaction in network order.
    temperature:
        Overrides the model temperature (K).
    gas_partial_pressures:
        Overrides the gas partial pressures (bar).
    initial_guess:
        Initial coverage guess for the steady-state solve.

    Returns
    -------
    dict[str, float]
        ``X_TDRC,i`` per reaction label.  Positive values indicate steps whose
        exergonicity (higher ``K_i``) accelerates the target rate.
    """

    temperature = _resolve_temperature(model, temperature)
    gas_pressures = _resolve_gas_pressures(model, gas_partial_pressures)
    parameters = _resolve_runtime_parameters(model, parameters, temperature=temperature)
    target_idx = _target_index(model, target_reaction)
    kT = _K_B_EV * temperature

    def log_rate(
        model: MicrokineticModel,
        theta: jax.Array,
        perturbed: ThermoKineticParameters,
    ) -> jax.Array:
        rates = model.net_rates_array(
            theta,
            parameters=perturbed,
            temperature=temperature,
            gas_partial_pressures=gas_pressures,
        )
        return jnp.log(jnp.abs(rates[target_idx]) + 1.0e-300)

    gradient = _ift_log_observable_jacobian(
        model,
        parameters=parameters,
        temperature=temperature,
        gas_pressures=gas_pressures,
        initial_guess=initial_guess,
        perturbed_parameters_fn=lambda params, delta: _tdrc_perturbed_params(
            params, delta, kT, model.network
        ),
        log_observables_fn=lambda m, theta, pert: log_rate(m, theta, pert),
    )
    return {label: float(gradient[i]) for i, label in enumerate(model.network.reaction_labels)}
