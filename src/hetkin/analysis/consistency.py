#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Thermodynamic consistency checks for reaction networks.

Verifies free-energy cycle closure (Hess's law) and detailed balance
(kinetic vs thermodynamic equilibrium constants).  Analogous to the
consistency audit that CatMAP performs by default.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax.numpy as jnp

from hetkin.core.thermo import (
    activation_barriers,
    effective_reaction_free_energies,
    reaction_free_energies,
    reverse_activation_barriers,
)
from hetkin.core.types import ReactionNetwork, ThermoKineticParameters
from hetkin.core.units import K_B_EV


@dataclass(frozen=True, slots=True)
class CycleViolation:
    cycle_reactions: tuple[str, ...]
    expected_sum_ev: float
    actual_sum_ev: float
    deviation_ev: float


@dataclass(frozen=True, slots=True)
class DetailedBalanceViolation:
    reaction_label: str
    keq_kinetic: float
    keq_thermodynamic: float
    log_ratio: float


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    cycle_violations: tuple[CycleViolation, ...]
    detailed_balance_violations: tuple[DetailedBalanceViolation, ...]
    is_consistent: bool


def check_free_energy_cycles(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    temperature: float,
    tolerance_ev: float = 1.0e-4,
) -> list[CycleViolation]:
    """Find independent cycles via null-space of stoichiometric matrix.

    For each cycle, verify sum of reaction free energies is zero.
    """
    del temperature

    stoich = jnp.asarray(network.stoichiometric_matrix, dtype=float)
    dg = reaction_free_energies(network, parameters.species_energies)

    _u, s, vt = jnp.linalg.svd(stoich, full_matrices=True)

    rank_tol = float(jnp.max(s)) * max(stoich.shape) * 1.0e-12 if s.size > 0 else 0.0
    null_indices = [int(i) for i in range(len(s)) if float(s[i]) < rank_tol] + list(
        range(len(s), int(vt.shape[0]))
    )

    violations: list[CycleViolation] = []
    for idx in null_indices:
        cycle_vec = jnp.asarray(vt[idx], dtype=float)
        cycle_sum = float(cycle_vec @ dg)

        if abs(cycle_sum) <= tolerance_ev:
            continue

        participating = [
            network.reaction_labels[j]
            for j in range(network.n_reactions)
            if abs(float(cycle_vec[j])) > 1.0e-10
        ]
        violations.append(
            CycleViolation(
                cycle_reactions=tuple(participating),
                expected_sum_ev=0.0,
                actual_sum_ev=cycle_sum,
                deviation_ev=abs(cycle_sum),
            )
        )
    return violations


def check_detailed_balance(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    temperature: float,
    tolerance: float = 1.0e-4,
) -> list[DetailedBalanceViolation]:
    """For each reversible step, verify kf/kr == exp(-DG/kT).

    The thermodynamic side uses the *effective* reaction free energies
    (including the per-reaction electrochemical potential shift and the free
    energy offset), exactly like the runtime barrier derivation the kinetic
    rate constants are built from, so electrochemical models are not flagged
    for the potential-dependent ``-nFE`` term.
    """

    kT = K_B_EV * temperature
    log_t = math.log(temperature)
    dg = effective_reaction_free_energies(network, parameters)
    rev_mask = jnp.asarray(network.reversible_mask, dtype=float)
    zero_covs = jnp.zeros((network.n_species,), dtype=float)

    prefactor_log_fwd = jnp.asarray(parameters.prefactor_log, dtype=float)
    prefactor_log_rev = jnp.asarray(parameters.reverse_prefactor_log, dtype=float)
    exp_fwd = jnp.asarray(parameters.forward_temperature_exponent, dtype=float)
    exp_rev = jnp.asarray(parameters.reverse_temperature_exponent, dtype=float)
    ea_fwd = activation_barriers(network, parameters, zero_covs)
    ea_rev = reverse_activation_barriers(network, parameters, zero_covs, temperature=temperature)

    violations: list[DetailedBalanceViolation] = []
    for i in range(network.n_reactions):
        if float(rev_mask[i]) < 0.5:
            continue

        ea_rev_i = float(ea_rev[i])
        if not jnp.isfinite(ea_rev_i):
            continue

        log_keq_kinetic = (
            float(prefactor_log_fwd[i])
            - float(prefactor_log_rev[i])
            + (float(exp_fwd[i]) - float(exp_rev[i])) * log_t
            - (float(ea_fwd[i]) - ea_rev_i) / kT
        )
        log_keq_thermo = -float(dg[i]) / kT

        log_ratio = abs(log_keq_kinetic - log_keq_thermo)

        if log_ratio <= tolerance:
            continue

        violations.append(
            DetailedBalanceViolation(
                reaction_label=network.reaction_labels[i],
                keq_kinetic=float(jnp.exp(log_keq_kinetic)),
                keq_thermodynamic=float(jnp.exp(log_keq_thermo)),
                log_ratio=log_ratio,
            )
        )
    return violations


def check_thermodynamic_consistency(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    temperature: float,
    tolerance_ev: float = 1.0e-4,
) -> ConsistencyReport:
    """Run all consistency checks."""

    cycle_violations = check_free_energy_cycles(
        network, parameters, temperature=temperature, tolerance_ev=tolerance_ev
    )
    db_violations = check_detailed_balance(
        network, parameters, temperature=temperature, tolerance=tolerance_ev
    )
    return ConsistencyReport(
        cycle_violations=tuple(cycle_violations),
        detailed_balance_violations=tuple(db_violations),
        is_consistent=len(cycle_violations) == 0 and len(db_violations) == 0,
    )
