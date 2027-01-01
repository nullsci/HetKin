#!/usr/bin/env python3
"""Compile-time diagnostic codes, remediation text, and structured reports.

The detailed-balance report at the bottom is the single source of truth
for log-equilibrium residuals of explicitly-reversible reactions with
user-supplied reverse kinetics: the compile-time validator and the
``hetkin doctor detailed-balance`` CLI both read from it, so a warning
and a report can never disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax.numpy as jnp

from hetkin.core import ReactionNetwork, ThermoKineticParameters
from hetkin.core.thermo import (
    activation_barriers,
    effective_reaction_free_energies,
    reverse_activation_barriers,
)
from hetkin.core.units import K_B_EV
from hetkin.schema import ConditionSet, ProblemDefinition
from hetkin.schema.thermo import ReactionKinetics

_COMPILE_REMEDIATIONS: dict[str, str] = {
    "compile.species.unknown": (
        "Declare every referenced species under `chemistry.species` with the correct phase."
    ),
    "compile.reaction.unbalanced": (
        "Balance each elementary reaction in atom, charge, and explicit site-family units or "
        "declare a documented balance_waiver for an intentional open-system reaction."
    ),
    "compile.reaction.balance_incomplete": (
        "Declare SpeciesDef.formula for every referenced species before claiming elemental balance."
    ),
    "compile.reaction.element_unbalanced": (
        "Correct the declared formulas/stoichiometry or document the intentional open-system "
        "element exchange in reaction metadata.balance_waiver."
    ),
    "compile.reaction.charge_unbalanced": (
        "Correct species charges/stoichiometry or explicitly waive charge conservation for a "
        "documented reservoir or virtual-carrier reaction."
    ),
    "compile.reaction.site_unbalanced": (
        "Balance occupancy for each explicitly declared site family, including SpeciesDef.site_occupancy."
    ),
    "compile.coverage.sum_exceeds_one": (
        "Normalize mean-field initial coverages so surface fractions sum to one (within tolerance)."
    ),
    "compile.thermo.missing": (
        "Provide `ParameterSet` records (species thermo / reaction kinetics) for each species and reaction."
    ),
    "compile.reactor.contract_invalid": (
        "Fill `problem.metadata.reactor_contract` with geometry, gas state, and executable fields "
        "required for the selected reactor_type / reactor_mode."
    ),
    "compile.lattice.arity_mismatch": (
        "Ensure lattice reactions consume one or two surface participants matching the lattice model."
    ),
    "meanfield.polarization.execution_failed": (
        "Check `polarization_sweep` metadata (u_min/u_max/site_density_per_cm2) and electrochem adjustments."
    ),
    "validation.prepare_failed": (
        "Run `hetkin validate` on the case to capture the prepare-stage error and compare against schema docs."
    ),
}


class ReactionBalanceWarning(UserWarning):
    """Structured warning for incomplete legacy reaction-balance declarations."""


@dataclass(frozen=True, slots=True)
class CompileDiagnostic:
    """Structured compile diagnostic (stable code + remediation)."""

    code: str
    severity: str
    message: str
    remediation: str


def remediation_for_status_code(code: str | None) -> str | None:
    """Return remediation text for a failure status_code, if registered."""

    if code is None:
        return None
    key = str(code).strip()
    return _COMPILE_REMEDIATIONS.get(key)


def list_compile_status_codes() -> dict[str, str]:
    """Return a copy of the built-in compile/failure code remediation table."""

    return dict(_COMPILE_REMEDIATIONS)


__all__ = [
    "CompileDiagnostic",
    "ReactionBalanceWarning",
    "list_compile_status_codes",
    "remediation_for_status_code",
]


# ---------------------------------------------------------------------------
# Detailed-balance report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DetailedBalanceEntry:
    """One explicitly-reversible reaction's kinetic vs thermodynamic log Keq."""

    reaction: str
    log_keq_kinetic: float
    log_keq_thermodynamic: float

    @property
    def residual(self) -> float:
        return abs(self.log_keq_kinetic - self.log_keq_thermodynamic)


@dataclass(frozen=True, slots=True)
class DetailedBalanceReport:
    """Per-reaction detailed-balance residuals at one temperature."""

    temperature_k: float
    tolerance: float
    entries: tuple[DetailedBalanceEntry, ...]
    physics_policy_overridden: bool = False

    @property
    def max_residual(self) -> float:
        return max((entry.residual for entry in self.entries), default=0.0)

    @property
    def n_violated(self) -> int:
        return sum(1 for entry in self.entries if entry.residual > self.tolerance)

    @property
    def violated_reactions(self) -> tuple[str, ...]:
        return tuple(entry.reaction for entry in self.entries if entry.residual > self.tolerance)


def explicit_detailed_balance_entries(
    problem: ProblemDefinition,
    *,
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    temperature_k: float,
    reaction_kinetics: tuple[ReactionKinetics, ...] = (),
) -> tuple[DetailedBalanceEntry, ...]:
    """Log-equilibrium residuals for every explicitly-reversible reaction.

    Reactions without explicit reverse kinetics (``reverse_barrier_ev``
    unset) are excluded: their reverse rates derive from thermodynamics and
    satisfy detailed balance by construction. The formula is the single
    source of truth shared with the compile-time validator.
    """
    kinetics_by_reaction = {item.reaction: item for item in reaction_kinetics}
    temperature = float(temperature_k)
    k_t = K_B_EV * temperature
    log_temperature = math.log(temperature)
    coverages = jnp.zeros((network.n_species,), dtype=float)
    forward_activation = activation_barriers(
        network, parameters, coverages, temperature=temperature
    )
    reverse_activation = reverse_activation_barriers(
        network,
        parameters,
        coverages,
        temperature=temperature,
    )
    delta_g = effective_reaction_free_energies(network, parameters)
    reverse_prefactor_log = jnp.asarray(parameters.reverse_prefactor_log, dtype=float)
    forward_temperature_exponent = jnp.asarray(parameters.forward_temperature_exponent, dtype=float)
    reverse_temperature_exponent = jnp.asarray(parameters.reverse_temperature_exponent, dtype=float)
    entries: list[DetailedBalanceEntry] = []
    for index, reaction_name in enumerate(network.reaction_labels):
        kinetics = kinetics_by_reaction.get(reaction_name)
        reaction = problem.chemistry.reactions_by_name[reaction_name]
        if kinetics is None or not reaction.reversible or kinetics.reverse_barrier_ev is None:
            continue
        log_keq_kinetic = (
            float(parameters.prefactor_log[index])
            - float(reverse_prefactor_log[index])
            + (
                float(forward_temperature_exponent[index])
                - float(reverse_temperature_exponent[index])
            )
            * log_temperature
            - (float(forward_activation[index]) - float(reverse_activation[index])) / k_t
        )
        log_keq_thermodynamic = -float(delta_g[index]) / k_t
        entries.append(
            DetailedBalanceEntry(
                reaction=reaction_name,
                log_keq_kinetic=log_keq_kinetic,
                log_keq_thermodynamic=log_keq_thermodynamic,
            )
        )
    return tuple(entries)


def detailed_balance_report(
    problem: ProblemDefinition,
    *,
    temperature_k: float | None = None,
    tolerance: float = 1.0e-4,
) -> DetailedBalanceReport:
    """Compile the problem and report per-reaction balance residuals.

    ``temperature_k`` defaults to the problem's active condition
    temperature. Compilation runs first, so the report always describes the
    same kinetics the executor sees (and STRICT-policy violations raise
    from compilation, not from the report).
    """
    import dataclasses

    from hetkin.compile.compiler import CompiledMeanfieldProblem, compile_problem
    from hetkin.schema import ValidationPolicy

    policy_overridden = problem.physics_policy is ValidationPolicy.STRICT
    compile_target = (
        dataclasses.replace(problem, physics_policy=ValidationPolicy.WARN)
        if policy_overridden
        else problem
    )
    compiled = compile_problem(compile_target)
    if not isinstance(compiled, CompiledMeanfieldProblem):
        raise TypeError("detailed-balance report requires a mean-field problem")
    model = compiled.build_model()
    parameters = compiled.build_runtime_parameters()
    conditions = problem.conditions
    if temperature_k is not None:
        resolved_temperature = float(temperature_k)
    elif isinstance(conditions, ConditionSet):
        resolved_temperature = float(conditions.temperature_k)
    else:
        raise TypeError(
            "detailed-balance report requires --temperature for problems without "
            "ConditionSet conditions"
        )
    entries = explicit_detailed_balance_entries(
        problem,
        network=model.network,
        parameters=parameters,
        temperature_k=resolved_temperature,
        reaction_kinetics=problem.thermo.reaction_kinetics,
    )
    report = DetailedBalanceReport(
        temperature_k=resolved_temperature,
        tolerance=float(tolerance),
        entries=entries,
    )
    object.__setattr__(report, "physics_policy_overridden", policy_overridden)
    return report


def detailed_balance_scan(
    problem: ProblemDefinition,
    *,
    temperatures: tuple[float, ...],
    tolerance: float = 1.0e-4,
) -> list[DetailedBalanceReport]:
    """Report residuals at each temperature in an operating window.

    Residuals of the exp(-dG/kT) terms shrink as T grows, so a mechanism
    can pass at combustion temperatures yet fail near ambient conditions;
    the scan screens the whole window in one call.
    """
    return [
        detailed_balance_report(problem, temperature_k=temperature, tolerance=tolerance)
        for temperature in temperatures
    ]
