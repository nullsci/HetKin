#!/usr/bin/env python3
"""Low-level species, reaction, balance, and kinetics compilation helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import SupportsFloat, cast
import warnings

import jax
import jax.numpy as jnp

from hetkin.core import (
    CoverageInteractionModel,
    InteractionResponseParameters,
    Reaction,
    ReactionEquation,
    ReactionNetwork,
    ReactionTerm,
    SecondOrderCoverageInteraction,
    Species,
    SpeciesCoverageInteraction,
    SpeciesRole,
    ThermoKineticParameters,
)
from hetkin.core.coverage import ResponseFunctionName
from hetkin.core.electrochem_kinetics import (
    KINETICS_MODEL_BUTLER_VOLMER,
    double_layer_stark_shift,
    electrochem_free_energy_shift_ev,
    kinetics_model_code,
)
from hetkin.core.energies import parse_formula
from hetkin.core.network import pack_reaction_parameters, pack_species_energies
from hetkin.core.rates import compile_rate_families, hk_desorption_prefactor_and_exponent
from hetkin.core.sticking import sticking_prefactor_and_exponent
from hetkin.core.thermo import activation_barriers, reverse_activation_barriers
from hetkin.core.units import K_B_EV, LN_10
from hetkin.electrochem.barriers import smooth_max2, smooth_max3
from hetkin.schema import (
    ConditionSet,
    DoubleLayerCorrection,
    ElectrochemAdjustment,
    InitialState,
    ParameterSet,
    ProblemDefinition,
    ReactionDef,
    ReactionKinetics,
    SpeciesDef,
    SpeciesPhase,
    StoichTerm,
    TransitionStateScaling,
)
from hetkin.schema.validation import (
    SchemaValidationError,
    ValidationPolicy,
    ensure_finite,
    ensure_integer,
)

from .diagnostics import ReactionBalanceWarning


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"compiled numeric value has unsupported type {type(value).__name__}")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("compiled numeric value is not convertible to float") from exc


def _as_int(value: object) -> int:
    return ensure_integer(value, field_name="compiled integer value")


_PHASE_TO_ROLE = {
    SpeciesPhase.GAS: SpeciesRole.GAS,
    SpeciesPhase.SURFACE: SpeciesRole.SURFACE,
    SpeciesPhase.SITE: SpeciesRole.SITE,
    SpeciesPhase.ELECTROLYTE: SpeciesRole.ELECTROLYTE,
    SpeciesPhase.BULK: SpeciesRole.BULK,
}


_BALANCE_DIMENSIONS = frozenset({"elements", "charge", "sites"})


_BALANCE_TOLERANCE = 1.0e-8


def _reaction_balance_waiver(reaction: ReactionDef) -> frozenset[str]:
    raw = reaction.metadata.get("balance_waiver")
    if raw is None:
        return frozenset()
    if not isinstance(raw, Mapping):
        raise SchemaValidationError(
            f"reaction {reaction.name!r} metadata.balance_waiver must be an object"
        )
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise SchemaValidationError(
            f"reaction {reaction.name!r} metadata.balance_waiver requires a non-empty reason"
        )
    dimensions_raw = raw.get("dimensions")
    if dimensions_raw is None and raw.get("open_system") is True:
        return _BALANCE_DIMENSIONS
    if isinstance(dimensions_raw, str):
        dimensions = {dimensions_raw.strip().lower()}
    elif isinstance(dimensions_raw, Sequence) and not isinstance(
        dimensions_raw, (str, bytes, bytearray)
    ):
        dimensions = {str(value).strip().lower() for value in dimensions_raw}
    else:
        raise SchemaValidationError(
            f"reaction {reaction.name!r} metadata.balance_waiver requires dimensions or "
            "open_system=true"
        )
    if "all" in dimensions:
        dimensions = set(_BALANCE_DIMENSIONS)
    unknown = dimensions - _BALANCE_DIMENSIONS
    if unknown or not dimensions:
        raise SchemaValidationError(
            f"reaction {reaction.name!r} metadata.balance_waiver dimensions must be drawn from "
            f"{sorted(_BALANCE_DIMENSIONS)} or ['all']; got {sorted(dimensions)}"
        )
    return frozenset(dimensions)


def _reaction_side_totals(
    terms: Sequence[StoichTerm],
    species_by_name: Mapping[str, SpeciesDef],
) -> tuple[dict[str, float], float, dict[str, float]]:
    element_totals: dict[str, float] = {}
    charge_total = 0.0
    site_totals: dict[str, float] = {}
    for term in terms:
        species = species_by_name[term.species]
        coefficient = float(term.coefficient)
        if species.formula is not None:
            try:
                composition = parse_formula(species.formula)
            except ValueError as exc:
                raise SchemaValidationError(
                    f"species {species.name!r} has invalid formula {species.formula!r}: {exc}"
                ) from exc
            for element, count in composition.items():
                element_totals[element] = element_totals.get(element, 0.0) + coefficient * count
        charge_total += coefficient * float(species.charge)
        if species.site is not None:
            site_totals[species.site] = site_totals.get(species.site, 0.0) + (
                coefficient * float(species.site_occupancy)
            )
    return element_totals, charge_total, site_totals


def _balance_residual(
    reactant_totals: Mapping[str, float],
    product_totals: Mapping[str, float],
) -> dict[str, float]:
    keys = set(reactant_totals) | set(product_totals)
    return {
        key: product_totals.get(key, 0.0) - reactant_totals.get(key, 0.0)
        for key in sorted(keys)
        if abs(product_totals.get(key, 0.0) - reactant_totals.get(key, 0.0)) > _BALANCE_TOLERANCE
    }


def _validate_reaction_balances(problem: ProblemDefinition) -> None:
    species_by_name = problem.chemistry.species_by_name
    for reaction in problem.chemistry.reactions:
        waiver = _reaction_balance_waiver(reaction)
        referenced = [species_by_name[name] for name in reaction.referenced_species]
        declared_formulas = [species.formula is not None for species in referenced]
        missing_formula_names = sorted(
            species.name for species in referenced if species.formula is None
        )
        validate_elements = "elements" not in waiver and all(declared_formulas)
        if "elements" not in waiver and missing_formula_names:
            message = (
                f"[compile.reaction.balance_incomplete] reaction {reaction.name!r} cannot be "
                "element-balanced because SpeciesDef.formula is missing for: "
                + ", ".join(missing_formula_names)
            )
            partially_declared = any(declared_formulas)
            if partially_declared and problem.physics_policy is ValidationPolicy.STRICT:
                raise SchemaValidationError(message)
            warnings.warn(message, ReactionBalanceWarning, stacklevel=3)

        reactant_elements, reactant_charge, reactant_sites = _reaction_side_totals(
            reaction.reactants, species_by_name
        )
        product_elements, product_charge, product_sites = _reaction_side_totals(
            reaction.products, species_by_name
        )
        if validate_elements:
            element_residual = _balance_residual(reactant_elements, product_elements)
            if element_residual:
                raise SchemaValidationError(
                    f"[compile.reaction.element_unbalanced] reaction {reaction.name!r} has "
                    f"element residuals {element_residual}"
                )
        if "charge" not in waiver:
            charge_residual = product_charge - reactant_charge
            if abs(charge_residual) > _BALANCE_TOLERANCE:
                raise SchemaValidationError(
                    f"[compile.reaction.charge_unbalanced] reaction {reaction.name!r} has "
                    f"charge residual {charge_residual:g}"
                )
        if "sites" not in waiver and (reactant_sites or product_sites):
            site_residual = _balance_residual(reactant_sites, product_sites)
            if site_residual:
                raise SchemaValidationError(
                    f"[compile.reaction.site_unbalanced] reaction {reaction.name!r} has "
                    f"site-family occupancy residuals {site_residual}"
                )


def _interaction_model_from_metadata(
    problem: ProblemDefinition,
) -> SpeciesCoverageInteraction | None:
    """Build a coverage-interaction model from import metadata, if present."""
    metadata = problem.metadata.get("catmap_adsorbate_interactions")
    if not isinstance(metadata, dict):
        return None
    raw_matrix = metadata.get("matrix")
    if not isinstance(raw_matrix, dict) or not raw_matrix:
        return None
    species_names = [item.name for item in problem.chemistry.species]
    size = len(species_names)
    matrix = jnp.zeros((size, size), dtype=float)
    for i, name_i in enumerate(species_names):
        row = raw_matrix.get(name_i)
        if not isinstance(row, dict):
            continue
        for name_j, value in row.items():
            if name_j not in species_names:
                continue
            matrix = matrix.at[i, species_names.index(name_j)].set(_as_float(value))
    response_value = str(metadata.get("response_function") or "linear")
    if response_value not in {"linear", "piecewise_linear", "smooth_piecewise_linear"}:
        raise SchemaValidationError(
            f"unsupported coverage interaction response_function {response_value!r}"
        )
    response_function = cast(ResponseFunctionName, response_value)
    response_parameters = None
    raw_parameters = metadata.get("response_parameters")
    if isinstance(raw_parameters, dict) and raw_parameters:
        response_parameters = InteractionResponseParameters(**raw_parameters)
    return SpeciesCoverageInteraction(
        matrix=matrix,
        response_function=response_function,
        response_parameters=response_parameters,
    )


def _require_concrete_conditions(problem: ProblemDefinition) -> ConditionSet:
    if not isinstance(problem.conditions, ConditionSet):
        raise SchemaValidationError("compile_problem currently requires a concrete ConditionSet")
    return problem.conditions


def _compile_species(problem: ProblemDefinition) -> dict[str, Species]:
    return {
        species.name: Species(name=species.name, role=_PHASE_TO_ROLE[species.phase])
        for species in problem.chemistry.species
    }


def _reaction_to_equation(reaction: ReactionDef) -> ReactionEquation:
    return ReactionEquation(
        label=reaction.name,
        reactants=tuple(
            ReactionTerm(species=term.species, coefficient=_as_float(term.coefficient))
            for term in reaction.reactants
        ),
        products=tuple(
            ReactionTerm(species=term.species, coefficient=_as_float(term.coefficient))
            for term in reaction.products
        ),
        reversible=reaction.reversible,
    )


def _compile_reaction(
    reaction: ReactionDef,
    *,
    kinetics: ReactionKinetics | None,
    electrochem: ElectrochemAdjustment | None,
    potential_v: float | None,
) -> Reaction:
    if kinetics is None:
        raise SchemaValidationError(
            f"canonical compile requires explicit kinetics for reaction {reaction.name!r}"
        )
    rate_family = str(getattr(kinetics, "rate_family", "arrhenius")).strip().lower()
    if kinetics.model != "arrhenius" and rate_family == "arrhenius":
        raise SchemaValidationError(
            "meanfield runtime compilation currently requires arrhenius kinetics for "
            f"reaction {reaction.name!r}; got {kinetics.model!r}"
        )
    return Reaction(
        label=reaction.name,
        reactants=_expand_reaction_tokens(reaction.reactants),
        products=_expand_reaction_tokens(reaction.products),
        activation_energy=_as_float(kinetics.barrier_ev),
        pre_exponential=_compiled_prefactor(kinetics),
        rate_mode=_compiled_rate_mode(kinetics),
        reversible=reaction.reversible,
        electrons_transferred=0 if electrochem is None else electrochem.electrons_transferred,
        symmetry_factor=0.5 if electrochem is None else electrochem.symmetry_factor,
        reverse_activation_energy=(
            None if kinetics.reverse_barrier_ev is None else _as_float(kinetics.reverse_barrier_ev)
        ),
        reverse_pre_exponential=(
            None if kinetics.reverse_prefactor is None else _as_float(kinetics.reverse_prefactor)
        ),
        protons_transferred=None if electrochem is None else electrochem.protons_transferred,
        kinetics_model="butler_volmer" if electrochem is None else electrochem.kinetics_model,
        reorganization_energy_ev=(
            None if electrochem is None else electrochem.reorganization_energy_ev
        ),
        transition_state_dipole_debye=(
            0.0 if electrochem is None else _as_float(electrochem.transition_state_dipole_debye)
        ),
        transition_state_polarizability_debye_per_v=(
            0.0
            if electrochem is None
            else _as_float(electrochem.transition_state_polarizability_debye_per_v)
        ),
        pzc_v=0.0 if electrochem is None else _as_float(electrochem.pzc_v),
        double_layer_thickness_angstrom=(
            1.0 if electrochem is None else _as_float(electrochem.double_layer_thickness_angstrom)
        ),
    )


def _coerce_species_interaction(
    value: SpeciesCoverageInteraction | jax.Array | None,
) -> SpeciesCoverageInteraction | None:
    """Wrap a plain matrix in the default (linear-response) first-order model."""
    if value is None or isinstance(value, SpeciesCoverageInteraction):
        return value
    return SpeciesCoverageInteraction(matrix=jnp.asarray(value, dtype=float))


def _coerce_second_order_interaction(
    value: SecondOrderCoverageInteraction | jax.Array | None,
) -> SecondOrderCoverageInteraction | None:
    """Wrap a plain matrix in the default second-order model."""
    if value is None or isinstance(value, SecondOrderCoverageInteraction):
        return value
    return SecondOrderCoverageInteraction(matrix=jnp.asarray(value, dtype=float))


def _validate_explicit_detailed_balance(
    problem: ProblemDefinition,
    *,
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    temperature_k: float,
    tolerance: float = 1.0e-4,
) -> None:
    """Check user-supplied reverse barriers without rewriting explicit inputs."""

    temperature = ensure_finite(temperature_k, field_name="detailed-balance temperature_k")
    from hetkin.compile.diagnostics import explicit_detailed_balance_entries

    entries = explicit_detailed_balance_entries(
        problem,
        network=network,
        parameters=parameters,
        temperature_k=temperature,
        reaction_kinetics=problem.thermo.reaction_kinetics,
    )
    for entry in entries:
        residual = entry.residual
        if residual <= tolerance:
            continue
        message = (
            f"reaction {entry.reaction!r} explicit forward/reverse kinetics violate detailed "
            f"balance at {temperature:g} K (log-equilibrium residual {residual:.6g})"
        )
        if problem.physics_policy is ValidationPolicy.STRICT:
            raise SchemaValidationError(message)
        warnings.warn(message, UserWarning, stacklevel=3)


def _validate_compiled_kinetic_parameters(
    parameters: ThermoKineticParameters,
    *,
    network: ReactionNetwork,
    temperature_k: float,
) -> None:
    """Reject non-finite compiled arrays and Arrhenius overflow at the active condition."""

    arrays = {
        "species_energies": parameters.species_energies,
        "prefactor_log": parameters.prefactor_log,
        "reverse_prefactor_log": parameters.reverse_prefactor_log,
        "base_activation_energy": parameters.base_activation_energy,
        "forward_temperature_exponent": parameters.forward_temperature_exponent,
        "reverse_temperature_exponent": parameters.reverse_temperature_exponent,
        "coverage_interactions": parameters.coverage_interactions,
    }
    for field_name, array in arrays.items():
        values = jnp.asarray(array, dtype=float)
        if bool(jnp.any(~jnp.isfinite(values))):
            raise SchemaValidationError(f"compiled {field_name} contains NaN or infinity")

    optional_sentinel_arrays = {
        "reverse_activation_energy": parameters.reverse_activation_energy,
        "transition_state_matrix": parameters.transition_state_matrix,
        "transition_state_offsets": parameters.transition_state_offsets,
        "blowers_masel_intrinsic_barrier": parameters.blowers_masel_intrinsic_barrier,
        "blowers_masel_bond_energy": parameters.blowers_masel_bond_energy,
    }
    for field_name, array in optional_sentinel_arrays.items():
        if array is None:
            continue
        if bool(jnp.any(jnp.isinf(jnp.asarray(array, dtype=float)))):
            raise SchemaValidationError(f"compiled {field_name} contains infinity")

    temperature = ensure_finite(temperature_k, field_name="compiled kinetics temperature_k")
    if temperature <= 0.0:
        raise SchemaValidationError("compiled kinetics temperature_k must be > 0")
    log_temperature = math.log(temperature)
    k_t = K_B_EV * temperature
    coverages = jnp.zeros((network.n_species,), dtype=float)
    forward_barriers = activation_barriers(network, parameters, coverages, temperature=temperature)
    reverse_barriers = reverse_activation_barriers(
        network,
        parameters,
        coverages,
        temperature=temperature,
    )
    raw_forward_log_rates = (
        parameters.prefactor_log
        + cast(jax.Array, parameters.forward_temperature_exponent) * log_temperature
        - parameters.base_activation_energy / k_t
    )
    forward_log_rates = (
        parameters.prefactor_log
        + cast(jax.Array, parameters.forward_temperature_exponent) * log_temperature
        - forward_barriers / k_t
    )
    reverse_log_rates = (
        cast(jax.Array, parameters.reverse_prefactor_log)
        + cast(jax.Array, parameters.reverse_temperature_exponent) * log_temperature
        - reverse_barriers / k_t
    )
    max_log = math.log(float.fromhex("0x1.fffffffffffffp+1023"))
    reversible_mask = cast(jax.Array, network.reversible_mask)
    for direction, log_rates in (
        ("forward", raw_forward_log_rates),
        ("forward", forward_log_rates),
        ("reverse", reverse_log_rates),
    ):
        for index, log_rate in enumerate(log_rates.tolist()):
            if direction == "reverse" and not bool(reversible_mask[index]):
                continue
            if not math.isfinite(float(log_rate)) or float(log_rate) > max_log:
                name = network.reaction_labels[index]
                raise SchemaValidationError(
                    f"reaction {name!r} {direction} Arrhenius exponent overflows float64 at "
                    f"{temperature:g} K; revise the barrier/prefactor"
                )


def _compile_parameters(
    problem: ProblemDefinition,
    network: ReactionNetwork,
    reaction_kinetics: dict[str, ReactionKinetics],
    electrochem: dict[str, ElectrochemAdjustment],
    *,
    conditions: ConditionSet,
    species_energy_map: dict[str, float],
    species_interaction_model: SpeciesCoverageInteraction | jax.Array | None = None,
    second_order_interaction_model: SecondOrderCoverageInteraction | jax.Array | None = None,
) -> ThermoKineticParameters:
    prefactor_map = {
        name: _compiled_prefactor(reaction_kinetics.get(name)) for name in network.reaction_labels
    }
    reverse_prefactor_map = {
        name: _compiled_reverse_prefactor(reaction_kinetics.get(name))
        for name in network.reaction_labels
    }
    forward_temperature_exponent_map = {
        name: _compiled_temperature_exponent(reaction_kinetics.get(name))
        for name in network.reaction_labels
    }
    reverse_temperature_exponent_map = {
        name: _compiled_reverse_temperature_exponent(reaction_kinetics.get(name))
        for name in network.reaction_labels
    }
    bep_alpha_map = {
        name: _compiled_bep_alpha(reaction_kinetics.get(name)) for name in network.reaction_labels
    }
    pot_v = None if conditions.potential_v is None else float(conditions.potential_v)
    ph_val = float(conditions.ph or 0.0)
    temp_k = float(conditions.temperature_k)
    reaction_shift_map = {
        name: _reaction_electrochem_shift_ev(
            electrochem.get(name),
            potential_v=pot_v,
            ph=ph_val,
            temperature_k=temp_k,
        )
        for name in network.reaction_labels
    }
    barrier_map = {
        name: _compiled_barrier_ev(
            kinetics=reaction_kinetics.get(name),
            electrochem=electrochem.get(name),
            potential_v=pot_v,
            reversible=problem.chemistry.reactions_by_name[name].reversible,
            electrochem_shift_ev=reaction_shift_map[name],
        )
        for name in network.reaction_labels
    }
    reverse_barrier_map = {
        name: _compiled_reverse_barrier_ev(
            kinetics=reaction_kinetics.get(name),
            electrochem=electrochem.get(name),
            potential_v=pot_v,
            reversible=problem.chemistry.reactions_by_name[name].reversible,
            reaction_name=name,
            electrochem_shift_ev=reaction_shift_map[name],
        )
        for name in network.reaction_labels
    }
    electrochem_shift_map = {
        name: (
            float(
                electrochem_free_energy_shift_ev(
                    electrons_transferred=electrochem[name].electrons_transferred,
                    protons_transferred=electrochem[name].effective_protons_transferred,
                    potential_v=float(pot_v),
                    ph=ph_val,
                    temperature_k=temp_k,
                )
            )
            if (
                name in electrochem
                and pot_v is not None
                and "pe_g" not in problem.chemistry.reactions_by_name[name].referenced_species
                and "ele_g" not in problem.chemistry.reactions_by_name[name].referenced_species
            )
            else 0.0
        )
        for name in network.reaction_labels
    }
    mode_list = [
        (
            KINETICS_MODEL_BUTLER_VOLMER
            if name not in electrochem
            else kinetics_model_code(electrochem[name].kinetics_model)
        )
        for name in network.reaction_labels
    ]
    has_non_bv = any(code != KINETICS_MODEL_BUTLER_VOLMER for code in mode_list)
    reorg_list = [
        (
            jnp.nan
            if name not in electrochem or electrochem[name].reorganization_energy_ev is None
            else _as_float(electrochem[name].reorganization_energy_ev)
        )
        for name in network.reaction_labels
    ]
    ts_stark_list = [
        (
            0.0
            if name not in electrochem or pot_v is None
            else float(
                double_layer_stark_shift(
                    pot_v,
                    dipole_debye=electrochem[name].transition_state_dipole_debye,
                    polarizability_debye_per_v=(
                        electrochem[name].transition_state_polarizability_debye_per_v
                    ),
                    pzc_v=electrochem[name].pzc_v,
                    double_layer_thickness_angstrom=(
                        electrochem[name].double_layer_thickness_angstrom
                    ),
                )
            )
        )
        for name in network.reaction_labels
    ]
    has_ts_stark = any(
        name in electrochem
        and (
            electrochem[name].transition_state_dipole_debye != 0.0
            or electrochem[name].transition_state_polarizability_debye_per_v != 0.0
        )
        for name in network.reaction_labels
    )
    transition_state_matrix, transition_state_offsets, transition_state_electronic_mask = (
        _compile_transition_state_scaling(
            problem.thermo,
            network,
        )
    )
    rate_family_carrier, coverage_interaction_rows, bm_intrinsic, bm_bond = (
        _compile_rate_family_packing(network, reaction_kinetics)
    )
    _validate_barrier_floor_policies(
        problem,
        network,
        reaction_kinetics,
        electrochem,
        pot_v,
    )
    for reaction_name, (family_prefactor, family_exponent) in _hk_desorption_packing(
        reaction_kinetics
    ).items():
        prefactor_map[reaction_name] = family_prefactor
        forward_temperature_exponent_map[reaction_name] = family_exponent
        if reaction_kinetics[reaction_name].reverse_prefactor is None:
            reverse_prefactor_map[reaction_name] = family_prefactor
            reverse_temperature_exponent_map[reaction_name] = family_exponent
    prefactor = jnp.maximum(
        pack_reaction_parameters(network, prefactor_map, default=1.0e13), 1.0e-300
    )
    # Cantera-coverage barrier rows are (n_species,) vectors per reaction,
    # packed into the (n_reactions, n_species) barrier-shift matrix directly
    # (pack_reaction_parameters is float-valued and cannot carry rows).
    coverage_interaction_default_row = jnp.zeros((network.n_species,), dtype=float)
    coverage_interaction_rows_packed: dict[str, jax.Array] = {
        name: row for name, row in coverage_interaction_rows.items() if row is not None
    }
    coverage_interactions = jnp.asarray(
        [
            coverage_interaction_rows_packed.get(name, coverage_interaction_default_row)
            for name in network.reaction_labels
        ],
        dtype=float,
    )
    parameters = ThermoKineticParameters(
        species_energies=pack_species_energies(network, species_energy_map, default=0.0),
        prefactor_log=jnp.log(prefactor),
        forward_temperature_exponent=pack_reaction_parameters(
            network,
            forward_temperature_exponent_map,
            default=0.0,
        ),
        reverse_temperature_exponent=pack_reaction_parameters(
            network,
            reverse_temperature_exponent_map,
            default=0.0,
        ),
        reverse_prefactor_log=jnp.log(
            jnp.maximum(
                pack_reaction_parameters(network, reverse_prefactor_map, default=1.0e13), 1.0e-300
            )
        ),
        base_activation_energy=pack_reaction_parameters(network, barrier_map, default=0.0),
        bep_alpha=pack_reaction_parameters(network, bep_alpha_map, default=0.0),
        coverage_interactions=coverage_interactions,
        reverse_activation_energy=pack_reaction_parameters(
            network,
            reverse_barrier_map,
            default=jnp.nan,
        ),
        electrochem_energy_shift=pack_reaction_parameters(
            network,
            electrochem_shift_map,
            default=0.0,
        ),
        transition_state_matrix=transition_state_matrix,
        transition_state_offsets=transition_state_offsets,
        transition_state_electronic_mask=transition_state_electronic_mask,
        blowers_masel_intrinsic_barrier=bm_intrinsic,
        blowers_masel_bond_energy=bm_bond,
        coverage_interaction_model=cast(CoverageInteractionModel | None, rate_family_carrier),
        species_interaction_model=_coerce_species_interaction(species_interaction_model),
        second_order_interaction_model=_coerce_second_order_interaction(
            second_order_interaction_model
        ),
        electrochem_kinetics_mode=(jnp.asarray(mode_list, dtype=jnp.int32) if has_non_bv else None),
        reorganization_energy_ev=(jnp.asarray(reorg_list, dtype=float) if has_non_bv else None),
        transition_state_stark_shift=(
            jnp.asarray(ts_stark_list, dtype=float) if has_ts_stark else None
        ),
    )
    _validate_compiled_kinetic_parameters(
        parameters,
        network=network,
        temperature_k=conditions.temperature_k,
    )
    return parameters


def _hk_desorption_packing(
    reaction_kinetics: dict[str, ReactionKinetics],
) -> dict[str, tuple[float, float]]:
    """Prefactor/exponent overrides for ``hertz_knudsen_desorption`` reactions.

    Returns a mapping reaction-name -> ``(prefactor, temperature_exponent)``
    packed from the statistically consistent gas-kinetic desorption
    pre-factor (``A_des = C * T^3``, see
    :func:`hetkin.core.sticking.hertz_knudsen_desorption_prefactor_decomposition`).
    The default Pt(111) site density is used, matching the sticking
    conversion helpers.
    """
    packing: dict[str, tuple[float, float]] = {}
    for name, kinetics in reaction_kinetics.items():
        family = str(getattr(kinetics, "rate_family", "arrhenius")).strip().lower()
        if family != "hertz_knudsen_desorption":
            continue
        if kinetics.mass_amu is None or kinetics.desorption_theta_rot_k is None:
            raise SchemaValidationError(
                f"hertz_knudsen_desorption reaction {name!r} requires mass_amu and "
                "desorption_theta_rot_k"
            )
        prefactor, exponent = hk_desorption_prefactor_and_exponent(
            mass_amu=kinetics.mass_amu,
            theta_rot_k=kinetics.desorption_theta_rot_k,
            symmetry_number=kinetics.desorption_symmetry_number,
        )
        packing[name] = (prefactor, exponent)
    return packing


def _compile_rate_family_packing(
    network: ReactionNetwork,
    reaction_kinetics: dict[str, ReactionKinetics],
) -> tuple[
    object | None,
    dict[str, jax.Array | None],
    jax.Array | None,
    jax.Array | None,
]:
    """Pack new rate-family parameters into compiled arrays (additive wiring).

    Returns
    -------
    tuple
        ``(carrier, coverage_interaction_rows, bm_intrinsic, bm_bond)`` where

        - ``carrier`` is the :class:`CompiledRateFamilies` bundle (``None``
          when every reaction stays in the default ``arrhenius`` family),
        - ``coverage_interaction_rows`` maps reaction name to its ``E_k``
          coverage-barrier row (``None`` for reactions outside the
          ``coverage_dependent`` family);
          the rows are folded into ``coverage_interactions`` so the existing
          barrier-shift path carries them,
        - ``bm_intrinsic`` / ``bm_bond`` are ``(n_reactions,)`` arrays with
          finite entries only for ``blowers_masel`` reactions (the existing
          Blowers-Masel barrier path is activated by finiteness).
    """
    carrier = compile_rate_families(network, reaction_kinetics)
    n_reactions = network.n_reactions
    n_species = network.n_species
    coverage_interaction_rows: dict[str, jax.Array | None] = {}
    has_bm = False
    for name, kinetics in reaction_kinetics.items():
        family = str(getattr(kinetics, "rate_family", "arrhenius")).strip().lower()
        if family == "coverage_dependent":
            row = jnp.zeros((n_species,), dtype=float)
            for species_name, coefficient in kinetics.coverage_barrier_ev.items():
                if species_name not in network.species_names:
                    raise SchemaValidationError(
                        f"coverage_barrier_ev for reaction {name!r} references unknown "
                        f"species {species_name!r}"
                    )
                species_index = network.species_names.index(species_name)
                row = row.at[species_index].set(_as_float(coefficient))
            coverage_interaction_rows[name] = row
        else:
            coverage_interaction_rows[name] = None
        if family == "blowers_masel":
            has_bm = True
    bm_intrinsic: jax.Array | None = None
    bm_bond: jax.Array | None = None
    if has_bm:
        bm_intrinsic = jnp.full((n_reactions,), jnp.nan, dtype=float)
        bm_bond = jnp.full((n_reactions,), jnp.nan, dtype=float)
        for name, kinetics in reaction_kinetics.items():
            family = str(getattr(kinetics, "rate_family", "arrhenius")).strip().lower()
            if family != "blowers_masel" or name not in network.reaction_labels:
                continue
            reaction_index = network.reaction_labels.index(name)
            intrinsic = _as_float(kinetics.barrier_ev)
            bond = (
                _as_float(kinetics.blowers_masel_bond_energy_ev)
                if kinetics.blowers_masel_bond_energy_ev is not None
                else 2.0 * intrinsic
            )
            bm_intrinsic = bm_intrinsic.at[reaction_index].set(intrinsic)
            bm_bond = bm_bond.at[reaction_index].set(bond)
    return carrier, coverage_interaction_rows, bm_intrinsic, bm_bond


def _validate_barrier_floor_policies(
    problem: ProblemDefinition,
    network: ReactionNetwork,
    reaction_kinetics: dict[str, ReactionKinetics],
    electrochem: dict[str, ElectrochemAdjustment],
    potential_v: float | None,
) -> None:
    """Reject barrier-floor policies on reactions whose barrier is not plain.

    ``barrier_floor_policy`` (``none`` / ``smooth_thermo``) redefines the
    fallback barrier envelope directly from ``(Ea, dG)``.  It therefore
    requires a plain Arrhenius barrier: BEP alpha, explicit transition-state
    scaling, Blowers-Masel families, and Marcus/MHC electrochem modes all
    define the barrier by their own (energy-consistent) rules and conflict
    with an explicit floor policy.  ``smooth_thermo`` additionally closes the
    reverse direction by detailed balance, so an explicit reverse barrier is
    rejected at the schema level already.
    """
    ts_by_reaction = _transition_state_scaling_by_reaction(problem.thermo)
    for name, kinetics in reaction_kinetics.items():
        policy = str(getattr(kinetics, "barrier_floor_policy", "auto")).strip().lower()
        if policy in ("auto", "legacy"):
            # auto defers to the energy-consistent derivations, and legacy
            # IS the historical derivation (BEP/TS included in its fallback).
            continue
        if name not in network.reaction_labels:
            continue
        conflicts: list[str] = []
        if _compiled_bep_alpha(kinetics) != 0.0:
            conflicts.append("BEP alpha (metadata openmkm_bep)")
        if name in ts_by_reaction:
            conflicts.append("transition_state_scaling")
        if str(getattr(kinetics, "rate_family", "arrhenius")).strip().lower() == "blowers_masel":
            conflicts.append("rate_family='blowers_masel'")
        if name in electrochem and potential_v is not None:
            model = getattr(electrochem[name], "kinetics_model", "butler_volmer")
            if model in ("marcus", "marcus_hush_chidsey"):
                conflicts.append(f"kinetics_model={model!r}")
        if conflicts:
            raise SchemaValidationError(
                f"reaction {name!r} sets barrier_floor_policy={policy!r} which conflicts "
                f"with: {', '.join(conflicts)}; barrier-floor policies require a plain "
                "Arrhenius barrier"
            )


def _compile_gas_partial_pressures(
    problem: ProblemDefinition, network: ReactionNetwork
) -> jax.Array:
    if problem.initial_state is not None and problem.initial_state.meanfield is not None:
        initial_pressures = problem.initial_state.meanfield.gas_partial_pressures_bar
        if initial_pressures:
            return jnp.asarray(
                [
                    _as_float(initial_pressures.get(name, 0.0))
                    for name in (network.species_names[idx] for idx in network.gas_indices)
                ],
                dtype=float,
            )
    conditions = _require_concrete_conditions(problem)
    gas_pressures = {
        species: fraction * conditions.total_pressure_bar
        for species, fraction in conditions.gas_mole_fractions.items()
    }
    for species, activity in conditions.species_activities.items():
        if species in gas_pressures:
            gas_pressures[species] = _as_float(activity)
    return jnp.asarray(
        [
            _as_float(gas_pressures.get(name, 0.0))
            for name in (network.species_names[idx] for idx in network.gas_indices)
        ],
        dtype=float,
    )


def _compile_meanfield_initial_surface_coverages(
    initial_state: InitialState | None,
) -> dict[str, float]:
    if initial_state is None or initial_state.meanfield is None:
        return {}
    return dict(initial_state.meanfield.surface_coverages)


def _compile_meanfield_initial_gas_partial_pressures(
    problem: ProblemDefinition,
    network: ReactionNetwork,
) -> dict[str, float]:
    if problem.initial_state is not None and problem.initial_state.meanfield is not None:
        initial_pressures = problem.initial_state.meanfield.gas_partial_pressures_bar
        if initial_pressures:
            return {
                name: _as_float(initial_pressures.get(name, 0.0))
                for name in (network.species_names[idx] for idx in network.gas_indices)
            }
    conditions = _require_concrete_conditions(problem)
    return {
        name: _as_float(
            conditions.gas_mole_fractions.get(name, 0.0) * conditions.total_pressure_bar
        )
        for name in (network.species_names[idx] for idx in network.gas_indices)
    }


def _double_layer_by_species(parameter_set: ParameterSet) -> dict[str, DoubleLayerCorrection]:
    return {item.species: item for item in parameter_set.double_layer}


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        return _as_float(cast(SupportsFloat | str, value))
    except (TypeError, ValueError):
        return None


def _reaction_kinetics_by_name(parameter_set: ParameterSet) -> dict[str, ReactionKinetics]:
    return {item.reaction: item for item in parameter_set.reaction_kinetics}


def _missing_kinetics_reactions(
    problem: ProblemDefinition,
    reaction_kinetics: dict[str, ReactionKinetics],
) -> tuple[str, ...]:
    """Reaction names that lack a kinetics entry and fall back to defaults."""
    return tuple(
        name for name in problem.chemistry.reactions_by_name if name not in reaction_kinetics
    )


def _require_complete_kinetics(
    problem: ProblemDefinition,
    reaction_kinetics: Mapping[str, ReactionKinetics],
) -> None:
    """Prevent inspection-compatible incomplete inputs from becoming executable."""

    missing = _missing_kinetics_reactions(problem, dict(reaction_kinetics))
    if missing:
        raise SchemaValidationError(
            "canonical compile requires explicit kinetics for every reaction; missing: "
            + ", ".join(sorted(missing))
        )


def _electrochem_by_reaction(problem: ProblemDefinition) -> dict[str, ElectrochemAdjustment]:
    return {item.reaction: item for item in problem.thermo.electrochem}


def _transition_state_scaling_by_reaction(
    parameter_set: ParameterSet,
) -> dict[str, TransitionStateScaling]:
    return {item.reaction: item for item in parameter_set.transition_state_scaling}


def _compile_transition_state_scaling(
    parameter_set: ParameterSet,
    network: ReactionNetwork,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    scaling_by_reaction = _transition_state_scaling_by_reaction(parameter_set)
    matrix = jnp.full((network.n_reactions, network.n_species), jnp.nan, dtype=float)
    offsets = jnp.full((network.n_reactions,), jnp.nan, dtype=float)
    electronic_mask = jnp.zeros((network.n_reactions,), dtype=bool)
    species_index = {name: index for index, name in enumerate(network.species_names)}
    reaction_index = {name: index for index, name in enumerate(network.reaction_labels)}
    for reaction_name, scaling in scaling_by_reaction.items():
        row = jnp.full((network.n_species,), jnp.nan, dtype=float)
        for species_name, coefficient in scaling.coefficients.items():
            row = row.at[species_index[species_name]].set(_as_float(coefficient))
        rxn_idx = reaction_index[reaction_name]
        matrix = matrix.at[rxn_idx].set(row)
        offsets = offsets.at[rxn_idx].set(_as_float(scaling.offset_ev))
        electronic_mask = electronic_mask.at[rxn_idx].set(
            getattr(scaling, "energy_basis", "free_energy") == "electronic"
        )
    return matrix, offsets, electronic_mask


def _reaction_electrochem_shift_ev(
    electrochem: ElectrochemAdjustment | None,
    *,
    potential_v: float | None,
    ph: float,
    temperature_k: float,
) -> float | None:
    if electrochem is None or potential_v is None:
        return None
    if getattr(electrochem, "kinetics_model", "butler_volmer") != "butler_volmer":
        return None
    return float(
        electrochem_free_energy_shift_ev(
            electrons_transferred=electrochem.electrons_transferred,
            protons_transferred=electrochem.effective_protons_transferred,
            potential_v=potential_v,
            ph=ph,
            temperature_k=temperature_k,
        )
    )


def _effective_electrochem_potential_v(conditions: ConditionSet) -> float | None:
    if conditions.potential_v is None:
        return None
    ph_val = float(conditions.ph or 0.0)
    return float(conditions.potential_v) + LN_10 * K_B_EV * float(conditions.temperature_k) * ph_val


def _shifted_electrochem_barriers(
    *,
    barrier_0: float,
    reverse_barrier_0: float | None,
    electrochem: ElectrochemAdjustment | None,
    potential_v: float | jax.Array | None,
    reversible: bool,
    electrochem_shift_ev: float | None = None,
) -> tuple[float | jax.Array, float | jax.Array]:
    if electrochem is None or (potential_v is None and electrochem_shift_ev is None):
        rev: float | jax.Array = (
            _as_float(jnp.nan)
            if (not reversible or reverse_barrier_0 is None)
            else reverse_barrier_0
        )
        return barrier_0, rev
    if getattr(electrochem, "kinetics_model", "butler_volmer") != "butler_volmer":
        rev = (
            _as_float(jnp.nan)
            if (not reversible or reverse_barrier_0 is None)
            else reverse_barrier_0
        )
        return barrier_0, rev
    beta = float(electrochem.symmetry_factor)
    n_e = float(electrochem.electrons_transferred)
    # tracer-safe: potential_v may be a traced array (AD of a potential sweep)
    dg_ec: float | jax.Array = (
        float(electrochem_shift_ev)
        if electrochem_shift_ev is not None
        else n_e * cast(float | jax.Array, potential_v)
    )
    raw_fwd = barrier_0 + beta * dg_ec
    if barrier_0 < 0.0:
        rev = (
            _as_float(jnp.nan)
            if (not reversible or reverse_barrier_0 is None)
            else reverse_barrier_0 - (1.0 - beta) * dg_ec
        )
        return raw_fwd, rev
    if not reversible or reverse_barrier_0 is None:
        # Single direction: smooth the raw-forward/0 kink (C-infinity), so a
        # potential sweep has no C0 gradient break at raw_fwd == 0.
        fwd = smooth_max2(cast(jax.Array, raw_fwd), cast(jax.Array, 0.0))
        return fwd, _as_float(jnp.nan)
    delta_g_u = (barrier_0 - reverse_barrier_0) + dg_ec
    # Thermodynamic-consistent smooth envelope (same tau as the elementary
    # smooth_thermo floor): forward = smooth_max3(raw_fwd, dG_U, 0), reverse
    # defined as forward - dG_U so k_f / k_r = exp(-dG_U / kT) holds exactly
    # and both barriers stay C-infinity in the potential.
    fwd = smooth_max3(
        cast(jax.Array, raw_fwd),
        cast(jax.Array, delta_g_u),
        cast(jax.Array, 0.0),
    )
    rev = fwd - delta_g_u
    return fwd, rev


def _compiled_barrier_ev(
    *,
    kinetics: ReactionKinetics | None,
    electrochem: ElectrochemAdjustment | None,
    potential_v: float | None,
    reversible: bool = False,
    electrochem_shift_ev: float | None = None,
) -> float:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    barrier = _as_float(kinetics.barrier_ev)
    reverse_0 = (
        None if kinetics.reverse_barrier_ev is None else _as_float(kinetics.reverse_barrier_ev)
    )
    fwd, _ = _shifted_electrochem_barriers(
        barrier_0=barrier,
        reverse_barrier_0=reverse_0,
        electrochem=electrochem,
        potential_v=potential_v,
        reversible=reversible,
        electrochem_shift_ev=electrochem_shift_ev,
    )
    return cast(float, fwd)


def _compiled_reverse_barrier_ev(
    *,
    kinetics: ReactionKinetics | None,
    electrochem: ElectrochemAdjustment | None,
    potential_v: float | None,
    reversible: bool,
    reaction_name: str,
    electrochem_shift_ev: float | None = None,
) -> float:
    if not reversible:
        return _as_float(jnp.nan)
    if kinetics is None:
        raise SchemaValidationError(
            f"reversible reaction {reaction_name!r} is missing required kinetics"
        )
    if kinetics.reverse_barrier_ev is None:
        # NaN is an intentional runtime sentinel.  The reverse barrier is
        # derived from the condition-adjusted reaction free energy and the
        # full forward/reverse Arrhenius parameters at the evaluation temperature.
        return _as_float(jnp.nan)
    _, rev = _shifted_electrochem_barriers(
        barrier_0=_as_float(kinetics.barrier_ev),
        reverse_barrier_0=_as_float(kinetics.reverse_barrier_ev),
        electrochem=electrochem,
        potential_v=potential_v,
        reversible=reversible,
        electrochem_shift_ev=electrochem_shift_ev,
    )
    return cast(float, rev)


def _compiled_prefactor(kinetics: ReactionKinetics | None) -> float:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    if kinetics.sticking_coefficient is not None and kinetics.mass_amu is not None:
        # Sticking conversion must use the mechanism's own site density; the
        # default (Pt(111) 2.49e-5 mol/m^2) is only a fallback for schemata
        # that do not carry one.
        ln_pre, _ = sticking_prefactor_and_exponent(
            kinetics.sticking_coefficient,
            mass_amu=kinetics.mass_amu,
            site_density_mol_m2=(
                kinetics.site_density_mol_m2
                if kinetics.site_density_mol_m2 is not None
                else 2.49e-5
            ),
            motz_wise=kinetics.motz_wise,
        )
        return math.exp(ln_pre)
    return _as_float(kinetics.prefactor)


def _compiled_bep_alpha(kinetics: ReactionKinetics | None) -> float:
    if kinetics is None:
        return 0.0
    payload = kinetics.metadata.get("openmkm_bep")
    if not isinstance(payload, dict):
        return 0.0
    alpha = _as_float(payload.get("alpha", 0.0))
    reference_direction = str(payload.get("direction") or "").strip().lower()
    reaction_direction = str(payload.get("reaction_direction") or "").strip().lower()
    if (
        reference_direction in {"cleavage", "synthesis"}
        and reaction_direction in {"cleavage", "synthesis"}
        and reference_direction != reaction_direction
    ):
        return 1.0 - alpha
    return alpha


def _compiled_reverse_prefactor(kinetics: ReactionKinetics | None) -> float:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    if kinetics.reverse_prefactor is None:
        return _compiled_prefactor(kinetics)
    return _as_float(kinetics.reverse_prefactor)


def _compiled_rate_mode(kinetics: ReactionKinetics | None) -> str:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    return kinetics.model


def _compiled_temperature_exponent(kinetics: ReactionKinetics | None) -> float:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    if kinetics.sticking_coefficient is not None and kinetics.mass_amu is not None:
        if kinetics.site_density_mol_m2 is not None:
            _, exponent = sticking_prefactor_and_exponent(
                kinetics.sticking_coefficient,
                mass_amu=kinetics.mass_amu,
                site_density_mol_m2=kinetics.site_density_mol_m2,
                motz_wise=kinetics.motz_wise,
            )
        else:
            _, exponent = sticking_prefactor_and_exponent(
                kinetics.sticking_coefficient,
                mass_amu=kinetics.mass_amu,
                motz_wise=kinetics.motz_wise,
            )
        return exponent
    return _as_float(kinetics.temperature_exponent)


def _compiled_reverse_temperature_exponent(kinetics: ReactionKinetics | None) -> float:
    if kinetics is None:
        raise SchemaValidationError("compiled reaction is missing required kinetics")
    return _as_float(kinetics.temperature_exponent)


def _expand_reaction_tokens(terms: Sequence[StoichTerm]) -> tuple[str, ...]:
    tokens: list[str] = []
    for term in terms:
        coefficient = _as_float(term.coefficient)
        rounded = _as_int(round(coefficient))
        if abs(coefficient - rounded) > 1.0e-8:
            raise SchemaValidationError(
                f"runtime compilation currently requires integer stoichiometry for species {term.species!r}"
            )
        if rounded <= 0:
            raise SchemaValidationError(
                f"stoichiometry must be positive for species {term.species!r}"
            )
        tokens.extend([term.species] * rounded)
    return tuple(tokens)
