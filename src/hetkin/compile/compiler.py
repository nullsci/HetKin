#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Compile canonical schema problems into concrete runtime objects.
"""

from __future__ import annotations

import jax

from hetkin.core import (
    SecondOrderCoverageInteraction,
    SpeciesCoverageInteraction,
    SpeciesRole,
)
from hetkin.core.network import build_reaction_network
from hetkin.schema import ProblemDefinition, SolverFamily
from hetkin.schema.validation import SchemaValidationError
from hetkin.thermo import compile_thermo_bundle

from ._contracts import (
    CompiledLatticeProblem as CompiledLatticeProblem,
    CompiledLatticeState as CompiledLatticeState,
    CompiledMeanfieldProblem as CompiledMeanfieldProblem,
    CompiledMeanfieldState as CompiledMeanfieldState,
    LatticeRuntimeOptions as LatticeRuntimeOptions,
    MeanfieldReactorContract as MeanfieldReactorContract,
    MeanfieldRuntimeContract as MeanfieldRuntimeContract,
    MeanfieldRuntimeOptions as MeanfieldRuntimeOptions,
    _apply_catmap_electrochemical_species_projection as _apply_catmap_electrochemical_species_projection,
    _apply_catmap_simple_electrochemical_runtime_projection as _apply_catmap_simple_electrochemical_runtime_projection,
    _apply_descriptor_condition_projection as _apply_descriptor_condition_projection,
    _apply_descriptor_runtime_projection as _apply_descriptor_runtime_projection,
    _catmap_simple_electrochemical_ts_species_name as _catmap_simple_electrochemical_ts_species_name,
    _catmap_simple_transition_state_species as _catmap_simple_transition_state_species,
    _compile_adsorption_runtime_contract as _compile_adsorption_runtime_contract,
    _compile_descriptor_runtime_contract as _compile_descriptor_runtime_contract,
    _compile_double_layer_runtime_contract as _compile_double_layer_runtime_contract,
    _compile_electrochem_runtime_contract as _compile_electrochem_runtime_contract,
    _compile_meanfield_reactor_contract as _compile_meanfield_reactor_contract,
    _descriptor_batch_payload as _descriptor_batch_payload,
    _descriptor_condition_projection as _descriptor_condition_projection,
    _descriptor_runtime_projection as _descriptor_runtime_projection,
    _descriptor_target_species as _descriptor_target_species,
    _initial_gas_moles_from_contract as _initial_gas_moles_from_contract,
    _is_potential_descriptor_name as _is_potential_descriptor_name,
    _is_temperature_descriptor_name as _is_temperature_descriptor_name,
    _reactor_contract_metadata as _reactor_contract_metadata,
    _single_state_species as _single_state_species,
    _site_loading_by_site_mol_from_contract as _site_loading_by_site_mol_from_contract,
    _site_loading_by_site_mol_from_geometry as _site_loading_by_site_mol_from_geometry,
    _site_loading_mol_from_contract as _site_loading_mol_from_contract,
    _total_site_loading_mol_from_contract as _total_site_loading_mol_from_contract,
    _uses_catmap_simple_electrochemical as _uses_catmap_simple_electrochemical,
    serialize_meanfield_reactor_contract as serialize_meanfield_reactor_contract,
)
from ._kinetics import (
    _as_float as _as_float,
    _as_int as _as_int,
    _balance_residual as _balance_residual,
    _coerce_second_order_interaction as _coerce_second_order_interaction,
    _coerce_species_interaction as _coerce_species_interaction,
    _compile_gas_partial_pressures as _compile_gas_partial_pressures,
    _compile_meanfield_initial_gas_partial_pressures as _compile_meanfield_initial_gas_partial_pressures,
    _compile_meanfield_initial_surface_coverages as _compile_meanfield_initial_surface_coverages,
    _compile_parameters as _compile_parameters,
    _compile_rate_family_packing as _compile_rate_family_packing,
    _compile_reaction as _compile_reaction,
    _compile_species as _compile_species,
    _compile_transition_state_scaling as _compile_transition_state_scaling,
    _compiled_barrier_ev as _compiled_barrier_ev,
    _compiled_bep_alpha as _compiled_bep_alpha,
    _compiled_prefactor as _compiled_prefactor,
    _compiled_rate_mode as _compiled_rate_mode,
    _compiled_reverse_barrier_ev as _compiled_reverse_barrier_ev,
    _compiled_reverse_prefactor as _compiled_reverse_prefactor,
    _compiled_reverse_temperature_exponent as _compiled_reverse_temperature_exponent,
    _compiled_temperature_exponent as _compiled_temperature_exponent,
    _double_layer_by_species as _double_layer_by_species,
    _electrochem_by_reaction as _electrochem_by_reaction,
    _float_or_none as _float_or_none,
    _hk_desorption_packing as _hk_desorption_packing,
    _interaction_model_from_metadata as _interaction_model_from_metadata,
    _missing_kinetics_reactions as _missing_kinetics_reactions,
    _reaction_balance_waiver as _reaction_balance_waiver,
    _reaction_kinetics_by_name as _reaction_kinetics_by_name,
    _reaction_side_totals as _reaction_side_totals,
    _reaction_to_equation as _reaction_to_equation,
    _require_complete_kinetics as _require_complete_kinetics,
    _require_concrete_conditions as _require_concrete_conditions,
    _transition_state_scaling_by_reaction as _transition_state_scaling_by_reaction,
    _validate_compiled_kinetic_parameters as _validate_compiled_kinetic_parameters,
    _validate_explicit_detailed_balance as _validate_explicit_detailed_balance,
    _validate_reaction_balances as _validate_reaction_balances,
)
from ._lattice_compile import (
    _augment_steps_with_multidentate_patterns as _augment_steps_with_multidentate_patterns,
    _compile_cluster_expansion as _compile_cluster_expansion,
    _compile_lattice_initial_state as _compile_lattice_initial_state,
    _compile_nanoparticle_geometry as _compile_nanoparticle_geometry,
    _compile_runtime_lattice as _compile_runtime_lattice,
    _expand_reaction_tokens as _expand_reaction_tokens,
    _infer_site_token as _infer_site_token,
    _ordered_surface_species as _ordered_surface_species,
    _require_lattice_initial_state as _require_lattice_initial_state,
    _require_lattice_model as _require_lattice_model,
    _validate_canonical_lattice_acceleration as _validate_canonical_lattice_acceleration,
    compile_lattice_problem as compile_lattice_problem,
)


def compile_problem(
    problem: ProblemDefinition,
    *,
    species_interaction_model: SpeciesCoverageInteraction | jax.Array | None = None,
    second_order_interaction_model: SecondOrderCoverageInteraction | jax.Array | None = None,
) -> CompiledMeanfieldProblem | CompiledLatticeProblem:
    """Compile a canonical problem into the appropriate solver-family runtime bundle.

    Parameters
    ----------
    problem : ProblemDefinition
        Canonical problem definition.
    species_interaction_model : SpeciesCoverageInteraction | jax.Array | None
        Optional first-order coverage interaction acting on
        adsorbate binding energies (shape ``(n_species, n_species)`` matrix or
        model object with a response function).  Mean-field problems only.
    second_order_interaction_model : SecondOrderCoverageInteraction | jax.Array | None
        Optional second-order coverage interaction acting on
        adsorbate binding energies (matrix or model object).  Mean-field
        problems only.
    """

    if problem.solver.family is SolverFamily.MEANFIELD:
        if species_interaction_model is None:
            species_interaction_model = _interaction_model_from_metadata(problem)
        return compile_meanfield_problem(
            problem,
            species_interaction_model=species_interaction_model,
            second_order_interaction_model=second_order_interaction_model,
        )
    if problem.solver.family is SolverFamily.LATTICE_KMC:
        return compile_lattice_problem(problem)
    raise SchemaValidationError(f"unsupported solver family: {problem.solver.family!r}")


def compile_meanfield_problem(
    problem: ProblemDefinition,
    *,
    species_interaction_model: SpeciesCoverageInteraction | jax.Array | None = None,
    second_order_interaction_model: SecondOrderCoverageInteraction | jax.Array | None = None,
) -> CompiledMeanfieldProblem:
    """Compile a mean-field schema problem into JAX runtime objects.

    ``species_interaction_model`` and ``second_order_interaction_model`` are
    the programmatic hooks for coverage-dependent adsorbate energies; plain
    ``(n_species, n_species)`` matrices are wrapped with the default response
    function of the corresponding model.
    """

    if problem.solver.family is not SolverFamily.MEANFIELD:
        raise SchemaValidationError("compile_meanfield_problem requires a meanfield solver request")
    _validate_reaction_balances(problem)
    conditions = _apply_descriptor_condition_projection(
        problem,
        conditions=_require_concrete_conditions(problem),
    )
    species = _compile_species(problem)
    reaction_kinetics = _reaction_kinetics_by_name(problem.thermo)
    _require_complete_kinetics(problem, reaction_kinetics)
    electrochem = _electrochem_by_reaction(problem)
    reactions = tuple(
        _compile_reaction(
            reaction_def,
            kinetics=reaction_kinetics.get(reaction_def.name),
            electrochem=electrochem.get(reaction_def.name),
            potential_v=conditions.potential_v,
        )
        for reaction_def in problem.chemistry.reactions
    )
    equations = tuple(
        _reaction_to_equation(reaction_def) for reaction_def in problem.chemistry.reactions
    )
    species_roles: dict[str, SpeciesRole] = {}
    for species_name, item in species.items():
        assert item.role is not None  # _compile_species always assigns a role
        species_roles[species_name] = item.role
    network = build_reaction_network(
        equations,
        species_order=tuple(species),
        species_roles=species_roles,
    )
    compiled_thermo = compile_thermo_bundle(
        problem.thermo,
        potential_v=_as_float(conditions.potential_v or 0.0),
        include_double_layer_in_static_map=False,
    )
    species_energy_map = _apply_descriptor_runtime_projection(
        problem,
        compiled_thermo.species_energy_map,
    )
    species_energy_map = _apply_catmap_electrochemical_species_projection(
        problem,
        species_energy_map,
        potential_v=_as_float(conditions.potential_v or 0.0),
    )
    if problem.physics_policy.value == "strict":
        missing_energy_species = [
            name
            for name, item in species.items()
            if item.role is not SpeciesRole.SITE and name not in species_energy_map
        ]
        if missing_energy_species:
            raise SchemaValidationError(
                "strict physics policy requires formation energies for species: "
                + ", ".join(sorted(missing_energy_species))
            )
    parameters = _compile_parameters(
        problem,
        network,
        reaction_kinetics,
        electrochem,
        conditions=conditions,
        species_energy_map=species_energy_map,
        species_interaction_model=species_interaction_model,
        second_order_interaction_model=second_order_interaction_model,
    )
    parameters = _apply_catmap_simple_electrochemical_runtime_projection(
        problem,
        network,
        parameters,
        potential_v=_as_float(conditions.potential_v or 0.0),
    )
    gas_partial_pressures = _compile_gas_partial_pressures(problem, network)
    initial_surface_coverages = _compile_meanfield_initial_surface_coverages(problem.initial_state)
    initial_gas_partial_pressures = _compile_meanfield_initial_gas_partial_pressures(
        problem, network
    )
    thermo_models = compiled_thermo.runtime_models
    compiled_problem = CompiledMeanfieldProblem(
        definition=problem,
        species=species,
        reactions=reactions,
        network=network,
        parameters=parameters,
        numerics=problem.solver.meanfield,
        gas_partial_pressures_bar=gas_partial_pressures,
        initial_surface_coverages=initial_surface_coverages,
        initial_gas_partial_pressures_bar=initial_gas_partial_pressures,
        uses_electrochem=bool(electrochem) or conditions.potential_v is not None,
        reactor_contract=_compile_meanfield_reactor_contract(problem),
        thermo_models=thermo_models,
        double_layer_by_species=_double_layer_by_species(problem.thermo),
        missing_kinetics_reactions=_missing_kinetics_reactions(problem, reaction_kinetics),
    )
    # ``build_runtime_parameters()`` materializes the runtime parameters and
    # runs the explicit detailed-balance check once at the projected compile
    # conditions; ``prepare_run()`` re-materializes the same parameters without
    # re-warning, so a violating problem emits exactly one warning.
    compiled_problem.build_runtime_parameters()
    return compiled_problem
