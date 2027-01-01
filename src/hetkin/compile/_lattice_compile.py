#!/usr/bin/env python3
"""Lattice KMC problem compilation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import jax
import jax.numpy as jnp

from hetkin.core import ElementaryStep, SpeciesRole
from hetkin.core.species import infer_species_role
from hetkin.lattice import (
    Cluster,
    ClusterExpansion,
    Lattice,
    MultiSiteLattice,
    NanoparticleGeometry,
    SiteDefinition,
)
from hetkin.schema import (
    InitialState,
    KmcAccelerationDef,
    LatticeModelDef,
    LatticeNumerics,
    LatticeStateInit,
    MultidentateSpeciesDef,
    ProblemDefinition,
    SolverFamily,
    StoichTerm,
)
from hetkin.schema.validation import SchemaValidationError, ensure_integer

from ._contracts import CompiledLatticeProblem
from ._kinetics import (
    _as_float,
    _as_int,
    _compiled_barrier_ev,
    _compiled_prefactor,
    _compiled_rate_mode,
    _electrochem_by_reaction,
    _expand_reaction_tokens,
    _missing_kinetics_reactions,
    _reaction_kinetics_by_name,
    _require_complete_kinetics,
    _require_concrete_conditions,
    _validate_reaction_balances,
)


def _validate_canonical_lattice_acceleration(
    problem: ProblemDefinition,
    acceleration: KmcAccelerationDef,
    numerics: LatticeNumerics,
) -> None:
    """Fail closed around the bounded canonical acceleration contract."""

    strategy = acceleration.strategy
    if strategy not in {"none", "rate_rescaling"}:
        raise SchemaValidationError(
            "[compile.lattice.acceleration_experimental_only] canonical trajectory execution "
            f"does not support acceleration strategy {strategy!r}; superbasin and tau_leaping "
            "are reserved and not implemented"
        )
    if numerics.backend not in {"python_baseline", "numba"}:
        raise SchemaValidationError(
            "[compile.lattice.acceleration_backend] unsupported canonical KMC backend "
            f"{numerics.backend!r}"
        )
    if strategy != "none" and numerics.backend != "python_baseline":
        raise SchemaValidationError(
            "[compile.lattice.acceleration_backend] canonical KMC acceleration requires "
            "backend='python_baseline'; the numba backend is outside this acceleration contract"
        )
    if strategy != "rate_rescaling":
        return
    if any(reaction.pattern is not None for reaction in problem.chemistry.reactions):
        raise SchemaValidationError(
            "[compile.lattice.acceleration_pattern] canonical rate_rescaling does not support "
            "graph-pattern reactions"
        )

    def reaction_tokens(terms: Sequence[StoichTerm]) -> tuple[str, ...]:
        tokens: list[str] = []
        for term in terms:
            coefficient = ensure_integer(
                term.coefficient,
                field_name="lattice acceleration reaction coefficient",
            )
            tokens.extend([term.species] * coefficient)
        return tuple(sorted(tokens))

    reaction_sides = [
        (reaction_tokens(reaction.reactants), reaction_tokens(reaction.products))
        for reaction in problem.chemistry.reactions
    ]
    has_explicit_reverse_pair = any(
        index != other_index and reactants == other_products and products == other_reactants
        for index, (reactants, products) in enumerate(reaction_sides)
        for other_index, (other_reactants, other_products) in enumerate(reaction_sides)
    )
    if not has_explicit_reverse_pair:
        raise SchemaValidationError(
            "[compile.lattice.acceleration_reverse_pair] canonical rate_rescaling requires at "
            "least one explicit microscopic forward/reverse reaction pair"
        )


def compile_lattice_problem(problem: ProblemDefinition) -> CompiledLatticeProblem:
    """Compile a lattice schema problem into KMC runtime inputs."""

    if problem.solver.family is not SolverFamily.LATTICE_KMC:
        raise SchemaValidationError("compile_lattice_problem requires a lattice solver request")
    _validate_reaction_balances(problem)
    conditions = _require_concrete_conditions(problem)
    numerics = problem.solver.lattice
    if numerics is None:
        raise SchemaValidationError("lattice solver request requires lattice numerics")
    acceleration = problem.solver.acceleration
    if acceleration is not None:
        _validate_canonical_lattice_acceleration(problem, acceleration, numerics)
    lattice_init = _require_lattice_initial_state(problem.initial_state)
    lattice_model = _require_lattice_model(problem)
    reaction_kinetics = _reaction_kinetics_by_name(problem.thermo)
    _require_complete_kinetics(problem, reaction_kinetics)
    electrochem = _electrochem_by_reaction(problem)
    steps = tuple(
        ElementaryStep(
            label=reaction_def.name,
            reactants=_expand_reaction_tokens(reaction_def.reactants),
            products=_expand_reaction_tokens(reaction_def.products),
            activation_energy=_compiled_barrier_ev(
                kinetics=reaction_kinetics.get(reaction_def.name),
                electrochem=electrochem.get(reaction_def.name),
                potential_v=conditions.potential_v,
            ),
            pre_exponential=_compiled_prefactor(reaction_kinetics.get(reaction_def.name)),
            rate_mode=_compiled_rate_mode(reaction_kinetics.get(reaction_def.name)),
            reversible=reaction_def.reversible,
            electrons_transferred=(
                electrochem[reaction_def.name].electrons_transferred
                if reaction_def.name in electrochem
                else 0
            ),
            symmetry_factor=(
                electrochem[reaction_def.name].symmetry_factor
                if reaction_def.name in electrochem
                else 0.5
            ),
            site_types=reaction_def.site_types,
        )
        for reaction_def in problem.chemistry.reactions
    )
    # Augment steps with multi-dentate patterns if present in metadata
    steps = _augment_steps_with_multidentate_patterns(steps, problem)

    runtime_lattice = _compile_runtime_lattice(lattice_model, lattice_init.shape)
    initial_codes = _compile_lattice_initial_state(
        steps=steps,
        total_sites=_as_int(runtime_lattice.size),
        occupancy_counts=lattice_init.occupancy_counts,
        site_species=lattice_init.site_species,
        random_seed=(
            lattice_init.random_seed
            if lattice_init.random_seed is not None
            else numerics.random_seed
        ),
    )
    missing_kinetics_reactions = _missing_kinetics_reactions(problem, reaction_kinetics)
    return CompiledLatticeProblem(
        definition=problem,
        numerics=numerics,
        lattice_shape=lattice_init.shape,
        lattice_model=runtime_lattice,
        initial_site_codes=initial_codes,
        steps=steps,
        cluster_expansion=_compile_cluster_expansion(lattice_model),
        missing_kinetics_reactions=missing_kinetics_reactions,
    )


def _require_lattice_initial_state(initial_state: InitialState | None) -> LatticeStateInit:
    if initial_state is None or initial_state.lattice is None:
        raise SchemaValidationError("lattice compile requires a lattice initial state")
    return initial_state.lattice


def _require_lattice_model(problem: ProblemDefinition) -> LatticeModelDef:
    if problem.lattice is None:
        raise SchemaValidationError("lattice compile requires a lattice model")
    return problem.lattice


def _compile_lattice_initial_state(
    *,
    steps: tuple[ElementaryStep, ...],
    total_sites: int,
    occupancy_counts: dict[str, int],
    site_species: tuple[str, ...],
    random_seed: int,
) -> jax.Array | None:
    if total_sites <= 0:
        raise SchemaValidationError("lattice shape must define a positive number of sites")
    site_token = _infer_site_token(steps)
    token_to_code = {site_token: 0}
    surface_tokens = _ordered_surface_species(steps)
    token_to_code.update({token: idx + 1 for idx, token in enumerate(surface_tokens)})
    if site_species:
        if len(site_species) != total_sites:
            raise SchemaValidationError(
                "lattice site_species length must match the total number of lattice sites"
            )
        try:
            return jnp.asarray([token_to_code[token] for token in site_species], dtype=jnp.int32)
        except KeyError as exc:
            raise SchemaValidationError(f"unknown lattice site species: {exc.args[0]}") from exc
    if not occupancy_counts:
        return None
    total_occupied = sum(_as_int(value) for value in occupancy_counts.values())
    if total_occupied > total_sites:
        raise SchemaValidationError("lattice occupancy counts exceed available lattice sites")
    codes = jnp.zeros((total_sites,), dtype=jnp.int32)
    assignments: list[int] = []
    for name, count in occupancy_counts.items():
        if name not in token_to_code:
            raise SchemaValidationError(f"unknown lattice occupancy species: {name}")
        assignments.extend([token_to_code[name]] * _as_int(count))
    if not assignments:
        return codes
    key = jax.random.PRNGKey(_as_int(random_seed))
    indices = jax.random.permutation(key, total_sites)[: len(assignments)]
    return codes.at[indices].set(jnp.asarray(assignments, dtype=jnp.int32))


def _infer_site_token(steps: tuple[ElementaryStep, ...]) -> str:
    for step in steps:
        for token in (*step.reactants, *step.products):
            if token == "*" or token.endswith("_s") or token == "s":
                return token
    return "*"


def _ordered_surface_species(steps: tuple[ElementaryStep, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for step in steps:
        for token in (*step.reactants, *step.products):
            if infer_species_role(token) is SpeciesRole.SURFACE and token not in seen:
                ordered.append(token)
                seen.add(token)
    return tuple(ordered)


def _compile_runtime_lattice(
    lattice_model: LatticeModelDef,
    shape: tuple[int, ...],
) -> Lattice | MultiSiteLattice | NanoparticleGeometry:
    # Nanoparticle topologies dispatch to NanoparticleGeometry
    nanoparticle_topologies = {
        "nanoparticle_icosahedron",
        "nanoparticle_cuboctahedron",
        "nanoparticle_custom",
    }
    if lattice_model.topology in nanoparticle_topologies:
        return _compile_nanoparticle_geometry(lattice_model)

    ndim = len(shape)
    if ndim < 1 or ndim > 3:
        raise SchemaValidationError("lattice compile supports 1 to 3 lattice axes")

    # Built-in single-site topologies dispatched to Lattice
    builtin_lattice_types = {
        "rectangular",
        "hexagonal",
        "triangular",
        "simple_cubic",
        "fcc",
        "bcc",
    }
    if lattice_model.topology in builtin_lattice_types:
        return Lattice(shape=shape, lattice_type=lattice_model.topology)

    # Custom multi-site lattice
    assert lattice_model.cell_vectors is not None
    explicit_bonds: tuple[tuple[int, int, tuple[int, ...]], ...] | None = None
    if lattice_model.explicit_neighbors:
        site_index = {item.name: index for index, item in enumerate(lattice_model.site_types)}
        explicit_bonds = tuple(
            (site_index[bond.left_site], site_index[bond.right_site], bond.cell_offset)
            for bond in lattice_model.explicit_neighbors
        )
    elif lattice_model.neighbor_cutoff_ang is None:
        raise SchemaValidationError(
            "custom lattice model requires neighbor_cutoff_ang or explicit_neighbors"
        )
    return MultiSiteLattice(
        cell_vectors=lattice_model.cell_vectors,
        sites=tuple(
            SiteDefinition(
                site_type=item.name,
                fractional_coords=item.fractional_coords,
            )
            for item in lattice_model.site_types
        ),
        repeat=shape,
        neighbor_cutoff_ang=lattice_model.neighbor_cutoff_ang,
        explicit_neighbors=explicit_bonds,
        lattice_constant_ang=lattice_model.lattice_constant_ang,
    )


def _compile_nanoparticle_geometry(
    lattice_model: LatticeModelDef,
) -> NanoparticleGeometry:
    """Compile a nanoparticle topology into a NanoparticleGeometry."""
    import numpy as np

    nano = lattice_model.nanoparticle
    if nano is None:
        raise SchemaValidationError(
            "nanoparticle lattice topology requires a nanoparticle definition"
        )

    topology = lattice_model.topology
    if topology == "nanoparticle_icosahedron":
        if nano.n_shells is None:
            raise SchemaValidationError("nanoparticle_icosahedron requires n_shells")
        return NanoparticleGeometry.icosahedron(
            nano.n_shells,
            bond_length=nano.bond_length_ang,
        )
    if topology == "nanoparticle_cuboctahedron":
        if nano.n_shells is None:
            raise SchemaValidationError("nanoparticle_cuboctahedron requires n_shells")
        return NanoparticleGeometry.cuboctahedron(
            nano.n_shells,
            bond_length=nano.bond_length_ang,
        )
    if topology == "nanoparticle_custom":
        if nano.positions is None:
            raise SchemaValidationError("nanoparticle_custom requires positions")
        if nano.neighbor_cutoff_ang is None:
            raise SchemaValidationError("nanoparticle_custom requires neighbor_cutoff_ang")
        positions = np.array(nano.positions, dtype=np.float64)
        return NanoparticleGeometry.from_positions(
            positions,
            site_types=nano.site_type_labels,
            neighbor_cutoff_ang=nano.neighbor_cutoff_ang,
        )
    raise SchemaValidationError(f"unsupported nanoparticle topology: {topology!r}")


def _augment_steps_with_multidentate_patterns(
    steps: tuple[ElementaryStep, ...],
    problem: ProblemDefinition,
) -> tuple[ElementaryStep, ...]:
    """Detect multi-dentate species definitions in problem metadata and
    attach ReactionPattern objects to matching elementary steps.

    Multi-dentate definitions are read from ``problem.metadata["multidentate_species"]``
    as a sequence of :class:`MultidentateSpeciesDef` objects.  For each
    definition, steps whose surface reactants include the foot labels are
    augmented with a :class:`ReactionPattern` that constrains geometric
    placement.

    Steps that already carry a ``reaction_pattern`` are left unchanged.
    """
    from hetkin.lattice.multidentate import (
        MultidentateSpecies,
        build_multidentate_adsorption_pattern,
        build_multidentate_desorption_pattern,
    )

    raw_defs = problem.metadata.get("multidentate_species")
    if not isinstance(raw_defs, (list, tuple)):
        return steps

    # Build the same token-to-code mapping used by EventDrivenKMC
    site_token = _infer_site_token(steps)
    token_to_code: dict[str, int] = {site_token: 0}
    surface_tokens = _ordered_surface_species(steps)
    token_to_code.update({token: idx + 1 for idx, token in enumerate(surface_tokens)})

    # Convert schema defs to runtime MultidentateSpecies
    md_species_list: list[MultidentateSpecies] = []
    for md_def in raw_defs:
        if isinstance(md_def, MultidentateSpeciesDef):
            foot_codes = tuple(token_to_code.get(label, -1) for label in md_def.foot_labels)
            if any(c < 0 for c in foot_codes):
                continue  # foot label not in mechanism; skip
            md_species_list.append(
                MultidentateSpecies(
                    name=md_def.name,
                    denticity=md_def.denticity,
                    foot_species=foot_codes,
                    connectivity=md_def.connectivity,
                )
            )

    if not md_species_list:
        return steps

    vacant_code = token_to_code[site_token]

    # Build a lookup from foot labels set -> multi-dentate species
    foot_label_to_md: dict[frozenset[str], MultidentateSpecies] = {}
    foot_label_to_def: dict[frozenset[str], MultidentateSpeciesDef] = {}
    for md_def, md_sp in zip(raw_defs, md_species_list, strict=True):
        if isinstance(md_def, MultidentateSpeciesDef):
            key = frozenset(md_def.foot_labels)
            foot_label_to_md[key] = md_sp
            foot_label_to_def[key] = md_def

    augmented: list[ElementaryStep] = []
    for step in steps:
        if step.reaction_pattern is not None:
            augmented.append(step)
            continue

        # Check if this step's surface reactants or products match a
        # multi-dentate species' foot labels
        sr_tokens = set(step.surface_reactants)
        sp_tokens = set(step.surface_products)

        matched_md = None
        is_adsorption = False
        for foot_key, md_sp in foot_label_to_md.items():
            md_def = foot_label_to_def[foot_key]
            foot_set = set(md_def.foot_labels)
            if foot_set.issubset(sp_tokens) and not foot_set.issubset(sr_tokens):
                # Adsorption: products contain the foot labels
                matched_md = md_sp
                is_adsorption = True
                break
            if foot_set.issubset(sr_tokens) and not foot_set.issubset(sp_tokens):
                # Desorption: reactants contain the foot labels
                matched_md = md_sp
                is_adsorption = False
                break

        if matched_md is not None:
            if is_adsorption:
                pattern = build_multidentate_adsorption_pattern(matched_md, vacant_code)
            else:
                pattern = build_multidentate_desorption_pattern(matched_md, vacant_code)
            augmented.append(replace(step, reaction_pattern=pattern))
        else:
            augmented.append(step)

    return tuple(augmented)


def _compile_cluster_expansion(lattice_model: LatticeModelDef) -> ClusterExpansion:
    clusters = tuple(
        Cluster(
            species=item.species,
            site_types=item.site_types,
            neighbor_shell=item.neighbor_shell,
            energy_ev=_as_float(item.energy_ev),
            multiplicity=item.multiplicity,
        )
        for item in lattice_model.cluster_terms
    )
    return ClusterExpansion(
        pair_energies={
            (item.left_species, item.right_species): _as_float(item.energy_ev)
            for item in lattice_model.pair_interactions
        },
        clusters=clusters,
    )
