#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reaction-network assembly and parameter packing helpers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import warnings

import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.species import SpeciesRole, infer_species_role

from .types import ReactionEquation, ReactionNetwork


def _ordered_species(
    equations: Sequence[ReactionEquation],
    species_order: Iterable[str] | None = None,
) -> tuple[str, ...]:
    ordered: list[str] = list(species_order or ())
    seen = set(ordered)

    for equation in equations:
        for term in (*equation.reactants, *equation.products):
            if term.species not in seen:
                ordered.append(term.species)
                seen.add(term.species)

    site_name = next(
        (name for name in ordered if infer_species_role(name) is SpeciesRole.SITE),
        None,
    )
    if site_name is not None:
        ordered = [site_name] + [name for name in ordered if name != site_name]
    return tuple(ordered)


def build_reaction_network(
    equations: Sequence[ReactionEquation],
    *,
    species_order: Iterable[str] | None = None,
    species_roles: Mapping[str, SpeciesRole] | None = None,
) -> ReactionNetwork:
    """Convert symbolic reactions into fixed-size stoichiometric arrays."""

    species_names = _ordered_species(equations, species_order=species_order)
    species_index = {name: idx for idx, name in enumerate(species_names)}
    n_species = len(species_names)
    n_reactions = len(equations)

    reactants = jnp.zeros((n_species, n_reactions), dtype=float)
    products = jnp.zeros((n_species, n_reactions), dtype=float)

    for reaction_idx, equation in enumerate(equations):
        for term in equation.reactants:
            reactants = reactants.at[species_index[term.species], reaction_idx].add(
                term.coefficient
            )
        for term in equation.products:
            products = products.at[species_index[term.species], reaction_idx].add(term.coefficient)

    role_overrides = dict(species_roles or {})
    resolved_species_roles = tuple(
        role_overrides.get(name, infer_species_role(name)) for name in species_names
    )
    surface_indices = tuple(
        idx
        for idx, role in enumerate(resolved_species_roles)
        if role in {SpeciesRole.SITE, SpeciesRole.SURFACE}
    )
    gas_indices = tuple(
        idx for idx, role in enumerate(resolved_species_roles) if role is SpeciesRole.GAS
    )
    site_indices = tuple(
        idx for idx, role in enumerate(resolved_species_roles) if role is SpeciesRole.SITE
    )
    site_index = next(
        iter(site_indices),
        -1,
    )

    return ReactionNetwork(
        species_names=species_names,
        reaction_labels=tuple(equation.label for equation in equations),
        species_roles=resolved_species_roles,
        surface_indices=surface_indices,
        gas_indices=gas_indices,
        reactant_matrix=reactants,
        product_matrix=products,
        stoichiometric_matrix=products - reactants,
        reversible_mask=jnp.asarray(
            [1.0 if equation.reversible else 0.0 for equation in equations],
            dtype=float,
        ),
        site_index=site_index,
        site_indices=site_indices,
    )


def _resolve_species_names(
    target: ReactionNetwork | Sequence[str],
) -> tuple[str, ...]:
    if isinstance(target, ReactionNetwork):
        return target.species_names
    return tuple(target)


def _resolve_reaction_labels(
    target: ReactionNetwork | Sequence[str],
) -> tuple[str, ...]:
    if isinstance(target, ReactionNetwork):
        return target.reaction_labels
    return tuple(target)


def pack_species_energies(
    target: ReactionNetwork | Sequence[str],
    values: Mapping[str, float],
    *,
    default: float = 0.0,
) -> jnp.ndarray:
    """Pack a species-energy mapping into the network ordering.

    Species absent from ``values`` fall back to ``default`` and trigger a
    warning (once per message location via the default warning filter), so a
    missing thermo entry cannot silently become a 0 eV baseline.
    """

    species_names = _resolve_species_names(target)
    missing = [name for name in species_names if name not in values]
    if missing:
        warnings.warn(
            "species energies missing for "
            f"{', '.join(sorted(missing))}; using default {default}",
            stacklevel=2,
        )
    return jnp.asarray([values.get(name, default) for name in species_names], dtype=float)


def pack_reaction_parameters(
    target: ReactionNetwork | Sequence[str],
    values: Mapping[str, float],
    *,
    default: float = 0.0,
) -> jnp.ndarray:
    """Pack reaction-aligned parameters into a fixed-size JAX array."""

    reaction_labels = _resolve_reaction_labels(target)
    return jnp.asarray([values.get(name, default) for name in reaction_labels], dtype=float)
