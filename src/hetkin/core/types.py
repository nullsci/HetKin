#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: JAX-friendly symbolic and array-backed core domain types.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias, cast

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.species import SpeciesRole
from hetkin.core.units import K_B_EV

if TYPE_CHECKING:
    from hetkin.core.coverage import (
        CoverageInteractionModel,
        SecondOrderCoverageInteraction,
        SpeciesCoverageInteraction,
    )

ReactionNetworkAux: TypeAlias = tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[SpeciesRole, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
    tuple[int, ...],
]
ThermoChildren: TypeAlias = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]
ThermoAux: TypeAlias = tuple[
    "CoverageInteractionModel | None",
    "SpeciesCoverageInteraction | None",
    "SecondOrderCoverageInteraction | None",
]


@dataclass(frozen=True, slots=True)
class ReactionTerm:
    """Single stoichiometric term in a symbolic reaction expression."""

    species: str
    coefficient: float = 1.0


@dataclass(frozen=True, slots=True)
class ReactionEquation:
    """Parsed elementary reaction before conversion to fixed-size arrays."""

    label: str
    reactants: tuple[ReactionTerm, ...]
    products: tuple[ReactionTerm, ...]
    reversible: bool = False

    @property
    def net_stoichiometry(self) -> dict[str, float]:
        balance: dict[str, float] = {}
        for term in self.products:
            balance[term.species] = balance.get(term.species, 0.0) + term.coefficient
        for term in self.reactants:
            balance[term.species] = balance.get(term.species, 0.0) - term.coefficient
        return balance


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class ReactionNetwork:
    """Fixed-size stoichiometric representation for JAX transforms."""

    species_names: tuple[str, ...]
    reaction_labels: tuple[str, ...]
    species_roles: tuple[SpeciesRole, ...]
    surface_indices: tuple[int, ...]
    gas_indices: tuple[int, ...]
    reactant_matrix: jax.Array
    product_matrix: jax.Array
    stoichiometric_matrix: jax.Array
    reversible_mask: jax.Array | None = None
    site_index: int = -1
    site_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "reactant_matrix", jnp.asarray(self.reactant_matrix, dtype=float))
        object.__setattr__(self, "product_matrix", jnp.asarray(self.product_matrix, dtype=float))
        object.__setattr__(
            self,
            "stoichiometric_matrix",
            jnp.asarray(self.stoichiometric_matrix, dtype=float),
        )
        if self.reversible_mask is None:
            reversible_mask = jnp.ones((len(self.reaction_labels),), dtype=float)
        else:
            reversible_mask = jnp.asarray(self.reversible_mask, dtype=float)
        object.__setattr__(self, "reversible_mask", reversible_mask)

    @property
    def n_species(self) -> int:
        return len(self.species_names)

    @property
    def n_reactions(self) -> int:
        return len(self.reaction_labels)

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
        ReactionNetworkAux,
    ]:
        children = (
            self.reactant_matrix,
            self.product_matrix,
            self.stoichiometric_matrix,
            self.reversible_mask,
        )
        aux: ReactionNetworkAux = (
            self.species_names,
            self.reaction_labels,
            self.species_roles,
            self.surface_indices,
            self.gas_indices,
            self.site_index,
            self.site_indices,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: ReactionNetworkAux,
        children: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
    ) -> ReactionNetwork:
        (
            species_names,
            reaction_labels,
            species_roles,
            surface_indices,
            gas_indices,
            site_index,
            site_indices,
        ) = aux_data
        reactant_matrix, product_matrix, stoichiometric_matrix, reversible_mask = children
        return cls(
            species_names=species_names,
            reaction_labels=reaction_labels,
            species_roles=species_roles,
            surface_indices=surface_indices,
            gas_indices=gas_indices,
            reactant_matrix=reactant_matrix,
            product_matrix=product_matrix,
            stoichiometric_matrix=stoichiometric_matrix,
            reversible_mask=reversible_mask,
            site_index=site_index,
            site_indices=site_indices,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class ThermoKineticParameters:
    """Array-packed thermodynamic and kinetic parameters."""

    species_energies: jax.Array
    prefactor_log: jax.Array
    base_activation_energy: jax.Array
    bep_alpha: jax.Array
    coverage_interactions: jax.Array
    forward_temperature_exponent: jax.Array | None = None
    reverse_temperature_exponent: jax.Array | None = None
    reverse_prefactor_log: jax.Array | None = None
    reverse_activation_energy: jax.Array | None = None
    transition_state_matrix: jax.Array | None = None
    transition_state_offsets: jax.Array | None = None
    transition_state_electronic_mask: jax.Array | None = None
    species_thermo_correction: jax.Array | None = None
    boltzmann_ev_per_k: jax.Array | float | None = None
    electrochem_energy_shift: jax.Array | None = None
    blowers_masel_intrinsic_barrier: jax.Array | None = None
    blowers_masel_bond_energy: jax.Array | None = None
    coverage_interaction_model: CoverageInteractionModel | None = None
    species_interaction_matrix: jax.Array | None = None
    species_interaction_model: SpeciesCoverageInteraction | None = None
    second_order_interaction_matrix: jax.Array | None = None
    second_order_interaction_model: SecondOrderCoverageInteraction | None = None
    electrochem_kinetics_mode: jax.Array | None = None
    reorganization_energy_ev: jax.Array | None = None
    transition_state_stark_shift: jax.Array | None = None
    reaction_free_energy_offset_ev: jax.Array | None = None
    intrinsic_barrier_latent: jax.Array | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "species_energies", jnp.asarray(self.species_energies, dtype=float)
        )
        object.__setattr__(self, "prefactor_log", jnp.asarray(self.prefactor_log, dtype=float))
        if self.forward_temperature_exponent is None:
            forward_temperature_exponent = jnp.zeros_like(self.prefactor_log, dtype=float)
        else:
            forward_temperature_exponent = jnp.asarray(
                self.forward_temperature_exponent, dtype=float
            )
        object.__setattr__(
            self,
            "forward_temperature_exponent",
            forward_temperature_exponent,
        )
        if self.reverse_temperature_exponent is None:
            reverse_temperature_exponent = jnp.asarray(forward_temperature_exponent, dtype=float)
        else:
            reverse_temperature_exponent = jnp.asarray(
                self.reverse_temperature_exponent, dtype=float
            )
        object.__setattr__(
            self,
            "reverse_temperature_exponent",
            reverse_temperature_exponent,
        )
        if self.reverse_prefactor_log is None:
            reverse_prefactor_log = jnp.asarray(self.prefactor_log, dtype=float)
        else:
            reverse_prefactor_log = jnp.asarray(self.reverse_prefactor_log, dtype=float)
        object.__setattr__(self, "reverse_prefactor_log", reverse_prefactor_log)
        object.__setattr__(
            self,
            "base_activation_energy",
            jnp.asarray(self.base_activation_energy, dtype=float),
        )
        object.__setattr__(self, "bep_alpha", jnp.asarray(self.bep_alpha, dtype=float))
        object.__setattr__(
            self,
            "coverage_interactions",
            jnp.asarray(self.coverage_interactions, dtype=float),
        )
        if self.reverse_activation_energy is None:
            reverse = jnp.full_like(self.base_activation_energy, jnp.nan, dtype=float)
        else:
            reverse = jnp.asarray(self.reverse_activation_energy, dtype=float)
        object.__setattr__(self, "reverse_activation_energy", reverse)
        n_reactions = int(self.base_activation_energy.shape[0])
        n_species = int(self.species_energies.shape[0])
        if self.transition_state_matrix is None:
            transition_state_matrix = jnp.full((n_reactions, n_species), jnp.nan, dtype=float)
        else:
            transition_state_matrix = jnp.asarray(self.transition_state_matrix, dtype=float)
        if self.transition_state_offsets is None:
            transition_state_offsets = jnp.full((n_reactions,), jnp.nan, dtype=float)
        else:
            transition_state_offsets = jnp.asarray(self.transition_state_offsets, dtype=float)
        object.__setattr__(self, "transition_state_matrix", transition_state_matrix)
        object.__setattr__(self, "transition_state_offsets", transition_state_offsets)
        if self.transition_state_electronic_mask is None:
            ts_electronic_mask = jnp.zeros((n_reactions,), dtype=bool)
        else:
            ts_electronic_mask = jnp.asarray(self.transition_state_electronic_mask, dtype=bool)
        if self.species_thermo_correction is None:
            species_thermo_correction = jnp.zeros((n_species,), dtype=float)
        else:
            species_thermo_correction = jnp.asarray(self.species_thermo_correction, dtype=float)
        object.__setattr__(self, "transition_state_electronic_mask", ts_electronic_mask)
        object.__setattr__(self, "species_thermo_correction", species_thermo_correction)
        if self.boltzmann_ev_per_k is None:
            boltzmann_ev_per_k = jnp.asarray(K_B_EV, dtype=float)
        else:
            boltzmann_ev_per_k = jnp.asarray(self.boltzmann_ev_per_k, dtype=float)
        object.__setattr__(self, "boltzmann_ev_per_k", boltzmann_ev_per_k)
        if self.electrochem_energy_shift is None:
            electrochem_energy_shift = jnp.zeros((n_reactions,), dtype=float)
        else:
            electrochem_energy_shift = jnp.asarray(self.electrochem_energy_shift, dtype=float)
        object.__setattr__(self, "electrochem_energy_shift", electrochem_energy_shift)
        if self.blowers_masel_intrinsic_barrier is not None:
            object.__setattr__(
                self,
                "blowers_masel_intrinsic_barrier",
                jnp.asarray(self.blowers_masel_intrinsic_barrier, dtype=float),
            )
        if self.blowers_masel_bond_energy is not None:
            object.__setattr__(
                self,
                "blowers_masel_bond_energy",
                jnp.asarray(self.blowers_masel_bond_energy, dtype=float),
            )
        if self.species_interaction_matrix is not None:
            object.__setattr__(
                self,
                "species_interaction_matrix",
                jnp.asarray(self.species_interaction_matrix, dtype=float),
            )
        if self.second_order_interaction_matrix is not None:
            object.__setattr__(
                self,
                "second_order_interaction_matrix",
                jnp.asarray(self.second_order_interaction_matrix, dtype=float),
            )
        if self.electrochem_kinetics_mode is not None:
            object.__setattr__(
                self,
                "electrochem_kinetics_mode",
                jnp.asarray(self.electrochem_kinetics_mode, dtype=jnp.int32),
            )
        if self.reorganization_energy_ev is not None:
            object.__setattr__(
                self,
                "reorganization_energy_ev",
                jnp.asarray(self.reorganization_energy_ev, dtype=float),
            )
        if self.transition_state_stark_shift is not None:
            object.__setattr__(
                self,
                "transition_state_stark_shift",
                jnp.asarray(self.transition_state_stark_shift, dtype=float),
            )
        if self.reaction_free_energy_offset_ev is not None:
            object.__setattr__(
                self,
                "reaction_free_energy_offset_ev",
                jnp.asarray(self.reaction_free_energy_offset_ev, dtype=float),
            )
        if self.intrinsic_barrier_latent is not None:
            object.__setattr__(
                self,
                "intrinsic_barrier_latent",
                jnp.asarray(self.intrinsic_barrier_latent, dtype=float),
            )

    def tree_flatten(self) -> tuple[ThermoChildren, ThermoAux]:
        children: ThermoChildren = (
            self.species_energies,
            self.prefactor_log,
            cast(jax.Array, self.forward_temperature_exponent),
            cast(jax.Array, self.reverse_temperature_exponent),
            cast(jax.Array, self.reverse_prefactor_log),
            self.base_activation_energy,
            self.bep_alpha,
            self.coverage_interactions,
            cast(jax.Array, self.reverse_activation_energy),
            cast(jax.Array, self.transition_state_matrix),
            cast(jax.Array, self.transition_state_offsets),
            cast(jax.Array, self.transition_state_electronic_mask),
            cast(jax.Array, self.species_thermo_correction),
            cast(jax.Array, self.boltzmann_ev_per_k),
            cast(jax.Array, self.electrochem_energy_shift),
            self.blowers_masel_intrinsic_barrier,
            self.blowers_masel_bond_energy,
            self.species_interaction_matrix,
            self.second_order_interaction_matrix,
            self.electrochem_kinetics_mode,
            self.reorganization_energy_ev,
            self.transition_state_stark_shift,
            self.reaction_free_energy_offset_ev,
            self.intrinsic_barrier_latent,
        )
        aux: ThermoAux = (
            self.coverage_interaction_model,
            self.species_interaction_model,
            self.second_order_interaction_model,
        )
        return children, aux

    @classmethod
    def tree_unflatten(
        cls, aux_data: ThermoAux, children: ThermoChildren
    ) -> ThermoKineticParameters:
        (
            coverage_interaction_model,
            species_interaction_model,
            second_order_interaction_model,
        ) = aux_data
        (
            species_energies,
            prefactor_log,
            forward_temperature_exponent,
            reverse_temperature_exponent,
            reverse_prefactor_log,
            base_activation_energy,
            bep_alpha,
            coverage_interactions,
            reverse_activation_energy,
            transition_state_matrix,
            transition_state_offsets,
            transition_state_electronic_mask,
            species_thermo_correction,
            boltzmann_ev_per_k,
            electrochem_energy_shift,
            blowers_masel_intrinsic_barrier,
            blowers_masel_bond_energy,
            species_interaction_matrix,
            second_order_interaction_matrix,
            electrochem_kinetics_mode,
            reorganization_energy_ev,
            transition_state_stark_shift,
            reaction_free_energy_offset_ev,
            intrinsic_barrier_latent,
        ) = children
        return cls(
            species_energies=species_energies,
            prefactor_log=prefactor_log,
            forward_temperature_exponent=forward_temperature_exponent,
            reverse_temperature_exponent=reverse_temperature_exponent,
            reverse_prefactor_log=reverse_prefactor_log,
            base_activation_energy=base_activation_energy,
            bep_alpha=bep_alpha,
            coverage_interactions=coverage_interactions,
            reverse_activation_energy=reverse_activation_energy,
            transition_state_matrix=transition_state_matrix,
            transition_state_offsets=transition_state_offsets,
            transition_state_electronic_mask=transition_state_electronic_mask,
            species_thermo_correction=species_thermo_correction,
            boltzmann_ev_per_k=boltzmann_ev_per_k,
            electrochem_energy_shift=electrochem_energy_shift,
            blowers_masel_intrinsic_barrier=blowers_masel_intrinsic_barrier,
            blowers_masel_bond_energy=blowers_masel_bond_energy,
            coverage_interaction_model=coverage_interaction_model,
            species_interaction_matrix=species_interaction_matrix,
            species_interaction_model=species_interaction_model,
            second_order_interaction_matrix=second_order_interaction_matrix,
            second_order_interaction_model=second_order_interaction_model,
            electrochem_kinetics_mode=electrochem_kinetics_mode,
            reorganization_energy_ev=reorganization_energy_ev,
            transition_state_stark_shift=transition_state_stark_shift,
            reaction_free_energy_offset_ev=reaction_free_energy_offset_ev,
            intrinsic_barrier_latent=intrinsic_barrier_latent,
        )
