#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reaction path / flux analysis for mean-field microkinetic models.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
import warnings

import jax
import numpy as np

if TYPE_CHECKING:
    from hetkin.core import ReactionNetwork, ThermoKineticParameters
    from hetkin.meanfield.model import MicrokineticModel


@dataclass(frozen=True, slots=True)
class ReactionFlux:
    """Per-reaction directional flux decomposition."""

    label: str
    forward_rate: float
    reverse_rate: float
    net_rate: float
    reversibility: float


@dataclass(frozen=True, slots=True)
class FluxAnalysisResult:
    """Complete flux analysis at a single operating point."""

    reaction_fluxes: tuple[ReactionFlux, ...]
    species_production_rates: dict[str, float]
    species_consumption_rates: dict[str, float]
    dominant_pathway: tuple[str, ...]


def _reversibility(forward: float, reverse: float) -> float:
    """min(r_fwd, r_rev) / max(r_fwd, r_rev); 1 = quasi-equilibrated, 0 = irreversible."""
    larger = max(abs(forward), abs(reverse))
    if larger <= 0.0:
        return 0.0
    return min(abs(forward), abs(reverse)) / larger


def _find_dominant_pathway(
    network: ReactionNetwork,
    net_rates: np.ndarray,
) -> tuple[str, ...]:
    """Greedy max-flux traversal from gas reactants to gas products.

    Walks the reaction graph starting from reactions that consume gas-phase
    species.  At each step, the reaction carrying the largest absolute net
    flux among those not yet visited is appended, provided it connects to a
    species already produced by the current path.  The walk terminates when a
    gas product is produced or no unvisited connected reaction remains.
    """

    n_reactions = len(network.reaction_labels)
    gas_set = set(network.gas_indices)
    labels = list(network.reaction_labels)
    abs_rates = np.abs(net_rates)

    reactant_mat = np.asarray(network.reactant_matrix)
    product_mat = np.asarray(network.product_matrix)

    def reaction_reactant_species(r_idx: int) -> set[int]:
        return set(int(i) for i in np.where(reactant_mat[:, r_idx] > 0)[0])

    def reaction_product_species(r_idx: int) -> set[int]:
        return set(int(i) for i in np.where(product_mat[:, r_idx] > 0)[0])

    seed_reactions: list[int] = []
    for r_idx in range(n_reactions):
        if reaction_reactant_species(r_idx) & gas_set:
            seed_reactions.append(r_idx)

    if not seed_reactions:
        best = int(np.argmax(abs_rates))
        return (labels[best],)

    seed_reactions.sort(key=lambda i: abs_rates[i], reverse=True)
    start = seed_reactions[0]

    visited_reactions: set[int] = {start}
    path: list[int] = [start]
    reachable_species: set[int] = set(reaction_product_species(start))

    gas_product_reached = bool(reachable_species & gas_set)

    for _ in range(n_reactions):
        if gas_product_reached:
            break
        best_next: int | None = None
        best_flux = -1.0
        for r_idx in range(n_reactions):
            if r_idx in visited_reactions:
                continue
            reactants = reaction_reactant_species(r_idx)
            if not (reactants & reachable_species):
                continue
            if abs_rates[r_idx] > best_flux:
                best_flux = abs_rates[r_idx]
                best_next = r_idx
        if best_next is None:
            break
        visited_reactions.add(best_next)
        path.append(best_next)
        reachable_species |= reaction_product_species(best_next)
        gas_product_reached = bool(reaction_product_species(best_next) & gas_set)

    return tuple(labels[r_idx] for r_idx in path)


def compute_flux_analysis(
    model: MicrokineticModel,
    *,
    coverages: jax.Array | None = None,
    parameters: ThermoKineticParameters | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | jax.Array | None = None,
) -> FluxAnalysisResult:
    """Compute reaction flux analysis at steady state.

    If *coverages* is ``None``, solves for steady state first.
    """

    if coverages is None:
        theta_solved, solve_status = model.solve_steady_state_coverages_with_status(
            parameters=parameters,
            temperature=temperature,
            gas_partial_pressures=gas_partial_pressures,
        )
        coverages = theta_solved
        if not solve_status.converged:
            residual_text = (
                "unknown"
                if solve_status.residual_norm is None
                else f"{solve_status.residual_norm:.3e}"
            )
            warnings.warn(
                "compute_flux_analysis: steady-state solve did not converge "
                f"(residual norm {residual_text} after {solve_status.iterations} "
                "iterations); flux results may be unreliable",
                stacklevel=2,
            )

    directional = model.directional_rates(
        coverages,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )

    net_rates = model.net_rates_array(
        coverages,
        parameters=parameters,
        temperature=temperature,
        gas_partial_pressures=gas_partial_pressures,
    )

    reaction_fluxes: list[ReactionFlux] = []
    for label in model.network.reaction_labels:
        r_fwd, r_rev = directional[label]
        net = r_fwd - r_rev
        reaction_fluxes.append(
            ReactionFlux(
                label=label,
                forward_rate=r_fwd,
                reverse_rate=r_rev,
                net_rate=net,
                reversibility=_reversibility(r_fwd, r_rev),
            )
        )

    stoich = np.asarray(model.network.stoichiometric_matrix)
    net_rates_np = np.asarray(net_rates)
    species_rates = stoich @ net_rates_np

    production: dict[str, float] = {}
    consumption: dict[str, float] = {}
    for idx, name in enumerate(model.network.species_names):
        rate = float(species_rates[idx])
        if rate > 0.0:
            production[name] = rate
            consumption[name] = 0.0
        elif rate < 0.0:
            production[name] = 0.0
            consumption[name] = rate
        else:
            production[name] = 0.0
            consumption[name] = 0.0

    dominant = _find_dominant_pathway(model.network, net_rates_np)

    return FluxAnalysisResult(
        reaction_fluxes=tuple(reaction_fluxes),
        species_production_rates=production,
        species_consumption_rates=consumption,
        dominant_pathway=dominant,
    )
