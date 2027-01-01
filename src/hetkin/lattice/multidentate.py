#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Multi-dentate adsorption support for lattice KMC.

Provides dataclasses and pattern-building functions for species that occupy
multiple lattice sites simultaneously (bidentate, tridentate, etc.).
Uses the species-code approach: each foot of a multi-dentate species is
represented by a distinct species code, linked by naming convention.

The generated ReactionPatterns integrate with the existing pattern matching
infrastructure from Gap #16 (graph-theoretical event pattern matching).
"""

from __future__ import annotations

from dataclasses import dataclass

from hetkin.lattice.pattern_matching import (
    PatternEdge,
    PatternNode,
    ReactionPattern,
)


@dataclass(frozen=True, slots=True)
class MultidentateSpecies:
    """Description of a species that occupies multiple lattice sites.

    Parameters
    ----------
    name:
        Human-readable name for the multi-dentate species (e.g. ``"CO_bridge"``).
    denticity:
        Number of sites occupied (2 for bidentate, 3 for tridentate, etc.).
    foot_species:
        Species codes for each foot, ordered by foot index.  Length must
        equal ``denticity``.
    connectivity:
        Topology constraints between feet.  Each element is
        ``(foot_a, foot_b, neighbor_shell)`` requiring that the sites
        occupied by foot_a and foot_b are neighbors at the given shell
        distance.  If ``None``, defaults to a linear chain
        (foot 0-1 at shell 1, foot 1-2 at shell 1, etc.).
    """

    name: str
    denticity: int
    foot_species: tuple[int, ...]
    connectivity: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        if self.denticity < 2:
            raise ValueError(
                f"denticity must be >= 2 for multi-dentate species, got {self.denticity}"
            )
        if len(self.foot_species) != self.denticity:
            raise ValueError(
                f"foot_species length ({len(self.foot_species)}) must equal "
                f"denticity ({self.denticity})"
            )
        if self.connectivity is not None:
            for foot_a, foot_b, shell in self.connectivity:
                if foot_a < 0 or foot_a >= self.denticity:
                    raise ValueError(
                        f"connectivity foot_a={foot_a} out of range [0, {self.denticity})"
                    )
                if foot_b < 0 or foot_b >= self.denticity:
                    raise ValueError(
                        f"connectivity foot_b={foot_b} out of range [0, {self.denticity})"
                    )
                if shell < 1:
                    raise ValueError(f"connectivity shell must be >= 1, got {shell}")

    @property
    def resolved_connectivity(self) -> tuple[tuple[int, int, int], ...]:
        """Return the connectivity, using default linear chain if None."""
        if self.connectivity is not None:
            return self.connectivity
        # Default: linear chain at shell 1
        return tuple((i, i + 1, 1) for i in range(self.denticity - 1))


def build_multidentate_adsorption_pattern(
    species: MultidentateSpecies,
    vacant_code: int,
) -> ReactionPattern:
    """Build a ReactionPattern for multi-dentate adsorption.

    All foot sites start as vacant and end as the respective foot species
    codes.  Connectivity constraints ensure correct geometric arrangement.

    Parameters
    ----------
    species:
        The multi-dentate species definition.
    vacant_code:
        Species code representing an empty/vacant site.

    Returns
    -------
    A :class:`ReactionPattern` for the adsorption event.
    """
    reactant_nodes = tuple(
        PatternNode(index=i, species=vacant_code, role="reactant") for i in range(species.denticity)
    )
    product_species = species.foot_species
    edges = tuple(
        PatternEdge(node_a=fa, node_b=fb, neighbor_shell=shell)
        for fa, fb, shell in species.resolved_connectivity
    )
    return ReactionPattern(
        reactant_nodes=reactant_nodes,
        product_species=product_species,
        edges=edges,
        label=f"{species.name}_adsorption",
    )


def build_multidentate_desorption_pattern(
    species: MultidentateSpecies,
    vacant_code: int,
) -> ReactionPattern:
    """Build a ReactionPattern for multi-dentate desorption.

    All foot sites start as the respective foot species codes and end as
    vacant.  This is the microscopic reverse of the adsorption pattern.

    Parameters
    ----------
    species:
        The multi-dentate species definition.
    vacant_code:
        Species code representing an empty/vacant site.

    Returns
    -------
    A :class:`ReactionPattern` for the desorption event.
    """
    reactant_nodes = tuple(
        PatternNode(index=i, species=species.foot_species[i], role="reactant")
        for i in range(species.denticity)
    )
    product_species = tuple(vacant_code for _ in range(species.denticity))
    edges = tuple(
        PatternEdge(node_a=fa, node_b=fb, neighbor_shell=shell)
        for fa, fb, shell in species.resolved_connectivity
    )
    return ReactionPattern(
        reactant_nodes=reactant_nodes,
        product_species=product_species,
        edges=edges,
        label=f"{species.name}_desorption",
    )


def build_multidentate_diffusion_pattern(
    species: MultidentateSpecies,
    vacant_code: int,
    hop_foot: int = 0,
) -> ReactionPattern:
    """Build a ReactionPattern for multi-dentate diffusion.

    One foot lifts and reattaches to a new vacant neighbor site.  The
    pattern involves ``denticity + 1`` sites: the current foot sites plus
    one vacant destination.

    Parameters
    ----------
    species:
        The multi-dentate species definition.
    vacant_code:
        Species code representing an empty/vacant site.
    hop_foot:
        Index of the foot that hops (0-based).

    Returns
    -------
    A :class:`ReactionPattern` for the diffusion event.

    Raises
    ------
    ValueError
        If ``hop_foot`` is out of range.
    """
    if hop_foot < 0 or hop_foot >= species.denticity:
        raise ValueError(f"hop_foot={hop_foot} out of range [0, {species.denticity})")

    # Node indices: 0..denticity-1 are the current feet, denticity is the
    # vacant destination for the hopping foot.
    n_dest = species.denticity  # index of destination node

    # Reactant nodes: all current feet + one vacant destination
    nodes: list[PatternNode] = []
    for i in range(species.denticity):
        nodes.append(PatternNode(index=i, species=species.foot_species[i], role="reactant"))
    nodes.append(PatternNode(index=n_dest, species=vacant_code, role="reactant"))

    # Product species: hopping foot becomes vacant, destination gets the
    # hopping foot's species.  Other feet are unchanged.
    products: list[int] = []
    for i in range(species.denticity):
        if i == hop_foot:
            products.append(vacant_code)
        else:
            products.append(species.foot_species[i])
    products.append(species.foot_species[hop_foot])

    # Edges: keep the original connectivity among the feet, plus add
    # connectivity from the destination to the anchored (non-hopping) feet.
    # The destination must be a neighbor of at least one anchored foot to
    # maintain the multi-dentate geometry after the hop.
    edge_list: list[PatternEdge] = []

    # Original connectivity among current feet
    for fa, fb, shell in species.resolved_connectivity:
        edge_list.append(PatternEdge(node_a=fa, node_b=fb, neighbor_shell=shell))

    # Destination connected to the anchored feet that were connected to
    # the hopping foot in the original connectivity.
    connected_anchors: set[int] = set()
    for fa, fb, _shell in species.resolved_connectivity:
        if fa == hop_foot and fb != hop_foot:
            connected_anchors.add(fb)
        elif fb == hop_foot and fa != hop_foot:
            connected_anchors.add(fa)

    # The destination must be neighbor to the same anchored feet that the
    # original hopping foot was connected to (preserving geometry).
    for anchor in sorted(connected_anchors):
        # Find the shell between the hopping foot and the anchor
        for fa, fb, shell in species.resolved_connectivity:
            if (fa == hop_foot and fb == anchor) or (fb == hop_foot and fa == anchor):
                edge_list.append(PatternEdge(node_a=n_dest, node_b=anchor, neighbor_shell=shell))
                break

    edges = tuple(edge_list)
    return ReactionPattern(
        reactant_nodes=tuple(nodes),
        product_species=tuple(products),
        edges=edges,
        label=f"{species.name}_diffusion_foot{hop_foot}",
    )


def register_multidentate_species(
    multidentate_defs: list[MultidentateSpecies],
    species_to_code: dict[str, int],
    vacant_code: int,
) -> list[ReactionPattern]:
    """Generate ReactionPattern objects for all multi-dentate species.

    Produces adsorption, desorption, and diffusion patterns for each
    multi-dentate species definition.

    Parameters
    ----------
    multidentate_defs:
        List of multi-dentate species definitions.
    species_to_code:
        Mapping from species token to integer code.
    vacant_code:
        Species code for the empty/vacant site.

    Returns
    -------
    A list of :class:`ReactionPattern` objects (adsorption, desorption,
    and diffusion for each species).
    """
    patterns: list[ReactionPattern] = []
    for md_species in multidentate_defs:
        # Adsorption pattern
        patterns.append(build_multidentate_adsorption_pattern(md_species, vacant_code))
        # Desorption pattern
        patterns.append(build_multidentate_desorption_pattern(md_species, vacant_code))
        # Diffusion patterns (one per foot)
        for foot_idx in range(md_species.denticity):
            patterns.append(
                build_multidentate_diffusion_pattern(md_species, vacant_code, hop_foot=foot_idx)
            )
    return patterns
