#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Canonical chemistry-layer schema definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_integer,
    ensure_known_refs,
    ensure_non_empty_name,
    ensure_positive,
    ensure_unique_names,
)


class SpeciesPhase(str, Enum):
    """Canonical species phase identifiers."""

    GAS = "gas"
    SURFACE = "surface"
    SITE = "site"
    ELECTROLYTE = "electrolyte"
    BULK = "bulk"


@dataclass(frozen=True, slots=True)
class SiteDef:
    """Named site family referenced by surface species and lattice models."""

    name: str
    site_density_mol_m2: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("site", self.name))
        if self.site_density_mol_m2 is not None:
            density = ensure_positive(
                self.site_density_mol_m2,
                field_name=f"site_density_mol_m2 for site {self.name!r}",
            )
            object.__setattr__(self, "site_density_mol_m2", density)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name=f"site metadata for {self.name!r}"),
        )


@dataclass(frozen=True, slots=True)
class SpeciesDef:
    """Canonical species identity independent of any solver runtime."""

    name: str
    phase: SpeciesPhase
    site: str | None = None
    charge: int = 0
    metadata: dict[str, object] = field(default_factory=dict)
    formula: str | None = None
    site_occupancy: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("species", self.name))
        if self.site is not None:
            object.__setattr__(self, "site", ensure_non_empty_name("species site", self.site))
        object.__setattr__(self, "charge", int(self.charge))
        if self.formula is not None:
            object.__setattr__(
                self,
                "formula",
                ensure_non_empty_name(f"formula for species {self.name!r}", self.formula),
            )
        occupancy = ensure_integer(
            self.site_occupancy,
            field_name=f"site_occupancy for species {self.name!r}",
        )
        if occupancy < 1:
            raise SchemaValidationError(f"site_occupancy for species {self.name!r} must be >= 1")
        object.__setattr__(self, "site_occupancy", occupancy)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name=f"species metadata for {self.name!r}"),
        )


@dataclass(frozen=True, slots=True)
class StoichTerm:
    """Single stoichiometric term in a canonical reaction definition."""

    species: str
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "species", ensure_non_empty_name("stoichiometric species", self.species)
        )
        coefficient = ensure_positive(
            self.coefficient,
            field_name=f"coefficient for species {self.species!r}",
        )
        rounded = int(round(float(coefficient)))
        if abs(float(coefficient) - float(rounded)) > 1.0e-8:
            raise SchemaValidationError(
                f"coefficient for species {self.species!r} must be an integer-valued positive number"
            )
        object.__setattr__(self, "coefficient", coefficient)


_VALID_EVENT_TYPES = frozenset({"reaction", "hop_diffusion", "exchange_diffusion"})


@dataclass(frozen=True, slots=True)
class ReactionPatternNodeDef:
    """Schema-level node definition for a multi-site reaction pattern.

    Parameters
    ----------
    index:
        Position of this node within the pattern (0-based).
    species:
        Species name at this site (references ``SpeciesDef.name``).
    site_type:
        Optional site-type constraint label.
    role:
        ``"reactant"`` (default) or ``"bystander"``.
    """

    index: int
    species: str
    site_type: str | None = None
    role: str = "reactant"

    def __post_init__(self) -> None:
        if self.index < 0:
            raise SchemaValidationError(f"pattern node index must be >= 0, got {self.index}")
        if self.role not in {"reactant", "bystander"}:
            raise SchemaValidationError(
                f"pattern node role must be 'reactant' or 'bystander', got {self.role!r}"
            )


@dataclass(frozen=True, slots=True)
class ReactionPatternEdgeDef:
    """Schema-level edge constraint between two pattern nodes.

    Parameters
    ----------
    node_a:
        Index of one endpoint.
    node_b:
        Index of the other endpoint.
    neighbor_shell:
        Required neighbor-shell distance (1 = nearest, 2 = next-nearest).
    """

    node_a: int
    node_b: int
    neighbor_shell: int = 1

    def __post_init__(self) -> None:
        if self.neighbor_shell < 1:
            raise SchemaValidationError(
                f"pattern edge neighbor_shell must be >= 1, got {self.neighbor_shell}"
            )


@dataclass(frozen=True, slots=True)
class ReactionPatternDef:
    """Schema-level definition for a graph-theoretical reaction pattern.

    Used for 3+-site lattice KMC reactions where simple 1-site/2-site
    enumeration is insufficient.

    Parameters
    ----------
    nodes:
        All nodes (reactant and bystander) in the pattern.
    edges:
        Topology constraints between nodes.
    product_species:
        Species names for each reactant-role node after the reaction.
        Length must match the number of reactant-role nodes.
    """

    nodes: tuple[ReactionPatternNodeDef, ...]
    edges: tuple[ReactionPatternEdgeDef, ...]
    product_species: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        edges = tuple(self.edges)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "product_species", tuple(self.product_species))

        reactant_count = sum(1 for n in nodes if n.role == "reactant")
        if self.product_species and len(self.product_species) != reactant_count:
            raise SchemaValidationError(
                f"pattern product_species length ({len(self.product_species)}) must "
                f"match reactant node count ({reactant_count})"
            )

        indices = [n.index for n in nodes]
        if len(set(indices)) != len(indices):
            raise SchemaValidationError("pattern node indices must be unique")


@dataclass(frozen=True, slots=True)
class ReactionDef:
    """Chemistry-only elementary step without kinetics payload."""

    name: str
    reactants: tuple[StoichTerm, ...]
    products: tuple[StoichTerm, ...]
    reversible: bool = False
    site_types: tuple[str, ...] | None = None
    event_type: str | None = None
    pattern: ReactionPatternDef | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("reaction", self.name))
        reactants = tuple(self.reactants)
        products = tuple(self.products)
        if not reactants:
            raise SchemaValidationError(f"reaction {self.name!r} must define at least one reactant")
        if not products:
            raise SchemaValidationError(f"reaction {self.name!r} must define at least one product")
        object.__setattr__(self, "reactants", reactants)
        object.__setattr__(self, "products", products)
        if self.site_types is not None:
            object.__setattr__(
                self,
                "site_types",
                tuple(
                    ensure_non_empty_name("reaction site type", value) for value in self.site_types
                ),
            )
        if self.event_type is not None and self.event_type not in _VALID_EVENT_TYPES:
            raise SchemaValidationError(
                f"reaction {self.name!r} event_type must be one of "
                f"{sorted(_VALID_EVENT_TYPES)} or None; got {self.event_type!r}"
            )
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name=f"reaction metadata for {self.name!r}"),
        )

    @property
    def referenced_species(self) -> tuple[str, ...]:
        names = [term.species for term in self.reactants]
        names.extend(term.species for term in self.products)
        return tuple(dict.fromkeys(names))


@dataclass(frozen=True, slots=True)
class MultidentateSpeciesDef:
    """Schema-level definition for a species that occupies multiple lattice sites.

    Parameters
    ----------
    name:
        Human-readable name for the multi-dentate species (e.g. ``"CO_bridge"``).
    denticity:
        Number of sites occupied (2 for bidentate, 3 for tridentate, etc.).
    foot_labels:
        Species tokens for each foot (e.g. ``("CO_br_L", "CO_br_R")``).
        Length must equal ``denticity``.
    connectivity:
        Topology constraints between feet.  Each element is
        ``(foot_a, foot_b, neighbor_shell)`` where ``foot_a`` and ``foot_b``
        are 0-based foot indices and ``neighbor_shell`` is the required
        shell distance.  If ``None``, defaults to a linear chain at shell 1.
    """

    name: str
    denticity: int
    foot_labels: tuple[str, ...]
    connectivity: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("multidentate species", self.name))
        if self.denticity < 2:
            raise SchemaValidationError(
                f"multidentate species {self.name!r} denticity must be >= 2, got {self.denticity}"
            )
        foot_labels = tuple(self.foot_labels)
        if len(foot_labels) != self.denticity:
            raise SchemaValidationError(
                f"multidentate species {self.name!r} foot_labels length "
                f"({len(foot_labels)}) must equal denticity ({self.denticity})"
            )
        for i, label in enumerate(foot_labels):
            foot_labels = (
                foot_labels[:i]
                + (ensure_non_empty_name(f"foot label {i} of {self.name!r}", label),)
                + foot_labels[i + 1 :]
            )
        object.__setattr__(self, "foot_labels", foot_labels)
        if self.connectivity is not None:
            connectivity = tuple((int(a), int(b), int(s)) for a, b, s in self.connectivity)
            for foot_a, foot_b, shell in connectivity:
                if foot_a < 0 or foot_a >= self.denticity:
                    raise SchemaValidationError(
                        f"multidentate species {self.name!r} connectivity foot_a={foot_a} "
                        f"out of range [0, {self.denticity})"
                    )
                if foot_b < 0 or foot_b >= self.denticity:
                    raise SchemaValidationError(
                        f"multidentate species {self.name!r} connectivity foot_b={foot_b} "
                        f"out of range [0, {self.denticity})"
                    )
                if shell < 1:
                    raise SchemaValidationError(
                        f"multidentate species {self.name!r} connectivity shell must be >= 1, "
                        f"got {shell}"
                    )
            object.__setattr__(self, "connectivity", connectivity)


@dataclass(frozen=True, slots=True)
class MechanismDef:
    """Canonical chemistry bundle shared by MKM and KMC inputs."""

    species: tuple[SpeciesDef, ...]
    reactions: tuple[ReactionDef, ...]
    sites: tuple[SiteDef, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        species = tuple(self.species)
        reactions = tuple(self.reactions)
        sites = tuple(self.sites)
        if not species:
            raise SchemaValidationError("mechanism must define at least one species")
        if not reactions:
            raise SchemaValidationError("mechanism must define at least one reaction")
        species_names = ensure_unique_names("species", (item.name for item in species))
        ensure_unique_names("reaction", (item.name for item in reactions))
        site_names = ensure_unique_names("site", (item.name for item in sites))

        site_name_set = set(site_names)
        for item in species:
            if item.phase in {SpeciesPhase.SITE, SpeciesPhase.SURFACE} and item.site is not None:
                ensure_known_refs("site", (item.site,), site_name_set)

        known_species = set(species_names)
        for reaction in reactions:
            ensure_known_refs(
                "reaction species",
                reaction.referenced_species,
                known_species,
            )

        object.__setattr__(self, "species", species)
        object.__setattr__(self, "reactions", reactions)
        object.__setattr__(self, "sites", sites)
        object.__setattr__(
            self,
            "metadata",
            copy_metadata(self.metadata, field_name="mechanism metadata"),
        )

    @property
    def species_by_name(self) -> dict[str, SpeciesDef]:
        return {item.name: item for item in self.species}

    @property
    def reactions_by_name(self) -> dict[str, ReactionDef]:
        return {item.name: item for item in self.reactions}

    @property
    def sites_by_name(self) -> dict[str, SiteDef]:
        return {item.name: item for item in self.sites}
