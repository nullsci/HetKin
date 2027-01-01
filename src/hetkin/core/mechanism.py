#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reaction-domain objects for the rewritten HetKin package.
"""

from collections import Counter
from dataclasses import dataclass

from .electrochem_kinetics import coerce_kinetics_model
from .species import SpeciesRole, infer_species_role


def _tokens_with_role(tokens: tuple[str, ...], role: SpeciesRole) -> tuple[str, ...]:
    return tuple(token for token in tokens if infer_species_role(token) is role)


def _surface_balance(tokens: tuple[str, ...]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in tokens:
        if infer_species_role(token) in {SpeciesRole.SITE, SpeciesRole.SURFACE}:
            counts[token] += 1
    return counts


@dataclass(frozen=True, slots=True)
class Reaction:
    """Elementary reaction with just enough metadata for the new solvers."""

    label: str
    reactants: tuple[str, ...]
    products: tuple[str, ...]
    activation_energy: float
    pre_exponential: float
    rate_mode: str = "arrhenius"
    reversible: bool = True
    electrons_transferred: int = 0
    symmetry_factor: float = 0.5
    reverse_activation_energy: float | None = None
    reverse_pre_exponential: float | None = None
    # Protons consumed per turnover of an electrochemical step. ``None`` means "concerted with
    # the electrons": a step declared with ``electrons_transferred = n`` then acts as a
    # proton-coupled electron transfer and carries ``n`` CHE local-pH terms (``n kT ln10 pH``)
    # in its barrier shift at a fixed potential vs SHE, whether or not H+ or OH- appears in its
    # stoichiometry. A step that transfers electrons without protons must say so explicitly
    # with ``protons_transferred = 0``.
    protons_transferred: int | None = None
    kinetics_model: str = "butler_volmer"
    reorganization_energy_ev: float | None = None
    transition_state_dipole_debye: float = 0.0
    transition_state_polarizability_debye_per_v: float = 0.0
    pzc_v: float = 0.0
    double_layer_thickness_angstrom: float = 1.0

    @property
    def effective_protons_transferred(self) -> int:
        """Protons consumed per turnover: ``protons_transferred``, or ``electrons_transferred`` if unset.

        The default treats every electrochemical step as concerted proton--electron transfer
        (see the note on ``protons_transferred``). It couples the step to the local pH at fixed
        potential vs SHE, which is the thermodynamically consistent choice for a step whose
        turnover produces or consumes one hydroxide per electron in the boundary layer.
        """
        return (
            int(self.electrons_transferred)
            if self.protons_transferred is None
            else int(self.protons_transferred)
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "reactants", tuple(self.reactants))
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(self, "kinetics_model", coerce_kinetics_model(self.kinetics_model))

    @property
    def stoichiometry(self) -> dict[str, int]:
        """Return stoichiometric coefficients excluding empty-site markers."""

        balance: Counter[str] = Counter()
        for token in self.products:
            if token != "*":
                balance[token] += 1
        for token in self.reactants:
            if token != "*":
                balance[token] -= 1
        return dict(balance)

    @property
    def surface_stoichiometry(self) -> dict[str, int]:
        """Return the balance over surface species including vacant sites."""

        return dict(_surface_balance(self.products) - _surface_balance(self.reactants))

    @property
    def gas_reactants(self) -> tuple[str, ...]:
        return _tokens_with_role(self.reactants, SpeciesRole.GAS)

    @property
    def surface_reactants(self) -> tuple[str, ...]:
        return tuple(
            token
            for token in self.reactants
            if infer_species_role(token) in {SpeciesRole.SITE, SpeciesRole.SURFACE}
        )

    @property
    def gas_products(self) -> tuple[str, ...]:
        return _tokens_with_role(self.products, SpeciesRole.GAS)

    @property
    def surface_products(self) -> tuple[str, ...]:
        return tuple(
            token
            for token in self.products
            if infer_species_role(token) in {SpeciesRole.SITE, SpeciesRole.SURFACE}
        )

    @property
    def is_adsorption(self) -> bool:
        return bool(self.gas_reactants) and "*" in self.reactants and bool(self.surface_products)


@dataclass(frozen=True, slots=True)
class ElementaryStep(Reaction):
    """Elementary step for lattice KMC.

    The optional ``site_types`` field constrains which site types (as defined
    in a ``MultiSiteLattice``) each surface participant must occupy.  When
    using a plain ``Lattice`` (single site type) this field is ignored.

    The optional ``reaction_pattern`` field attaches a
    :class:`~hetkin.lattice.pattern_matching.ReactionPattern` for 3+-site
    graph-theoretical event matching.  When provided, the KMC event builder
    uses subgraph isomorphism instead of simple slot enumeration.
    """

    site_types: tuple[str, ...] | None = None
    reaction_pattern: object | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "reactants", tuple(self.reactants))
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(self, "kinetics_model", coerce_kinetics_model(self.kinetics_model))
        if self.site_types is not None:
            object.__setattr__(self, "site_types", tuple(self.site_types))

    @property
    def is_diffusion(self) -> bool:
        """True if this is a hop or exchange diffusion event."""
        return self.is_hop_diffusion or self.is_exchange_diffusion

    @property
    def is_hop_diffusion(self) -> bool:
        """True if this is A* + * -> * + A* (one species hops to an empty site)."""
        sr = self.surface_reactants
        sp = self.surface_products
        if len(sr) != 2 or len(sp) != 2:
            return False
        sr_sites = [t for t in sr if infer_species_role(t) is SpeciesRole.SITE]
        sr_ads = [t for t in sr if infer_species_role(t) is SpeciesRole.SURFACE]
        sp_sites = [t for t in sp if infer_species_role(t) is SpeciesRole.SITE]
        sp_ads = [t for t in sp if infer_species_role(t) is SpeciesRole.SURFACE]
        if len(sr_sites) != 1 or len(sr_ads) != 1:
            return False
        if len(sp_sites) != 1 or len(sp_ads) != 1:
            return False
        return Counter(sr_ads) == Counter(sp_ads) and Counter(sr_sites) == Counter(sp_sites)

    @property
    def is_exchange_diffusion(self) -> bool:
        """True if this is A* + B* -> B* + A* (two adsorbates swap sites)."""
        sr = self.surface_reactants
        sp = self.surface_products
        if len(sr) != 2 or len(sp) != 2:
            return False
        sr_ads = [t for t in sr if infer_species_role(t) is SpeciesRole.SURFACE]
        sp_ads = [t for t in sp if infer_species_role(t) is SpeciesRole.SURFACE]
        if len(sr_ads) != 2 or len(sp_ads) != 2:
            return False
        if sr_ads[0] == sr_ads[1]:
            return False
        return Counter(sr_ads) == Counter(sp_ads)
