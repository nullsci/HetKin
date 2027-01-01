"""Model builders for the analytical / conservation benchmark suite.

These build :class:`~hetkin.meanfield.model.MicrokineticModel` instances
directly (bypassing the schema pipeline) with explicit, known parameters so the
closed-form reference values can be computed from the *same* Arrhenius rate
constants the solver uses. Keeping the reference and the solver on one set of
inputs is what makes these tests a true physics check rather than a smoke test.

The Arrhenius convention (see :mod:`hetkin.core.thermo`) is::

    k_f = prefactor          * exp(-barrier          / (k_B * T))
    k_r = reverse_prefactor  * exp(-reverse_barrier  / (k_B * T))

and the net rate of ``A + * <-> A*`` is ``k_f * p_A * (1 - theta) - k_r * theta``
because the vacant-site activity is ``1 - sum(theta)``.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from hetkin.core import (
    Reaction,
    ReactionEquation,
    ReactionTerm,
    Species,
    SpeciesRole,
    ThermoKineticParameters,
    build_reaction_network,
)
from hetkin.core.units import K_B_EV
from hetkin.meanfield import MicrokineticModel


def _equation(
    label: str,
    reactants: tuple[tuple[str, float], ...],
    products: tuple[tuple[str, float], ...],
    reversible: bool,
) -> ReactionEquation:
    return ReactionEquation(
        label=label,
        reactants=tuple(ReactionTerm(species=s, coefficient=c) for s, c in reactants),
        products=tuple(ReactionTerm(species=s, coefficient=c) for s, c in products),
        reversible=reversible,
    )


def arrhenius(prefactor: float, barrier_ev: float, temperature_k: float) -> float:
    """Forward Arrhenius rate constant in the HetKin convention (eV, K)."""
    return prefactor * math.exp(-barrier_ev / (K_B_EV * temperature_k))


def reverse_arrhenius(
    reverse_prefactor: float, reverse_barrier_ev: float, temperature_k: float
) -> float:
    """Reverse Arrhenius rate constant in the HetKin convention (eV, K)."""
    return reverse_prefactor * math.exp(-reverse_barrier_ev / (K_B_EV * temperature_k))


def build_langmuir_model(
    *,
    prefactor: float,
    barrier_ev: float,
    reverse_prefactor: float,
    reverse_barrier_ev: float,
    temperature_k: float,
    p_a_bar: float,
) -> MicrokineticModel:
    """Single-site Langmuir adsorption ``A + * <-> A*`` with explicit parameters."""
    species = {
        "*": Species(name="*", role=SpeciesRole.SITE),
        "A": Species(name="A", role=SpeciesRole.GAS),
        "A*": Species(name="A*", role=SpeciesRole.SURFACE),
    }
    reactions = [
        Reaction(
            label="A_ads",
            reactants=("A", "*"),
            products=("A*",),
            activation_energy=barrier_ev,
            pre_exponential=prefactor,
            reversible=True,
            reverse_activation_energy=reverse_barrier_ev,
            reverse_pre_exponential=reverse_prefactor,
        ),
    ]
    network = build_reaction_network(
        (_equation("A_ads", (("A", 1.0), ("*", 1.0)), (("A*", 1.0),), True),),
        species_order=("*", "A", "A*"),
    )
    n_species = len(network.species_names)
    n_reactions = len(network.reaction_labels)
    params = ThermoKineticParameters(
        species_energies=jnp.zeros(n_species),
        prefactor_log=jnp.array([math.log(prefactor)]),
        base_activation_energy=jnp.array([barrier_ev]),
        bep_alpha=jnp.zeros(n_reactions),
        coverage_interactions=jnp.zeros((n_reactions, n_species)),
        reverse_prefactor_log=jnp.array([math.log(reverse_prefactor)]),
        reverse_activation_energy=jnp.array([reverse_barrier_ev]),
    )
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        network=network,
        parameters=params,
        temperature=temperature_k,
        pressure_bar=1.0,
        gas_composition={"A": p_a_bar},
    )


def langmuir_equilibrium_coverage(
    *,
    prefactor: float,
    barrier_ev: float,
    reverse_prefactor: float,
    reverse_barrier_ev: float,
    temperature_k: float,
    p_a_bar: float,
) -> float:
    """Closed-form Langmuir isotherm ``theta = K p / (1 + K p)``."""
    k_f = arrhenius(prefactor, barrier_ev, temperature_k)
    k_r = reverse_arrhenius(reverse_prefactor, reverse_barrier_ev, temperature_k)
    return (k_f * p_a_bar) / (k_r + k_f * p_a_bar)


def build_two_adsorbate_competition_model(
    *,
    temperature_k: float,
    p_a_bar: float,
    p_b_bar: float,
) -> MicrokineticModel:
    """Two competing adsorbates ``A + * <-> A*`` and ``B + * <-> B*`` on one site.

    Used for the site-conservation and multi-adsorbate positivity checks. The
    two adsorbates share a single vacant-site pool, so
    ``theta_A* + theta_B* + theta_* = 1`` must hold at every state.
    """
    species = {
        "*": Species(name="*", role=SpeciesRole.SITE),
        "A": Species(name="A", role=SpeciesRole.GAS),
        "B": Species(name="B", role=SpeciesRole.GAS),
        "A*": Species(name="A*", role=SpeciesRole.SURFACE),
        "B*": Species(name="B*", role=SpeciesRole.SURFACE),
    }
    reactions = [
        Reaction(
            label="A_ads",
            reactants=("A", "*"),
            products=("A*",),
            activation_energy=0.0,
            pre_exponential=1.0e12,
            reversible=True,
            reverse_activation_energy=0.8,
            reverse_pre_exponential=1.0e12,
        ),
        Reaction(
            label="B_ads",
            reactants=("B", "*"),
            products=("B*",),
            activation_energy=0.2,
            pre_exponential=1.0e12,
            reversible=True,
            reverse_activation_energy=1.0,
            reverse_pre_exponential=1.0e12,
        ),
    ]
    network = build_reaction_network(
        (
            _equation("A_ads", (("A", 1.0), ("*", 1.0)), (("A*", 1.0),), True),
            _equation("B_ads", (("B", 1.0), ("*", 1.0)), (("B*", 1.0),), True),
        ),
        species_order=("*", "A", "B", "A*", "B*"),
    )
    n_species = len(network.species_names)
    n_reactions = len(network.reaction_labels)
    params = ThermoKineticParameters(
        species_energies=jnp.zeros(n_species),
        prefactor_log=jnp.array([math.log(1.0e12), math.log(1.0e12)]),
        base_activation_energy=jnp.array([0.0, 0.2]),
        bep_alpha=jnp.zeros(n_reactions),
        coverage_interactions=jnp.zeros((n_reactions, n_species)),
        reverse_prefactor_log=jnp.array([math.log(1.0e12), math.log(1.0e12)]),
        reverse_activation_energy=jnp.array([0.8, 1.0]),
    )
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        network=network,
        parameters=params,
        temperature=temperature_k,
        pressure_bar=1.0,
        gas_composition={"A": p_a_bar, "B": p_b_bar},
    )


def build_kmc_adsorption_desorption_model(*, seed: int, lattice_shape: tuple[int, int] = (8, 8)):
    """Small 2D lattice KMC: ``A + * <-> A*`` (adsorption + desorption).

    Used for the seed-consistency / determinism tests. The model is small enough
    to run many trajectories quickly, and the adsorption/desorption balance keeps
    the coverage away from trivial saturation so distinct seeds give distinct
    trajectories.
    """
    from hetkin.core import ElementaryStep
    from hetkin.lattice import ClusterExpansion, EventDrivenKMC, Lattice

    lattice = Lattice(shape=lattice_shape)
    mechanism = [
        ElementaryStep(
            label="A_ads",
            reactants=("A", "*"),
            products=("A*",),
            activation_energy=0.0,
            pre_exponential=1.0e3,
            reversible=False,
        ),
        ElementaryStep(
            label="A_des",
            reactants=("A*",),
            products=("A", "*"),
            activation_energy=0.5,
            pre_exponential=1.0e12,
            reversible=False,
        ),
    ]
    return EventDrivenKMC(
        lattice=lattice,
        mechanism=mechanism,
        cluster_expansion=ClusterExpansion(),
        temperature=500.0,
        pressure_bar=1.0,
        gas_composition={"A": 0.1},
        random_seed=seed,
    )


def build_kmc_noninteracting_adsorption(
    *,
    seed: int,
    lattice_shape: tuple[int, int] = (16, 16),
    k_ads: float = 1.0e4,
    k_des: float = 1.0e3,
    temperature_k: float = 500.0,
    p_a_bar: float = 0.1,
):
    """Non-interacting 2D lattice KMC: ``A + * <-> A*`` (independent sites).

    With no lateral interactions each site is independent, so the KMC ensemble
    mean coverage must converge to the mean-field Langmuir value and the
    ensemble variance to the binomial ``theta (1 - theta) / N``. This is the
    reference for the ``kmc_stats`` statistical validation.
    """
    from hetkin.core import ElementaryStep
    from hetkin.lattice import ClusterExpansion, EventDrivenKMC, Lattice

    lattice = Lattice(shape=lattice_shape)
    mechanism = [
        ElementaryStep(
            label="A_ads",
            reactants=("A", "*"),
            products=("A*",),
            activation_energy=0.0,
            pre_exponential=k_ads,
            reversible=False,
        ),
        ElementaryStep(
            label="A_des",
            reactants=("A*",),
            products=("A", "*"),
            activation_energy=0.0,
            pre_exponential=k_des,
            reversible=False,
        ),
    ]
    return EventDrivenKMC(
        lattice=lattice,
        mechanism=mechanism,
        cluster_expansion=ClusterExpansion(),
        temperature=temperature_k,
        pressure_bar=1.0,
        gas_composition={"A": p_a_bar},
        random_seed=seed,
    )


def langmuir_coverage(k_ads: float, k_des: float, p_a_bar: float) -> float:
    """Mean-field Langmuir steady-state coverage for ``A + * <-> A*``."""
    return (k_ads * p_a_bar) / (k_des + k_ads * p_a_bar)


def build_catalytic_cycle_model(
    *,
    k_ads: float = 1.0e4,
    k_des: float = 1.0e3,
    k_rxn: float = 5.0e3,
    temperature_k: float = 500.0,
    p_a_bar: float = 0.1,
) -> MicrokineticModel:
    """Two-reaction catalytic cycle ``A + * <-> A*`` and ``A* -> B + *``.

    Unlike a single adsorption/desorption pair (whose net rate is zero at steady
    state), this cycle has a non-zero steady-state TOF (the net rate of the
    irreversible ``A* -> B + *`` step) *and* a non-zero ``A*`` coverage, so both
    are informative steady-state observables for parameter recovery.
    """
    from hetkin.core import Reaction, Species, SpeciesRole

    species = {
        "*": Species(name="*", role=SpeciesRole.SITE),
        "A": Species(name="A", role=SpeciesRole.GAS),
        "A*": Species(name="A*", role=SpeciesRole.SURFACE),
        "B": Species(name="B", role=SpeciesRole.GAS),
    }
    reactions = [
        Reaction(
            label="A_ads",
            reactants=("A", "*"),
            products=("A*",),
            activation_energy=0.0,
            pre_exponential=k_ads,
            reversible=True,
            reverse_activation_energy=0.0,
            reverse_pre_exponential=k_des,
        ),
        Reaction(
            label="A_rxn",
            reactants=("A*",),
            products=("B", "*"),
            activation_energy=0.0,
            pre_exponential=k_rxn,
            reversible=False,
        ),
    ]
    network = build_reaction_network(
        (
            _equation("A_ads", (("A", 1.0), ("*", 1.0)), (("A*", 1.0),), True),
            _equation("A_rxn", (("A*", 1.0),), (("B", 1.0), ("*", 1.0)), False),
        ),
        species_order=("*", "A", "A*", "B"),
    )
    n_species = len(network.species_names)
    n_reactions = len(network.reaction_labels)
    params = ThermoKineticParameters(
        species_energies=jnp.zeros(n_species),
        prefactor_log=jnp.array([math.log(k_ads), math.log(k_rxn)]),
        base_activation_energy=jnp.zeros(n_reactions),
        bep_alpha=jnp.zeros(n_reactions),
        coverage_interactions=jnp.zeros((n_reactions, n_species)),
        reverse_prefactor_log=jnp.array([math.log(k_des), math.log(k_rxn)]),
        reverse_activation_energy=jnp.array([0.0, 0.0]),
    )
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        network=network,
        parameters=params,
        temperature=temperature_k,
        pressure_bar=1.0,
        gas_composition={"A": p_a_bar, "B": 0.0},
    )


def build_first_order_catalytic_model(
    *,
    k_eff: float,
    temperature_k: float = 500.0,
    pressure_bar: float = 1.0,
) -> MicrokineticModel:
    """Build a linear-regime catalytic ``A_g -> B_g`` model with known rate ``k_eff * p_A``."""
    species = {
        "*": Species("*", SpeciesRole.SITE),
        "A_g": Species("A_g", SpeciesRole.GAS),
        "B_g": Species("B_g", SpeciesRole.GAS),
        "A*": Species("A*", SpeciesRole.SURFACE),
    }
    reactions = [
        Reaction(
            "R_ads",
            reactants=("A_g", "*"),
            products=("A*",),
            pre_exponential=float(k_eff),
            activation_energy=0.0,
            reversible=False,
        ),
        Reaction(
            "R_des",
            reactants=("A*",),
            products=("B_g", "*"),
            pre_exponential=1.0e7,
            activation_energy=0.0,
            reversible=False,
        ),
    ]
    return MicrokineticModel(
        species=species,
        reactions=reactions,
        temperature=temperature_k,
        pressure_bar=pressure_bar,
        gas_composition={"A_g": 0.5, "B_g": 0.5},
    )
