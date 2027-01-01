#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Unified rate-family dispatch for the core kinetic kernels.

This module assembles the core rate families into a compiled, per-reaction
rate function consumed by the canonical pipeline:

- ``arrhenius`` — plain Arrhenius (default; behavior identical to the legacy
  path, and the only family when no configuration is supplied).
- ``coverage_dependent`` — coverage-dependent ``a/E/m`` rate
  (:func:`hetkin.core.barriers.coverage_dependent_rate_constants`).
- ``blowers_masel`` — Blowers-Masel enthalpy-scaled barriers
  (:func:`hetkin.core.barriers.blowers_masel_rate_constants`).
- ``hertz_knudsen_desorption`` — statistically consistent desorption
  pre-factor from gas kinetic theory
  (:func:`hetkin.core.sticking.hertz_knudsen_desorption_prefactor`).
- ``motz_wise`` — coverage-corrected sticking
  (:func:`hetkin.core.sticking.motz_wise_correction`), applied on top of any
  family.
- explicit forward kinetic orders (Cantera ``Reaction.orders``; schema
  field ``ReactionKinetics.forward_orders``) — the forward activity product
  ``prod_i a_i**order_i`` is expressed as the legacy stoichiometric product
  times a correction ``prod_i a_i**(order_i - nu_react_i)`` packed into the
  carrier's ``orders_delta`` matrix, so the Cantera forward rate law is
  reproduced exactly.  Reverse rates stay product-stoichiometric, matching
  Cantera's own reverse definition (``k_r = k_f / K_eq`` with mass-action
  product powers); orders overrides are therefore only compiled for
  irreversible reactions, and only on site/surface species.

The compile stage (:mod:`hetkin.compile.compiler`) packs per-reaction schema
kinetics into a :class:`CompiledRateFamilies` carrier (all arrays padded, so
family selection is pure vectorized ``where`` — ``jit``/``vmap`` safe and
differentiable).  The carrier rides the existing
``ThermoKineticParameters.coverage_interaction_model`` slot so it flows
through the runtime without new parameter fields; the runtime rate path
(:mod:`hetkin.core.thermo`) multiplies the Arrhenius constants by
:func:`coverage_rate_multiplier`.

Detailed balance: the runtime reverse constants reuse the forward rate
constants (including all coverage factors), so ``k_f / k_r = exp(-dG/RT)``
holds exactly whenever the compiled barriers satisfy
``E_f - E_r = dG`` (Blowers-Masel and coverage-shifted barriers do by
construction; see ``tests/test_core/test_rate_families.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.species import SpeciesRole
from hetkin.core.units import K_B_EV

from .barriers import blowers_masel_rate_constants, coverage_dependent_rate_constants
from .sticking import (
    hertz_knudsen_desorption_prefactor_decomposition,
    motz_wise_correction,
)
from .types import ReactionNetwork, ThermoKineticParameters

if TYPE_CHECKING:
    from hetkin.schema.thermo import ReactionKinetics

__all__ = [
    "BARRIER_FLOOR_POLICIES",
    "CompiledRateFamilies",
    "RATE_FAMILY_NAMES",
    "barrier_floor_policy_id",
    "barrier_floor_policy_ids",
    "compile_rate_families",
    "coverage_rate_multiplier",
    "rate_family_forward_constants",
    "rate_family_id",
    "rate_family_name",
    "rate_family_reverse_constants",
    "SUPPORTED_RATE_FAMILIES",
]

#: Canonical rate-family names, in dispatch-id order.  The id of a name is its
#: index here; ids are stable within a process and are what
#: :class:`CompiledRateFamilies` stores.
SUPPORTED_RATE_FAMILIES: tuple[str, ...] = (
    "arrhenius",
    "coverage_dependent",
    "blowers_masel",
    "hertz_knudsen_desorption",
)

RATE_FAMILY_NAMES: tuple[str, ...] = SUPPORTED_RATE_FAMILIES

#: ``ln(max float64)`` -- cap for exponentials inside traced kernels so the
#: pow-safe double-where branches never produce ``inf`` before meeting their
#: finite multiplicative partners.
_LOG_FLOAT64_MAX: float = math.log(1.7976931348623157e308)

#: Endergonic barrier-floor policy names, in dispatch-id order (see
#: :attr:`CompiledRateFamilies.barrier_floor_policy_ids`).  ``auto`` is the
#: framework default (irreversible steps evaluated as written; reversible
#: steps with a detailed-balance-closed reverse on the smooth thermodynamic
#: pair, reversible steps with explicit reverse kinetics kept as written);
#: ``legacy`` is the pre-review hard ``max(0, Ea, dG)`` floor, kept for
#: backward compatibility only.
BARRIER_FLOOR_POLICIES: tuple[str, ...] = ("auto", "none", "smooth_thermo", "legacy")


def barrier_floor_policy_id(name: str) -> int:
    """Return the dispatch id for a barrier-floor policy name."""
    try:
        return BARRIER_FLOOR_POLICIES.index(name)
    except ValueError:
        raise ValueError(
            f"unsupported barrier-floor policy {name!r}; expected one of "
            f"{BARRIER_FLOOR_POLICIES}"
        ) from None


def rate_family_id(name: str) -> int:
    """Return the dispatch id for a rate-family name."""
    try:
        return SUPPORTED_RATE_FAMILIES.index(name)
    except ValueError:
        raise ValueError(
            f"unsupported rate family {name!r}; expected one of {SUPPORTED_RATE_FAMILIES}"
        ) from None


def rate_family_name(family_id: int) -> str:
    """Return the rate-family name for a dispatch id."""
    if not 0 <= int(family_id) < len(SUPPORTED_RATE_FAMILIES):
        raise ValueError(f"rate family id {family_id!r} out of range")
    return SUPPORTED_RATE_FAMILIES[int(family_id)]


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class CompiledRateFamilies:
    """Packed per-reaction rate-family configuration (the compiled rate function).

    Every array is padded to the full reaction/species dimensions, so the
    runtime selection of which family a reaction belongs to is a vectorized
    ``where`` over :attr:`family_ids` with no Python control flow.

    Attributes
    ----------
    family_ids : jax.Array
        Shape ``(n_reactions,)`` int32 dispatch ids (see
        :data:`SUPPORTED_RATE_FAMILIES`).
    coverage_alpha : jax.Array
        Shape ``(n_reactions, n_species)`` log-10 coverage coefficients
        ``a_k``; zero for species not configured.
    coverage_exponent : jax.Array
        Shape ``(n_reactions, n_species)`` coverage exponents ``m_k``; zero
        for species not configured.
    motz_wise_mask : jax.Array
        Shape ``(n_reactions,)`` float, 1 for sticking steps with the
        coverage-dependent Motz-Wise correction.
    motz_wise_theta_index : jax.Array
        Shape ``(n_reactions,)`` int32; species index whose coverage enters
        the Motz-Wise factor (``-1`` falls back to the total surface
        coverage).
    surface_species_mask : jax.Array
        Shape ``(n_species,)`` float, 1 for ``SURFACE``-role species; the
        coverage factors are only ever evaluated against surface coverages.
    orders_delta : jax.Array
        Shape ``(n_reactions, n_species)`` float; forward kinetic-order
        exponents *relative to the reactant stoichiometry* (Cantera
        ``Reaction.orders`` overrides).  The runtime forward rate multiplier
        includes ``prod_i a_i**orders_delta_ji``, so a zero-padded row is
        exactly the legacy mass-action behaviour.  Only site/surface species
        carry non-zero deltas (gas-phase orders are rejected at compile
        time), and non-zero deltas only occur on irreversible reactions
        (Cantera's reverse rate law stays product-stoichiometric).
    orders_species_mask : jax.Array
        Shape ``(n_species,)`` float, 1 for ``SITE``- and ``SURFACE``-role
        species; the orders factor is only ever evaluated against the
        surface/site coverage vector (vacant-site coverage included).
    barrier_floor_policy_ids : jax.Array
        Shape ``(n_reactions,)`` int32 dispatch ids for the endergonic
        barrier-floor policy (0 = ``auto`` default semantics, 1 = ``none``
        explicit kinetic, 2 = ``smooth_thermo``, 3 = ``legacy`` hard floor).
        Only reactions with an *explicit* non-``auto`` policy are packed
        here; rows left at ``auto`` are resolved at runtime directly from
        the network reversibility mask (irreversible -> ``none``,
        reversible -> ``smooth_thermo``), so the array is all-zero for
        purely default models.
    """

    family_ids: jax.Array  # (n_reactions,) int32
    coverage_alpha: jax.Array  # (n_reactions, n_species)
    coverage_exponent: jax.Array  # (n_reactions, n_species)
    motz_wise_mask: jax.Array  # (n_reactions,) float
    motz_wise_theta_index: jax.Array  # (n_reactions,) int32
    surface_species_mask: jax.Array  # (n_species,) float
    orders_delta: jax.Array  # (n_reactions, n_species)
    orders_species_mask: jax.Array  # (n_species,) float
    barrier_floor_policy_ids: jax.Array  # (n_reactions,) int32

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_ids", jnp.asarray(self.family_ids, dtype=jnp.int32))
        object.__setattr__(self, "coverage_alpha", jnp.asarray(self.coverage_alpha, dtype=float))
        object.__setattr__(
            self, "coverage_exponent", jnp.asarray(self.coverage_exponent, dtype=float)
        )
        object.__setattr__(self, "motz_wise_mask", jnp.asarray(self.motz_wise_mask, dtype=float))
        object.__setattr__(
            self,
            "motz_wise_theta_index",
            jnp.asarray(self.motz_wise_theta_index, dtype=jnp.int32),
        )
        object.__setattr__(
            self,
            "surface_species_mask",
            jnp.asarray(self.surface_species_mask, dtype=float),
        )
        object.__setattr__(self, "orders_delta", jnp.asarray(self.orders_delta, dtype=float))
        object.__setattr__(
            self, "orders_species_mask", jnp.asarray(self.orders_species_mask, dtype=float)
        )
        object.__setattr__(
            self,
            "barrier_floor_policy_ids",
            jnp.asarray(self.barrier_floor_policy_ids, dtype=jnp.int32),
        )

    def __eq__(self, other: object) -> bool:
        """Array-safe equality (jax compares aux metadata on jit cache hits)."""
        if not isinstance(other, CompiledRateFamilies):
            return NotImplemented
        mine = np.asarray(self.family_ids), np.asarray(self.orders_delta)
        theirs = np.asarray(other.family_ids), np.asarray(other.orders_delta)
        if not all(np.array_equal(a, b) for a, b in zip(mine, theirs, strict=True)):
            return False
        return all(
            np.array_equal(np.asarray(a), np.asarray(b))
            for a, b in zip(self.tree_flatten()[0], other.tree_flatten()[0], strict=False)
        )

    def __hash__(self) -> int:
        import hashlib

        digest = hashlib.sha1()
        for child in self.tree_flatten()[0]:
            array = np.ascontiguousarray(np.asarray(child))
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
        return int.from_bytes(digest.digest()[:8], "little")

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        children = (
            self.family_ids,
            self.coverage_alpha,
            self.coverage_exponent,
            self.motz_wise_mask,
            self.motz_wise_theta_index,
            self.surface_species_mask,
            self.orders_delta,
            self.orders_species_mask,
            self.barrier_floor_policy_ids,
        )
        return children, None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: tuple[jax.Array, ...],
    ) -> CompiledRateFamilies:
        (
            family_ids,
            coverage_alpha,
            coverage_exponent,
            motz_wise_mask,
            motz_wise_theta_index,
            surface_species_mask,
            orders_delta,
            orders_species_mask,
            barrier_floor_policy_ids,
        ) = children
        return cls(
            family_ids=family_ids,
            coverage_alpha=coverage_alpha,
            coverage_exponent=coverage_exponent,
            motz_wise_mask=motz_wise_mask,
            motz_wise_theta_index=motz_wise_theta_index,
            surface_species_mask=surface_species_mask,
            orders_delta=orders_delta,
            orders_species_mask=orders_species_mask,
            barrier_floor_policy_ids=barrier_floor_policy_ids,
        )


def _kinetics_field(kinetics: ReactionKinetics, name: str, default: object) -> object:
    """Structural access to optional schema kinetics fields (no hard import)."""
    if kinetics is None:
        return default
    return getattr(kinetics, name, default)


def _coverage_mapping(kinetics: ReactionKinetics, name: str) -> Mapping[str, float]:
    """Read a per-species coverage dict from schema kinetics (typed access)."""
    return cast(Mapping[str, float], _kinetics_field(kinetics, name, {}))


def _packed_array(value: jax.Array | None) -> jax.Array:
    """Materialize a ``ThermoKineticParameters`` array (None only pre-init)."""
    if value is None:
        raise ValueError("rate-family parameter array must be materialized")
    return value


def _surface_species_index(network: ReactionNetwork, species_name: str) -> int:
    """Index of a named surface species, or -1 when not surface/concrete."""
    if species_name not in network.species_names:
        return -1
    index = network.species_names.index(species_name)
    if network.species_roles[index] is not SpeciesRole.SURFACE:
        return -1
    return index


def _compile_motz_wise_theta_index(
    network: ReactionNetwork,
    kinetics: ReactionKinetics | None,
    reaction_index: int,
) -> int:
    """Species index for the Motz-Wise coverage, or -1 for total coverage.

    Prefers the single ``SURFACE``-role product of the reaction (the
    adsorbate being populated); falls back to ``-1`` (total surface
    coverage) when no surface product exists.
    """
    product_species = [
        idx
        for idx in range(network.n_species)
        if float(network.product_matrix[idx, reaction_index]) > 0.0
        and network.species_roles[idx] is SpeciesRole.SURFACE
    ]
    if len(product_species) == 1:
        return product_species[0]
    return -1


def _compile_forward_orders(
    network: ReactionNetwork,
    kinetics: ReactionKinetics,
    label: str,
    reaction_index: int,
) -> list[tuple[int, float]]:
    """Validate and pack explicit forward kinetic orders (Cantera ``orders``).

    Returns ``(species_index, delta)`` pairs where ``delta`` is the forward
    kinetic order *minus* the reactant stoichiometric coefficient, so the
    runtime multiplier ``prod_i a_i**delta_i`` corrects the mass-action
    activity product to the exact Cantera forward rate law.  Species whose
    order equals the stoichiometric coefficient contribute no entry.

    Validation rules (compile-time, matching the runtime's contract):

    - the species must exist in the mechanism;
    - only ``SITE``/``SURFACE`` species are supported (the meanfield runtime
      evaluates the orders factor from the surface/site coverage vector;
      gas-phase orders cannot be expressed there);
    - a non-zero net order override is only allowed on irreversible
      reactions, because Cantera's reverse rate of progress stays
      product-stoichiometric while the runtime coverage multiplier is shared
      by both directions (detailed balance is preserved exactly, but a
      reversible reaction with custom orders would silently deviate from
      Cantera's reverse law).
    """
    orders = _coverage_mapping(kinetics, "forward_orders")
    if not orders:
        return []
    packed: list[tuple[int, float]] = []
    has_override = False
    for species_name, order_value in orders.items():
        if species_name not in network.species_names:
            raise ValueError(
                f"reaction {label!r} forward_orders references unknown species " f"{species_name!r}"
            )
        species_index = network.species_names.index(species_name)
        role = network.species_roles[species_index]
        if role not in (SpeciesRole.SITE, SpeciesRole.SURFACE):
            raise ValueError(
                f"reaction {label!r} forward_orders entry {species_name!r} is not a "
                "site/surface species; the meanfield runtime only supports kinetic "
                "orders on site/surface species"
            )
        stoichiometry = float(network.reactant_matrix[species_index, reaction_index])
        delta = float(order_value) - stoichiometry
        if abs(delta) > 1.0e-12:
            has_override = True
        if abs(delta) <= 1.0e-12:
            continue
        packed.append((species_index, delta))
    reversible_mask = cast(jax.Array, network.reversible_mask)
    if has_override and float(reversible_mask[reaction_index]) != 0.0:
        raise ValueError(
            f"reaction {label!r} combines explicit forward_orders with "
            "reversible=True; Cantera's reverse rate law stays product-stoichiometric, "
            "and the meanfield runtime (which keeps detailed balance by construction) "
            "cannot express that. Declare the reaction irreversible, or drop the "
            "redundant orders override."
        )
    return packed


def compile_rate_families(
    network: ReactionNetwork,
    kinetics_by_reaction: Mapping[str, ReactionKinetics],
    *,
    site_density_mol_m2: float = 2.49e-5,
) -> CompiledRateFamilies | None:
    """Compile per-reaction schema kinetics into the packed rate-family carrier.

    This is the compile-stage entry that turns the new rate-family schema
    fields (:class:`hetkin.schema.thermo.ReactionKinetics`) into the
    executable form consumed by :func:`coverage_rate_multiplier` and
    :func:`rate_family_forward_constants`.  Returns ``None`` when every
    reaction stays in the default ``arrhenius`` family *and* no reaction
    declares explicit forward kinetic orders (the legacy path is then
    bit-for-bit unchanged).

    Reactions with ``forward_orders`` (Cantera ``Reaction.orders``) pack the
    stoichiometry-relative exponents into ``orders_delta``; see
    :func:`_compile_forward_orders` for the validation rules.

    The ``coverage_dependent`` family additionally needs its coverage-energy
    row ``E_k`` in the barrier-shift matrix; that packing is done by the
    caller (:mod:`hetkin.compile.compiler`) because the matrix lives in
    ``ThermoKineticParameters``.  The ``blowers_masel`` and
    ``hertz_knudsen_desorption`` families pack into existing parameter
    fields (intrinsic/bond barrier arrays; prefactor + temperature
    exponent), also handled by the compiler with helpers here.

    Parameters
    ----------
    network : ReactionNetwork
        Compiled reaction network (provides species roles and stoichiometry).
    kinetics_by_reaction : Mapping[str, ReactionKinetics]
        Reaction-name -> schema kinetics.
    site_density_mol_m2 : float
        Site density used for the Hertz-Knudsen desorption pre-factor.

    Returns
    -------
    CompiledRateFamilies | None
        The packed carrier, or ``None`` when no reaction uses a non-default
        family.
    """
    n_reactions = network.n_reactions
    n_species = network.n_species
    family_ids = jnp.zeros((n_reactions,), dtype=jnp.int32)
    coverage_alpha = jnp.zeros((n_reactions, n_species), dtype=float)
    coverage_exponent = jnp.zeros((n_reactions, n_species), dtype=float)
    motz_wise_mask = jnp.zeros((n_reactions,), dtype=float)
    motz_wise_theta_index = jnp.full((n_reactions,), -1, dtype=jnp.int32)
    surface_species_mask = jnp.asarray(
        [role is SpeciesRole.SURFACE for role in network.species_roles], dtype=float
    )
    orders_delta = jnp.zeros((n_reactions, n_species), dtype=float)
    orders_species_mask = jnp.asarray(
        [role in (SpeciesRole.SITE, SpeciesRole.SURFACE) for role in network.species_roles],
        dtype=float,
    )
    barrier_floor_policy_ids = jnp.zeros((n_reactions,), dtype=jnp.int32)

    has_family = False
    for reaction_index, label in enumerate(network.reaction_labels):
        kinetics = kinetics_by_reaction.get(label)
        if kinetics is None:
            continue
        family = str(_kinetics_field(kinetics, "rate_family", "arrhenius")).strip().lower()
        if family not in SUPPORTED_RATE_FAMILIES:
            raise ValueError(
                f"reaction {label!r} requests unsupported rate family {family!r}; "
                f"expected one of {SUPPORTED_RATE_FAMILIES}"
            )
        policy = str(_kinetics_field(kinetics, "barrier_floor_policy", "auto")).strip().lower()
        if policy not in BARRIER_FLOOR_POLICIES:
            raise ValueError(
                f"reaction {label!r} requests unsupported barrier-floor policy {policy!r}; "
                f"expected one of {BARRIER_FLOOR_POLICIES}"
            )
        if policy != "auto":
            has_family = True
            barrier_floor_policy_ids = barrier_floor_policy_ids.at[reaction_index].set(
                barrier_floor_policy_id(policy)
            )
        if family == "arrhenius":
            for species_index, delta in _compile_forward_orders(
                network, kinetics, label, reaction_index
            ):
                orders_delta = orders_delta.at[reaction_index, species_index].set(delta)
                has_family = True
            continue
        has_family = True
        family_ids = family_ids.at[reaction_index].set(rate_family_id(family))

        if family == "coverage_dependent":
            alpha = _coverage_mapping(kinetics, "coverage_alpha")
            exponent = _coverage_mapping(kinetics, "coverage_exponent")
            for species_name, alpha_value in alpha.items():
                species_index = _surface_species_index(network, species_name)
                if species_index >= 0:
                    coverage_alpha = coverage_alpha.at[reaction_index, species_index].set(
                        float(alpha_value)
                    )
            for species_name, exponent_value in exponent.items():
                species_index = _surface_species_index(network, species_name)
                if species_index >= 0:
                    coverage_exponent = coverage_exponent.at[reaction_index, species_index].set(
                        float(exponent_value)
                    )

        if bool(_kinetics_field(kinetics, "motz_wise", False)):
            motz_wise_mask = motz_wise_mask.at[reaction_index].set(1.0)
            motz_wise_theta_index = motz_wise_theta_index.at[reaction_index].set(
                _compile_motz_wise_theta_index(network, kinetics, reaction_index)
            )

        for species_index, delta in _compile_forward_orders(
            network, kinetics, label, reaction_index
        ):
            orders_delta = orders_delta.at[reaction_index, species_index].set(delta)

    if not has_family:
        return None
    return CompiledRateFamilies(
        family_ids=family_ids,
        coverage_alpha=coverage_alpha,
        coverage_exponent=coverage_exponent,
        motz_wise_mask=motz_wise_mask,
        motz_wise_theta_index=motz_wise_theta_index,
        surface_species_mask=surface_species_mask,
        orders_delta=orders_delta,
        orders_species_mask=orders_species_mask,
        barrier_floor_policy_ids=barrier_floor_policy_ids,
    )


def _extract_families(
    parameters: ThermoKineticParameters,
) -> CompiledRateFamilies | None:
    """Extract the rate-family carrier from the parameter object.

    The carrier rides the existing ``coverage_interaction_model`` slot (an
    aux pytree field) so it survives ``jit``/``vmap`` and parameter copies
    without new parameter fields.  Any other model type in that slot is left
    to the lateral-shift dispatch.
    """
    model = parameters.coverage_interaction_model
    if isinstance(model, CompiledRateFamilies):
        return model
    return None


def barrier_floor_policy_ids(
    parameters: ThermoKineticParameters,
) -> jax.Array | None:
    """Per-reaction barrier-floor policy ids, or ``None`` without a carrier.

    Shape ``(n_reactions,)`` int32 with ids from
    :data:`BARRIER_FLOOR_POLICIES` (0 = ``auto`` default semantics, 1 =
    ``none`` explicit kinetic, 2 = ``smooth_thermo``, 3 = ``legacy`` hard
    floor).  Returns ``None`` only when no rate-family carrier is attached,
    meaning every reaction takes the ``auto`` semantics; callers then apply
    the ``auto`` resolution directly (see
    :func:`hetkin.core.thermo._apply_barrier_floor_policies`).  The returned
    ids are compared with :func:`jnp.where` by the caller -- never with a
    host-side ``bool()`` -- so this helper stays jit-trace-safe.
    """
    families = _extract_families(parameters)
    if families is None:
        return None
    return families.barrier_floor_policy_ids


def coverage_rate_multiplier(
    parameters: ThermoKineticParameters,
    coverages: jax.Array,
) -> jax.Array:
    """Multiplicative coverage factors on top of the Arrhenius rate constants.

    Returns ``ones(n_reactions)`` when no rate-family carrier is configured,
    and otherwise the product of

    - the coverage factors ``10^(a_k * theta_k) * theta_k^(m_k)`` over
      surface species (only for reactions in the ``coverage_dependent``
      family; zero-padded rows contribute exactly 1),
    - the forward kinetic-order correction ``prod_i a_i**orders_delta_i``
      (Cantera ``Reaction.orders`` overrides; zero-padded rows are exactly
      1, so the legacy mass-action law is untouched), and
    - the Motz-Wise correction ``1 / (1 - 0.5 * theta)`` for marked
      reactions.

    ``0.0 ** 0.0 == 1.0`` by NumPy semantics, so zero coverage is well
    defined.

    The kernel is applied identically to the forward and reverse rate
    constants, which keeps ``k_f / k_r`` a pure barrier ratio (detailed
    balance preserved).  The orders correction is only packed for
    irreversible reactions (compile-time check), where the reverse constants
    are masked to zero, so applying it symmetrically is a no-op there and
    the forward law matches Cantera exactly.

    Parameters
    ----------
    parameters : ThermoKineticParameters
        Compiled parameters (carrier optionally attached).
    coverages : jax.Array
        Full species-aligned coverages, shape ``(n_species,)``.

    Returns
    -------
    jax.Array
        Per-reaction multiplicative factor, shape ``(n_reactions,)``.
    """
    families = _extract_families(parameters)
    n_reactions = int(parameters.prefactor_log.shape[0])
    if families is None:
        return jnp.ones((n_reactions,), dtype=float)

    theta = coverages * families.surface_species_mask
    theta_broadcast = theta[None, :]
    # ``theta^m`` via the safe exp-log form (NaN-free gradient at zero
    # coverage; see the barriers kernel for the rationale).
    theta_power = jnp.exp(
        families.coverage_exponent * jnp.log(jnp.maximum(theta_broadcast, jnp.finfo(float).tiny))
    )
    cantera_factor = jnp.prod(
        jnp.exp(jnp.log(10.0) * families.coverage_alpha * theta_broadcast) * theta_power,
        axis=-1,
    )
    cantera_mask = jnp.asarray(families.family_ids == rate_family_id("coverage_dependent"), float)
    cantera_factor = jnp.where(cantera_mask == 1.0, cantera_factor, 1.0)

    # Forward kinetic-order correction: prod_i a_i**(order_i - nu_react_i)
    # over site/surface species.  Zero-padded delta rows give exp(0) == 1
    # exactly, so reactions without overrides keep the legacy value.
    # pow_safe double-where: at a_i == 0 (saturated site floor) a negative
    # delta would explode as 1/tiny and then meet the underflowed mass-action
    # term (0 * inf == NaN); since the schema requires order_i >= 0, the
    # combined exponent nu_i + delta_i is >= 0 and the true contribution at
    # a_i == 0 is exactly 0 -- expressed here without any 0*inf product.  The
    # log of the positive-activity branch is additionally capped at the
    # float64 log-max so the exponential can never overflow to inf before it
    # meets the (finite) mass-action product.
    orders_theta = coverages * families.orders_species_mask
    orders_positive = orders_theta[None, :] > 0.0
    orders_ln_a = jnp.log(
        jnp.where(orders_positive, orders_theta[None, :], jnp.ones_like(orders_theta[None, :]))
    )
    # Cap the log-factor below log(max float64) minus the largest Arrhenius
    # prefactor (plus headroom for the T^b and pressure factors), so the
    # downstream product ``k_f * factor`` stays finite even at the saturation
    # floor and the final ``finite * 0`` mass-action term is exactly zero.
    reverse_prefactor_log = cast(jax.Array, parameters.reverse_prefactor_log)
    orders_ln_cap = (
        _LOG_FLOAT64_MAX
        - jnp.max(jnp.maximum(parameters.prefactor_log, reverse_prefactor_log))
        - 60.0
    )
    orders_ln_factor = jnp.minimum(families.orders_delta * orders_ln_a, orders_ln_cap)
    orders_factor = jnp.prod(
        jnp.where(
            orders_positive,
            jnp.exp(orders_ln_factor),
            jnp.where(families.orders_delta > 0.0, 0.0, 1.0),
        ),
        axis=-1,
    )

    theta_index = families.motz_wise_theta_index
    safe_index = jnp.where(theta_index >= 0, theta_index, -1)
    per_species_theta = jnp.where(
        safe_index >= 0,
        jnp.where(
            safe_index < theta.shape[0],
            theta[safe_index],
            0.0,
        ),
        jnp.sum(theta),
    )
    motz_wise_factor = motz_wise_correction(
        jnp.ones((n_reactions,), dtype=float), per_species_theta
    )
    motz_wise_factor = jnp.where(
        families.motz_wise_mask == 1.0,
        motz_wise_factor,
        jnp.ones((n_reactions,), dtype=float),
    )
    return cantera_factor * orders_factor * motz_wise_factor


def _reaction_enthalpies(
    network: ReactionNetwork,
    species_energies: jax.Array,
) -> jax.Array:
    """Forward reaction free energies (product - reactant) from species energies."""
    return network.stoichiometric_matrix.T @ species_energies


def rate_family_forward_constants(
    parameters: ThermoKineticParameters,
    families: CompiledRateFamilies,
    network: ReactionNetwork,
    *,
    temperature: float | jax.Array,
    coverages: jax.Array,
    boltzmann_ev_per_k: float | jax.Array = K_B_EV,
) -> jax.Array:
    """Assemble forward rate constants for every family (compiled rate function).

    Per family id:

    - ``arrhenius``: ``A * T^b * exp(-Ea/RT)`` from the packed parameter
      arrays (identical to the legacy runtime formula).
    - ``coverage_dependent``: full ``a/E/m`` form via
      :func:`hetkin.core.barriers.coverage_dependent_rate_constants` (the
      barrier row ``E_k`` comes from ``parameters.coverage_interactions``).
    - ``blowers_masel``: enthalpy-scaled barriers via
      :func:`hetkin.core.barriers.blowers_masel_rate_constants` with
      ``dH`` from the species energies and the intrinsic/bond barriers from
      the packed parameter fields.
    - ``hertz_knudsen_desorption``: ``A_des * T^3 * exp(-E_des/RT)`` with the
      pre-factor packed at compile time into ``prefactor_log`` and the
      temperature exponent.

    Motz-Wise marked reactions then receive the coverage correction.  This is
    the reference implementation the runtime Arrhenius path is equivalent to;
    tests check both agree.

    Parameters
    ----------
    parameters : ThermoKineticParameters
        Compiled parameters (must carry ``families`` in the carrier slot or
        be matched to it).
    families : CompiledRateFamilies
        The compiled carrier.
    network : ReactionNetwork
        Compiled network.
    temperature : float | jax.Array
        Temperature in kelvin.
    coverages : jax.Array
        Full species-aligned coverages, shape ``(n_species,)``.
    boltzmann_ev_per_k : float | jax.Array
        Boltzmann constant in eV/K.

    Returns
    -------
    jax.Array
        Forward rate constants, shape ``(n_reactions,)``.
    """
    temperature_array = jnp.asarray(temperature, dtype=float)
    safe_temperature = jnp.maximum(temperature_array, jnp.finfo(float).tiny)
    prefactor = jnp.exp(parameters.prefactor_log)
    temperature_exponent = _packed_array(parameters.forward_temperature_exponent)
    base_activation = parameters.base_activation_energy

    arrhenius = (
        prefactor
        * jnp.power(safe_temperature, temperature_exponent)
        * jnp.exp(-base_activation / (boltzmann_ev_per_k * safe_temperature))
    )

    cantera = coverage_dependent_rate_constants(
        prefactor,
        temperature_exponent,
        base_activation,
        parameters.coverage_interactions,
        families.coverage_alpha,
        families.coverage_exponent,
        coverages,
        temperature_array,
        boltzmann_ev_per_k=boltzmann_ev_per_k,
    )

    delta_h = _reaction_enthalpies(network, parameters.species_energies)
    bm_intrinsic = parameters.blowers_masel_intrinsic_barrier
    bm_bond = parameters.blowers_masel_bond_energy
    if bm_intrinsic is None:
        bm_intrinsic = jnp.zeros_like(base_activation)
    bm = blowers_masel_rate_constants(
        prefactor,
        temperature_exponent,
        bm_intrinsic,
        bm_bond,
        delta_h,
        temperature_array,
        boltzmann_ev_per_k=boltzmann_ev_per_k,
    )

    hk = (
        prefactor
        * jnp.power(safe_temperature, temperature_exponent)
        * jnp.exp(-base_activation / (boltzmann_ev_per_k * safe_temperature))
    )

    cantera_id = rate_family_id("coverage_dependent")
    bm_id = rate_family_id("blowers_masel")
    hk_id = rate_family_id("hertz_knudsen_desorption")
    family_ids = families.family_ids
    constants = jnp.where(family_ids == cantera_id, cantera, arrhenius)
    constants = jnp.where(family_ids == bm_id, bm, constants)
    constants = jnp.where(family_ids == hk_id, hk, constants)

    theta = coverages * families.surface_species_mask
    # Forward kinetic-order correction, identical to coverage_rate_multiplier
    # (see there for the pow_safe double-where argument).
    orders_theta = coverages * families.orders_species_mask
    orders_positive = orders_theta[None, :] > 0.0
    orders_ln_a = jnp.log(
        jnp.where(orders_positive, orders_theta[None, :], jnp.ones_like(orders_theta[None, :]))
    )
    # Cap the log-factor below log(max float64) minus the largest Arrhenius
    # prefactor (plus headroom for the T^b and pressure factors), so the
    # downstream product ``k_f * factor`` stays finite even at the saturation
    # floor and the final ``finite * 0`` mass-action term is exactly zero.
    reverse_prefactor_log = cast(jax.Array, parameters.reverse_prefactor_log)
    orders_ln_cap = (
        _LOG_FLOAT64_MAX
        - jnp.max(jnp.maximum(parameters.prefactor_log, reverse_prefactor_log))
        - 60.0
    )
    orders_ln_factor = jnp.minimum(families.orders_delta * orders_ln_a, orders_ln_cap)
    orders_factor = jnp.prod(
        jnp.where(
            orders_positive,
            jnp.exp(orders_ln_factor),
            jnp.where(families.orders_delta > 0.0, 0.0, 1.0),
        ),
        axis=-1,
    )
    constants = constants * orders_factor
    theta_index = families.motz_wise_theta_index
    per_species_theta = jnp.where(
        (theta_index >= 0) & (theta_index < theta.shape[0]),
        theta[jnp.maximum(theta_index, 0)],
        jnp.sum(theta),
    )
    motz_wise_factor = motz_wise_correction(jnp.ones_like(constants), per_species_theta)
    constants = jnp.where(families.motz_wise_mask == 1.0, constants * motz_wise_factor, constants)
    return constants


def rate_family_reverse_constants(
    parameters: ThermoKineticParameters,
    families: CompiledRateFamilies,
    network: ReactionNetwork,
    *,
    temperature: float | jax.Array,
    coverages: jax.Array,
    boltzmann_ev_per_k: float | jax.Array = K_B_EV,
) -> jax.Array:
    """Detailed-balance reverse constants ``k_r = k_f / K_eq``.

    The reverse rate constant is derived from the forward family constants
    and the reaction free energy::

        k_r = k_f * exp(dG / RT)

    so that ``k_f / k_r = exp(-dG/RT) = K_eq`` holds exactly for every
    family (the coverage factors cancel in the ratio).  Reactions with
    explicit reverse barriers are *not* routed through this reference
    function; the runtime reverse path keeps using
    ``reverse_arrhenius_rate_constants`` (barrier-based) with the same
    coverage multiplier applied.

    Parameters
    ----------
    parameters : ThermoKineticParameters
        Compiled parameters.
    families : CompiledRateFamilies
        The compiled carrier.
    network : ReactionNetwork
        Compiled network.
    temperature : float | jax.Array
        Temperature in kelvin.
    coverages : jax.Array
        Full species-aligned coverages, shape ``(n_species,)``.
    boltzmann_ev_per_k : float | jax.Array
        Boltzmann constant in eV/K.

    Returns
    -------
    jax.Array
        Reverse rate constants, shape ``(n_reactions,)``.
    """
    forward = rate_family_forward_constants(
        parameters,
        families,
        network,
        temperature=temperature,
        coverages=coverages,
        boltzmann_ev_per_k=boltzmann_ev_per_k,
    )
    delta_h = _reaction_enthalpies(network, parameters.species_energies)
    safe_temperature = jnp.maximum(jnp.asarray(temperature, dtype=float), jnp.finfo(float).tiny)
    return forward * jnp.exp(delta_h / (boltzmann_ev_per_k * safe_temperature))


def hk_desorption_prefactor_and_exponent(
    *,
    mass_amu: float,
    theta_rot_k: float,
    symmetry_number: float = 1.0,
    site_density_mol_m2: float = 2.49e-5,
) -> tuple[float, float]:
    """Compile-time packing values for the Hertz-Knudsen desorption family.

    Thin wrapper over
    :func:`hetkin.core.sticking.hertz_knudsen_desorption_prefactor_decomposition`
    exposed from the rate-family namespace so the compiler stays agnostic of
    the sticking module.
    """
    return hertz_knudsen_desorption_prefactor_decomposition(
        mass_amu=mass_amu,
        theta_rot_k=theta_rot_k,
        symmetry_number=symmetry_number,
        site_density_mol_m2=site_density_mol_m2,
    )
