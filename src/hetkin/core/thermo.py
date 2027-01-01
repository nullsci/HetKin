#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Pure JAX thermodynamic and kinetic transforms.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast
import warnings

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401
from hetkin.core.species import SpeciesRole

from .blowers_masel import blowers_masel_barrier
from .coverage import (
    SecondOrderCoverageInteraction,
    coverage_lateral_shift,
    species_energy_shift,
)
from .electrochem_kinetics import (
    KINETICS_MODEL_MARCUS,
    KINETICS_MODEL_MHC,
    marcus_activation_energy_ev,
    marcus_hush_chidsey_barrier_ev,
)
from .rates import (
    CompiledRateFamilies,
    barrier_floor_policy_id,
    barrier_floor_policy_ids,
    coverage_rate_multiplier,
)
from .types import ReactionNetwork, ThermoKineticParameters

if TYPE_CHECKING:
    from hetkin.thermo.models import ThermoModel

#: Smoothing temperature ``tau`` (eV) of the thermodynamic-consistent barrier
#: envelope ``tau * logsumexp(0, Ea/tau, dG/tau)`` and of the
#: ``intrinsic_barrier_latent`` softplus (same scale, ``sigma = tau``).
#: ``1 meV`` keeps the envelope within a few ``tau`` of the sharp ``max`` away
#: from the kink, so non-degenerate steps are numerically unchanged.
BARRIER_SMOOTH_TAU_EV: float = 1.0e-3


def _cpu_host_backend_available() -> bool:
    """Return True when JAX has a local CPU backend for debug host callbacks."""
    try:
        from jax.extend import backend as jax_backend

        return "cpu" in jax_backend.backends()
    except (ImportError, RuntimeError, AttributeError):
        try:
            return bool(jax.local_devices(backend="cpu"))
        except (RuntimeError, AttributeError):
            return False


def _safe_debug_callback(callback: object, *args: object) -> None:
    """Dispatch ``jax.debug.callback`` only when a CPU host backend exists."""
    if _cpu_host_backend_available():
        jax.debug.callback(callback, *args)  # type: ignore[arg-type]


def _thermo_array(value: jax.Array | None) -> jax.Array:
    if value is None:
        raise ValueError(
            "ThermoKineticParameters array field must be materialized in __post_init__"
        )
    return cast(jax.Array, value)


def _network_array(value: jax.Array | None) -> jax.Array:
    if value is None:
        raise ValueError("ReactionNetwork array field must be materialized in __post_init__")
    return cast(jax.Array, value)


def _scalar_or_array(value: jax.Array | float | None) -> jax.Array | float:
    if value is None:
        raise ValueError(
            "ThermoKineticParameters scalar field must be materialized in __post_init__"
        )
    return cast(jax.Array | float, value)


def reaction_free_energies(
    network: ReactionNetwork,
    species_energies: jnp.ndarray,
) -> jnp.ndarray:
    """Compute reaction free energies from species-aligned energies."""

    return network.stoichiometric_matrix.T @ species_energies


def effective_reaction_free_energies(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    species_energies: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute reaction free energies including per-reaction electrochemical potential shifts."""

    energies = parameters.species_energies if species_energies is None else species_energies
    delta_g = reaction_free_energies(network, energies)
    if parameters.electrochem_energy_shift is not None:
        delta_g = delta_g + jnp.asarray(parameters.electrochem_energy_shift, dtype=float)
    if parameters.reaction_free_energy_offset_ev is not None:
        delta_g = delta_g + jnp.asarray(parameters.reaction_free_energy_offset_ev, dtype=float)
    return delta_g


def transition_state_energies(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
) -> jnp.ndarray:
    """Evaluate explicit transition-state energies when a scaling matrix is available."""

    transition_state_matrix = _thermo_array(parameters.transition_state_matrix)
    transition_state_offsets = _thermo_array(parameters.transition_state_offsets)
    finite_matrix = jnp.isfinite(transition_state_matrix)
    finite_offsets = jnp.isfinite(transition_state_offsets)
    has_transition_state = finite_offsets | jnp.any(finite_matrix, axis=1)
    safe_matrix = jnp.where(finite_matrix, transition_state_matrix, 0.0)
    safe_offsets = jnp.where(finite_offsets, transition_state_offsets, 0.0)
    electronic_mask = (
        jnp.asarray(parameters.transition_state_electronic_mask, dtype=bool)
        if parameters.transition_state_electronic_mask is not None
        else jnp.zeros((network.n_reactions,), dtype=bool)
    )
    thermo_correction = (
        jnp.asarray(parameters.species_thermo_correction, dtype=float)
        if parameters.species_thermo_correction is not None
        else jnp.zeros_like(parameters.species_energies)
    )
    raw_species_energies = parameters.species_energies - thermo_correction
    ts_species_by_reaction = jnp.where(
        electronic_mask[:, None],
        raw_species_energies[None, :],
        parameters.species_energies[None, :],
    )
    scaled = jnp.sum(safe_matrix * ts_species_by_reaction, axis=1) + safe_offsets
    return jnp.where(has_transition_state, scaled, jnp.nan)


def _transition_state_shift(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    species_shift: jnp.ndarray,
) -> jnp.ndarray:
    """Coverage-interaction shift of explicit transition-state energies.

    CatMAP's ``transition_state_scaling`` cross-interaction mode applies the
    same scaling coefficients to the species interaction shifts, so the
    transition-state energy carries ``sum_j C_ij * shift_j``.  Reactions
    without an explicit TS scaling matrix get no TS shift.
    """
    transition_state_matrix = _thermo_array(parameters.transition_state_matrix)
    finite_matrix = jnp.isfinite(transition_state_matrix)
    safe_matrix = jnp.where(finite_matrix, transition_state_matrix, 0.0)
    return safe_matrix @ species_shift


def _state_energies(
    network: ReactionNetwork,
    species_energies: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    initial = network.reactant_matrix.T @ species_energies
    final = network.product_matrix.T @ species_energies
    return initial, final


def _compute_lateral_shift(
    parameters: ThermoKineticParameters,
    coverages: jnp.ndarray,
) -> jnp.ndarray:
    """Compute lateral shift, dispatching to a coverage interaction model when set.

    The rate-family carrier (:class:`CompiledRateFamilies`) also rides the
    ``coverage_interaction_model`` slot, but it is not a lateral-shift model:
    for it the barrier shift falls back to the packed matrix product
    ``coverage_interactions @ coverages`` (which the compile stage fills with
    the Cantera ``E_k`` rows).
    """
    if parameters.coverage_interaction_model is not None and not isinstance(
        parameters.coverage_interaction_model, CompiledRateFamilies
    ):
        return coverage_lateral_shift(parameters.coverage_interaction_model, coverages)
    return parameters.coverage_interactions @ coverages


def _adsorbate_mask(network: ReactionNetwork) -> jnp.ndarray:
    """Boolean-valued float mask over species with the ``SURFACE`` role."""
    return jnp.asarray([role is SpeciesRole.SURFACE for role in network.species_roles], dtype=float)


def _compute_species_energy_shift(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    coverages: jnp.ndarray,
) -> jnp.ndarray:
    """Coverage-dependent adsorbate energy shift.

    Applies CatMAP-style first- and/or second-order coverage interactions to
    the binding energies of adsorbate (``SURFACE``-role) species only.  Gas,
    site and other non-adsorbate species are unaffected (zero shift), so the
    interaction path never touches gas-phase thermodynamics.  The legacy
    ``coverage_interactions`` barrier-shift path is independent and unchanged.

    Returns
    -------
    jnp.ndarray
        Per-species energy shift, shape ``(n_species,)``, zero when no species
        interaction fields are configured.
    """
    mask = _adsorbate_mask(network)
    ads_coverages = coverages * mask
    shift = jnp.zeros_like(parameters.species_energies)
    if parameters.species_interaction_model is not None:
        shift = shift + species_energy_shift(parameters.species_interaction_model, ads_coverages)
    elif parameters.species_interaction_matrix is not None:
        shift = shift + parameters.species_interaction_matrix @ ads_coverages
    if parameters.second_order_interaction_model is not None:
        shift = shift + species_energy_shift(
            parameters.second_order_interaction_model, ads_coverages
        )
    elif parameters.second_order_interaction_matrix is not None:
        shift = shift + species_energy_shift(
            SecondOrderCoverageInteraction(matrix=parameters.second_order_interaction_matrix),
            ads_coverages,
        )
    return shift * mask


def _blowers_masel_forward_barriers(
    parameters: ThermoKineticParameters,
    delta_g: jnp.ndarray,
    lateral_shift: jnp.ndarray,
) -> jnp.ndarray:
    """Blowers-Masel barriers with lateral interaction correction."""
    intrinsic = parameters.blowers_masel_intrinsic_barrier
    assert intrinsic is not None
    raw = blowers_masel_barrier(intrinsic, delta_g, parameters.blowers_masel_bond_energy)
    return jnp.maximum(raw + lateral_shift, 0.0)


def _blowers_masel_reverse_barriers(
    parameters: ThermoKineticParameters,
    delta_g: jnp.ndarray,
    lateral_shift: jnp.ndarray,
) -> jnp.ndarray:
    """Reverse barriers derived from the Blowers-Masel forward barrier and thermodynamics."""
    intrinsic = parameters.blowers_masel_intrinsic_barrier
    assert intrinsic is not None
    forward = blowers_masel_barrier(intrinsic, delta_g, parameters.blowers_masel_bond_energy)
    return jnp.maximum(forward - delta_g + lateral_shift, 0.0)


def _has_blowers_masel(parameters: ThermoKineticParameters) -> jnp.ndarray | None:
    """Return a boolean mask for reactions with finite Blowers-Masel intrinsic barriers."""
    if parameters.blowers_masel_intrinsic_barrier is None:
        return None
    return jnp.isfinite(parameters.blowers_masel_intrinsic_barrier)


def _ts_stark_array(network: ReactionNetwork, parameters: ThermoKineticParameters) -> jnp.ndarray:
    if parameters.transition_state_stark_shift is None:
        return jnp.zeros((network.n_reactions,), dtype=float)
    return jnp.asarray(parameters.transition_state_stark_shift, dtype=float)


def _apply_barrier_floor_policies(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    legacy_fallback: jnp.ndarray,
    delta_g: jnp.ndarray,
    lateral_shift: jnp.ndarray,
    ts_stark: jnp.ndarray,
) -> jax.Array:
    """Effective fallback forward barrier under each barrier-floor policy.

    *legacy_fallback* is the pre-review envelope ``max(0, Ea, dG, BEP)``
    (already including ``lateral_shift`` and clamped at zero); it is returned
    unchanged for rows carrying the explicit ``legacy`` policy.  Per policy
    (see :data:`hetkin.core.rates.BARRIER_FLOOR_POLICIES`):

    - ``auto`` (default): irreversible steps are evaluated exactly as
      written (``Ea + lateral + ts_stark``; no floor, no clamp -- negative
      barriers evaluate as written).  Reversible steps whose reverse is
      closed by detailed balance (``reverse_barrier_ev=None``) take the
      smooth thermodynamic pair (forward envelope here, reverse derived as
      ``forward - dG`` downstream -- exact balance).  Reversible steps with
      explicit reverse kinetics keep their written barriers: imposing the
      closure would silently rewrite the user's equilibrium (the schema
      forbids exactly that combination for explicit ``smooth_thermo``).
    - ``none`` (explicit kinetic): ``Ea + lateral + ts_stark`` always;
    - ``smooth_thermo``: ``tau*logsumexp(0, Ea/tau, dG/tau) + lateral +
      ts_stark`` always -- smooth, C1 in ``Ea``/``dG`` with no kink at
      ``Ea = dG``;
    - ``legacy`` (backward-compat only): *legacy_fallback* unchanged.

    BEP-alpha rows keep *legacy_fallback* under ``auto`` (their barrier is
    the energy-consistent BEP expression, not a plain written (A, b, Ea)).
    """
    tau = BARRIER_SMOOTH_TAU_EV
    plain = parameters.base_activation_energy
    none_barrier = plain + lateral_shift + ts_stark
    smooth_barrier = (
        tau
        * jnp.logaddexp(
            jnp.zeros_like(plain),
            jnp.logaddexp(plain / tau, delta_g / tau),
        )
        + lateral_shift
        + ts_stark
    )
    reversible_mask = _network_array(network.reversible_mask)
    # ``auto`` resolves per row as: reversible steps whose reverse direction
    # is closed by detailed balance (reverse_barrier_ev=None) take the
    # smooth thermodynamic pair (forward envelope + derived reverse, exact
    # balance); every other step -- irreversible, or reversible with
    # explicit reverse kinetics whose kf/kr the user supplied directly -- is
    # evaluated exactly as written (no floor, no clamp).  Imposing the
    # balance closure on explicit-reverse pairs would silently rewrite the
    # user's equilibrium (the schema forbids exactly that combination for
    # explicit smooth_thermo).
    reverse_activation = _thermo_array(parameters.reverse_activation_energy)
    balance_closed = ~jnp.isfinite(reverse_activation)
    auto_barrier = jnp.where(
        (reversible_mask == 1.0) & balance_closed,
        smooth_barrier,
        none_barrier,
    )
    # BEP-alpha rows keep the historical BEP fallback (their barrier is the
    # energy-consistent BEP expression, not a plain written (A, b, Ea));
    # ``auto`` defers to it.  Explicit none/smooth policies on BEP rows are
    # rejected at compile time.
    bep_mask = parameters.bep_alpha != 0.0
    auto_barrier = jnp.where(bep_mask, legacy_fallback, auto_barrier)
    ids = barrier_floor_policy_ids(parameters)
    if ids is None:
        return auto_barrier
    policy_barrier = jnp.where(
        ids == barrier_floor_policy_id("none"),
        none_barrier,
        jnp.where(
            ids == barrier_floor_policy_id("smooth_thermo"),
            smooth_barrier,
            legacy_fallback,
        ),
    )
    return jnp.where(ids == barrier_floor_policy_id("auto"), auto_barrier, policy_barrier)


def _latent_forward_barriers(
    parameters: ThermoKineticParameters,
    *,
    delta_g: jnp.ndarray,
    lateral_shift: jnp.ndarray,
    ts_stark: jnp.ndarray,
) -> jax.Array | None:
    """Forward barriers implied by the ``intrinsic_barrier_latent`` leaf.

    Contract (fixed name and semantics): when the leaf is materialized, the
    effective forward barrier of every *reversible* reaction is

        ``smoothmax_tau(0, dG) + softplus_sigma(latent) + lateral + ts_stark``

    with ``sigma = tau = BARRIER_SMOOTH_TAU_EV``.  The reverse direction is
    closed by the existing detailed-balance derivation
    (``reverse_barrier_ev=None`` path), so ``k_f / k_r = exp(-dG/kT)``
    holds exactly.  Intended as the intrinsic-barrier leaf for
    "species free energy + transition-state free energy" re-parameterizations.
    """
    latent = parameters.intrinsic_barrier_latent
    if latent is None:
        return None
    tau = BARRIER_SMOOTH_TAU_EV
    smoothmax = tau * jnp.logaddexp(jnp.zeros_like(delta_g), delta_g / tau)
    softplus = tau * jnp.logaddexp(jnp.zeros_like(latent), latent / tau)
    return smoothmax + softplus + lateral_shift + ts_stark


def activation_barriers(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    coverages: jnp.ndarray,
    *,
    temperature: float | jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate activation barriers: latent > Marcus/MHC > explicit TS > BM > floor.

    When species-level coverage interactions are configured, the adsorbate
    binding energies entering ``delta_g`` and the initial/final states carry
    the coverage shift, so the explicit barrier is
    ``max(IS + shift, FS + shift, TS) - (IS + shift)``, matching the CatMAP
    energy semantics.  Explicit transition-state energies are not left
    unshifted: reactions with a ``transition_state_scaling`` matrix propagate
    the same per-species interaction shifts into the TS energy through
    ``_transition_state_shift`` (reactions without an explicit TS matrix get no
    TS shift).

    The fallback envelope is resolved through the per-reaction
    ``barrier_floor_policy`` (see :func:`_apply_barrier_floor_policies`):
    the default ``auto`` evaluates irreversible steps exactly as written and
    balance-closed reversible steps on the smooth thermodynamic pair
    (reversible steps with explicit reverse kinetics keep their written
    barriers); ``legacy`` restores the pre-review hard ``max(0, Ea, dG)``
    floor for backward compatibility only.  Explicit TS scaling, BEP alpha,
    and Blowers-Masel rows keep their own energy-consistent derivations in
    every policy, and reversible reactions under a materialized
    ``intrinsic_barrier_latent`` leaf override the envelope afterwards (see
    :func:`_latent_forward_barriers`).
    """

    species_shift = _compute_species_energy_shift(network, parameters, coverages)
    species_energies = parameters.species_energies + species_shift
    delta_g = effective_reaction_free_energies(network, parameters, species_energies)
    initial_state, final_state = _state_energies(network, species_energies)
    ts_stark = _ts_stark_array(network, parameters)
    transition_state = transition_state_energies(network, parameters) + ts_stark
    transition_state = transition_state + _transition_state_shift(
        network, parameters, species_shift
    )
    lateral_shift = _compute_lateral_shift(parameters, coverages)
    bep_barrier = parameters.base_activation_energy + parameters.bep_alpha * delta_g + ts_stark
    explicit_barriers = jnp.maximum(
        jnp.maximum(jnp.maximum(initial_state, final_state), transition_state)
        - initial_state
        + lateral_shift,
        0.0,
    )
    fallback_barriers = jnp.maximum(
        jnp.maximum(jnp.maximum(0.0, delta_g), bep_barrier) + lateral_shift,
        0.0,
    )
    fallback_barriers = _apply_barrier_floor_policies(
        network,
        parameters,
        legacy_fallback=fallback_barriers,
        delta_g=delta_g,
        lateral_shift=lateral_shift,
        ts_stark=ts_stark,
    )
    bm_mask = _has_blowers_masel(parameters)
    if bm_mask is not None:
        # Blowers-Masel rows define their own (enthalpy-scaled) envelope in
        # every policy; explicit none/smooth policies on BM rows are
        # rejected at compile time.
        bm_barriers = _blowers_masel_forward_barriers(parameters, delta_g, lateral_shift) + ts_stark
        fallback_barriers = jnp.where(bm_mask, bm_barriers, fallback_barriers)
    base_barriers = jnp.where(jnp.isfinite(transition_state), explicit_barriers, fallback_barriers)
    latent_forward = _latent_forward_barriers(
        parameters,
        delta_g=delta_g,
        lateral_shift=lateral_shift,
        ts_stark=ts_stark,
    )
    if latent_forward is not None:
        reversible_mask = _network_array(network.reversible_mask)
        base_barriers = jnp.where(reversible_mask == 1.0, latent_forward, base_barriers)
    modes = parameters.electrochem_kinetics_mode
    if modes is None or parameters.reorganization_energy_ev is None:
        return base_barriers
    lam = jnp.where(
        jnp.isfinite(parameters.reorganization_energy_ev)
        & (parameters.reorganization_energy_ev > 0.0),
        parameters.reorganization_energy_ev,
        1.0,
    )
    safe_temp = jnp.asarray(298.15 if temperature is None else temperature, dtype=float)
    marcus_f = marcus_activation_energy_ev(delta_g, lam) + lateral_shift + ts_stark
    mhc_f = marcus_hush_chidsey_barrier_ev(delta_g, lam, safe_temp) + lateral_shift + ts_stark
    return jnp.where(
        modes == KINETICS_MODEL_MARCUS,
        marcus_f,
        jnp.where(modes == KINETICS_MODEL_MHC, mhc_f, base_barriers),
    )


def _state_shift(
    network: ReactionNetwork,
    species_shift: jnp.ndarray,
    *,
    initial: bool,
) -> jnp.ndarray:
    """Per-reaction adsorbate energy shift of the initial/final state.

    The state energy is the sum of the surface-species shifts weighted by the
    stoichiometric coefficients of the state (reactants for the initial
    state, products for the final state).  Gas and site species carry no
    shift.
    """
    matrix = network.reactant_matrix if initial else network.product_matrix
    return matrix.T @ species_shift


def reverse_activation_barriers(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    coverages: jnp.ndarray,
    *,
    temperature: float | jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate reverse barriers: explicit TS > explicit reverse > Blowers-Masel > BEP.

    Species-level coverage interactions shift the adsorbate binding energies in
    ``delta_g`` and the initial/final states, so the explicit reverse barrier is
    ``max(IS + shift, FS + shift, TS) - (FS + shift)``.  As in
    :func:`activation_barriers`, explicit transition-state energies additionally
    carry the ``transition_state_scaling`` propagation of the species shifts.
    """

    reverse_activation_energy = _thermo_array(parameters.reverse_activation_energy)
    species_shift = _compute_species_energy_shift(network, parameters, coverages)
    species_energies = parameters.species_energies + species_shift
    delta_g = effective_reaction_free_energies(network, parameters, species_energies)
    initial_state, final_state = _state_energies(network, species_energies)
    ts_stark = _ts_stark_array(network, parameters)
    transition_state = transition_state_energies(network, parameters) + ts_stark
    transition_state = transition_state + _transition_state_shift(
        network, parameters, species_shift
    )
    lateral_shift = _compute_lateral_shift(parameters, coverages)
    bep_barrier = parameters.base_activation_energy + parameters.bep_alpha * delta_g + ts_stark
    explicit_reverse = jnp.maximum(
        jnp.maximum(jnp.maximum(initial_state, final_state), transition_state)
        - final_state
        + lateral_shift,
        0.0,
    )
    legacy_forward = jnp.maximum(
        jnp.maximum(jnp.maximum(0.0, delta_g), bep_barrier) + lateral_shift,
        0.0,
    )

    # Barrier-floor policies and the intrinsic_barrier_latent leaf redefine
    # the forward fallback barrier (see activation_barriers); derive the
    # reverse barrier as ``policy_forward - delta_g`` so barrier-only calls
    # (temperature=None) obey exact detailed balance Ea_f - Ea_r = dG
    # identically to the temperature-aware branch below.
    policy_forward = _apply_barrier_floor_policies(
        network,
        parameters,
        legacy_fallback=legacy_forward,
        delta_g=delta_g,
        lateral_shift=lateral_shift,
        ts_stark=ts_stark,
    )
    derived = policy_forward - delta_g
    bm_mask = _has_blowers_masel(parameters)
    if bm_mask is not None:
        # Blowers-Masel rows define their own (enthalpy-scaled) envelope in
        # every policy, mirroring the forward path.
        bm_reverse = _blowers_masel_reverse_barriers(parameters, delta_g, lateral_shift) + ts_stark
        derived = jnp.where(bm_mask, bm_reverse, derived)
    latent_forward = _latent_forward_barriers(
        parameters,
        delta_g=delta_g,
        lateral_shift=lateral_shift,
        ts_stark=ts_stark,
    )
    if latent_forward is not None:
        reversible_mask_latent = _network_array(network.reversible_mask)
        derived = jnp.where(
            reversible_mask_latent == 1.0,
            latent_forward - delta_g,
            derived,
        )

    prefactor_correction = jnp.zeros((network.n_reactions,), dtype=float)
    exponent_correction = jnp.zeros((network.n_reactions,), dtype=float)
    if temperature is not None:
        temperature_array = jnp.asarray(temperature, dtype=float)
        safe_temperature = jnp.maximum(temperature_array, jnp.finfo(float).tiny)
        k_t = _scalar_or_array(parameters.boltzmann_ev_per_k) * safe_temperature
        forward_barrier = activation_barriers(
            network,
            parameters,
            coverages,
            temperature=temperature,
        )
        prefactor_correction = k_t * (
            _thermo_array(parameters.reverse_prefactor_log) - parameters.prefactor_log
        )
        exponent_correction = (
            k_t
            * (
                _thermo_array(parameters.reverse_temperature_exponent)
                - _thermo_array(parameters.forward_temperature_exponent)
            )
            * jnp.log(safe_temperature)
        )
        # A missing reverse barrier is a sentinel requesting a rate-level
        # detailed-balance closure.  Derive it from the *actual* runtime
        # forward barrier, irrespective of whether that barrier came from an
        # explicit transition state, BEP, Blowers-Masel, or another compiled
        # family.  The prefactor/exponent corrections preserve
        # k_f / k_r = exp(-delta_g / kT) even when forward and reverse
        # prefactors differ.
        derived = forward_barrier - delta_g + prefactor_correction + exponent_correction
        explicit_reverse = explicit_reverse + prefactor_correction + exponent_correction
    # An explicit reverse barrier is defined on the *zero-coverage* binding
    # energy; coverage interactions shift the adsorbate binding energies, so
    # the effective reverse barrier is ``Ea_r - (shift_final - shift_initial)``
    # (adsorbing species destabilised by interactions desorb faster).  The
    # per-species shift computed at the top of this function is reused here.
    shift_initial = _state_shift(network, species_shift, initial=True)
    shift_final = _state_shift(network, species_shift, initial=False)
    reverse_shift = shift_final - shift_initial
    explicit_reverse_configured = jnp.isfinite(reverse_activation_energy)
    ts_adjusted_explicit = (
        reverse_activation_energy - reverse_shift + ts_stark
        if parameters.transition_state_stark_shift is not None
        else reverse_activation_energy - reverse_shift
    )
    if parameters.transition_state_stark_shift is not None:
        ts_adjusted_explicit = jnp.maximum(ts_adjusted_explicit, jnp.maximum(-delta_g, 0.0))
    explicit_reverse_barrier = jnp.where(
        jnp.isfinite(transition_state),
        explicit_reverse,
        ts_adjusted_explicit,
    )
    reverse = jnp.where(explicit_reverse_configured, explicit_reverse_barrier, derived)
    modes = parameters.electrochem_kinetics_mode
    if modes is not None and parameters.reorganization_energy_ev is not None:
        lam = jnp.where(
            jnp.isfinite(parameters.reorganization_energy_ev)
            & (parameters.reorganization_energy_ev > 0.0),
            parameters.reorganization_energy_ev,
            1.0,
        )
        safe_temp = jnp.asarray(298.15 if temperature is None else temperature, dtype=float)
        rate_ratio_corr = prefactor_correction + exponent_correction
        marcus_r = (
            marcus_activation_energy_ev(-delta_g, lam) + lateral_shift + ts_stark + rate_ratio_corr
        )
        mhc_r = (
            marcus_hush_chidsey_barrier_ev(-delta_g, lam, safe_temp)
            + lateral_shift
            + ts_stark
            + rate_ratio_corr
        )
        reverse = jnp.where(
            modes == KINETICS_MODEL_MARCUS,
            marcus_r,
            jnp.where(modes == KINETICS_MODEL_MHC, mhc_r, reverse),
        )
    return reverse * _network_array(network.reversible_mask)


def arrhenius_rate_constants(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    temperature: float | jnp.ndarray,
    coverages: jnp.ndarray,
) -> jnp.ndarray:
    """Return differentiable Arrhenius rate constants in the network ordering.

    When a rate-family carrier is attached to *parameters* (see
    :mod:`hetkin.core.rates`), the constants are multiplied by the
    coverage-dependent factors (Cantera ``10^(a*theta) * theta^m`` terms and
    the Motz-Wise correction).  With no carrier the result is numerically
    identical to the legacy path.
    """

    barriers = activation_barriers(network, parameters, coverages, temperature=temperature)
    boltzmann_ev_per_k = _scalar_or_array(parameters.boltzmann_ev_per_k)
    forward_temperature_exponent = _thermo_array(parameters.forward_temperature_exponent)
    temperature_array = jnp.asarray(temperature, dtype=float)
    safe_temperature = jnp.maximum(temperature_array, jnp.finfo(float).tiny)
    constants = jnp.exp(
        parameters.prefactor_log
        + forward_temperature_exponent * jnp.log(safe_temperature)
        - barriers / (boltzmann_ev_per_k * safe_temperature)
    )
    return constants * coverage_rate_multiplier(parameters, coverages)


def reverse_arrhenius_rate_constants(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    *,
    temperature: float | jnp.ndarray,
    coverages: jnp.ndarray,
) -> jnp.ndarray:
    """Return reverse Arrhenius constants respecting the reversibility mask.

    The rate-family coverage multiplier (see
    :mod:`hetkin.core.rates`) is applied identically to the forward and
    reverse constants, so ``k_f / k_r`` stays a pure barrier ratio and
    detailed balance ``k_f / k_r = K_eq`` is preserved for the new rate
    families.  With no carrier the result is numerically identical to the
    legacy path.
    """

    barriers = reverse_activation_barriers(
        network,
        parameters,
        coverages,
        temperature=temperature,
    )
    boltzmann_ev_per_k = _scalar_or_array(parameters.boltzmann_ev_per_k)
    reverse_temperature_exponent = _thermo_array(parameters.reverse_temperature_exponent)
    temperature_array = jnp.asarray(temperature, dtype=float)
    safe_temperature = jnp.maximum(temperature_array, jnp.finfo(float).tiny)
    constants = jnp.exp(
        _thermo_array(parameters.reverse_prefactor_log)
        + reverse_temperature_exponent * jnp.log(safe_temperature)
        - barriers / (boltzmann_ev_per_k * safe_temperature)
    ) * _network_array(network.reversible_mask)
    return constants * coverage_rate_multiplier(parameters, coverages)


def dynamic_species_corrections(
    network: ReactionNetwork,
    thermo_models: dict[str, ThermoModel],
    temperature: float | jax.Array,
    *,
    like: jax.Array,
) -> jax.Array:
    """Compute per-species thermodynamic corrections ``G_corr(T)`` aligned to ``network``."""

    corrections = jnp.zeros_like(like)
    temperature_array = jnp.asarray(temperature, dtype=float)
    for i, name in enumerate(network.species_names):
        if name in thermo_models:
            model = thermo_models[name]
            correction_temperature = _clip_thermo_temperature(model, temperature_array, label=name)
            corrections = corrections.at[i].set(model.g_correction_jax(correction_temperature))
    return corrections


def dynamic_species_energies(
    network: ReactionNetwork,
    parameters: ThermoKineticParameters,
    thermo_models: dict[str, ThermoModel],
    temperature: float | jax.Array,
) -> jax.Array:
    """Compute temperature-dependent species energies via partition function corrections.

    Adds per-species free energy corrections (ZPE, thermal H, -TS) to the
    baseline electronic energies ``E_raw = species_energies - previous_correction``,
    preventing double counting if called repeatedly across temperature solves.
    """
    prev_corr = (
        jnp.asarray(parameters.species_thermo_correction, dtype=float)
        if parameters.species_thermo_correction is not None
        else jnp.zeros_like(parameters.species_energies)
    )
    base_raw = parameters.species_energies - prev_corr
    corrections = dynamic_species_corrections(
        network, thermo_models, temperature, like=parameters.species_energies
    )
    return base_raw + corrections


def _clip_thermo_temperature(
    model: ThermoModel,
    temperature: jax.Array,
    label: str | None = None,
) -> jax.Array:
    """Clamp *temperature* into the model's valid range, warning when clamping.

    Clamping used to be silent, which hid out-of-range temperatures behind
    plausible-looking results.  The warning is emitted from a
    ``jax.debug.callback`` host function so it also fires under ``jit`` /
    ``vmap`` (where ``warnings.warn`` cannot be called directly on tracers).
    """
    bounds = _thermo_temperature_bounds(model)
    if bounds is None:
        return temperature
    lower, upper = bounds
    lower = max(lower, 1.0e-12)
    upper = max(upper, lower)
    clipped = jnp.clip(temperature, lower, upper)

    def _warn_if_clipped(any_clipped: object) -> None:
        if not bool(any_clipped):
            return
        name = label if label is not None else model.__class__.__name__
        warnings.warn(
            f"temperature outside thermo range [{lower:g}, {upper:g}] K for {name}; "
            "clamping to range",
            stacklevel=2,
        )

    needs_clip = (temperature < lower) | (temperature > upper)
    _safe_debug_callback(_warn_if_clipped, jnp.any(needs_clip))
    return clipped


def _thermo_temperature_bounds(model: ThermoModel) -> tuple[float, float] | None:
    segments = getattr(model, "segments", None)
    if isinstance(segments, tuple) and segments:
        lowers: list[float] = []
        uppers: list[float] = []
        for segment in segments:
            if not isinstance(segment, tuple) or len(segment) < 2:
                continue
            lower = float(segment[0])
            upper = float(segment[1])
            if not math.isfinite(lower) or not math.isfinite(upper):
                continue
            lowers.append(lower)
            uppers.append(upper)
        if lowers and uppers:
            return min(lowers), max(uppers)

    if model.__class__.__name__ == "JanafGasThermo":
        t_min = getattr(model, "T_min", None)
        t_max = getattr(model, "T_max", None)
        if t_min is None or t_max is None:
            return None
        lower_value = float(t_min)
        upper_value = float(t_max)
        if math.isfinite(lower_value) and math.isfinite(upper_value):
            return lower_value, upper_value
    return None
