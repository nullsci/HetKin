"""Electrochemical current-density decomposition.

Molar interfacial rates use ``mol m^-2 s^-1`` and current densities use
``A m^-2``. Positive electron counts denote electron consumption, so cathodic
Faradaic currents are negative. Capacitive current follows the electrical
convention ``j_C = C_dl dU_surface/dt`` and is positive on an anodic ramp.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from hetkin.core.units import FARADAY, GAS_CONSTANT_J

FARADAY_C_PER_MOL = FARADAY
GAS_CONSTANT_J_PER_MOL_K = GAS_CONSTANT_J


@dataclass(frozen=True, slots=True)
class CurrentDecomposition:
    """Faradaic, capacitive, total, partial, and efficiency current outputs."""

    faradaic_current_density_a_m2: jax.Array
    capacitive_current_density_a_m2: jax.Array
    total_current_density_a_m2: jax.Array
    partial_faradaic_current_densities_a_m2: Mapping[str, jax.Array]
    faradaic_efficiencies: Mapping[str, jax.Array]


def _aligned_items(
    reaction_rates_mol_m2_s: Mapping[str, float | jax.Array],
    electrons_transferred: Mapping[str, int | float],
) -> tuple[tuple[str, float | jax.Array, int | float], ...]:
    missing = tuple(key for key in reaction_rates_mol_m2_s if key not in electrons_transferred)
    extra = tuple(key for key in electrons_transferred if key not in reaction_rates_mol_m2_s)
    if missing or extra:
        raise ValueError(
            "reaction_rates_mol_m2_s and electrons_transferred must have identical keys; "
            f"missing electron counts={missing}, extra electron counts={extra}"
        )
    return tuple(
        (key, rate, electrons_transferred[key]) for key, rate in reaction_rates_mol_m2_s.items()
    )


def partial_faradaic_current_densities(
    reaction_rates_mol_m2_s: Mapping[str, float | jax.Array],
    electrons_transferred: Mapping[str, int | float],
) -> dict[str, jax.Array]:
    """Return stable, input-ordered partial Faradaic currents in ``A m^-2``."""

    return {
        key: -FARADAY_C_PER_MOL
        * jnp.asarray(electron_count, dtype=float)
        * jnp.asarray(rate, dtype=float)
        for key, rate, electron_count in _aligned_items(
            reaction_rates_mol_m2_s, electrons_transferred
        )
    }


def faradaic_current_density(
    reaction_rates_mol_m2_s: (
        Mapping[str, float | jax.Array] | Sequence[float | jax.Array] | jax.Array
    ),
    electrons_transferred: Mapping[str, int | float] | Sequence[int | float] | jax.Array,
) -> jax.Array:
    """Return Faradaic current density ``-F sum(n_i r_i)`` in ``A m^-2``."""

    if isinstance(reaction_rates_mol_m2_s, Mapping):
        if not isinstance(electrons_transferred, Mapping):
            raise TypeError("mapping reaction rates require mapping electron counts")
        partial = partial_faradaic_current_densities(reaction_rates_mol_m2_s, electrons_transferred)
        if not partial:
            return jnp.asarray(0.0, dtype=float)
        return jnp.sum(jnp.stack(tuple(partial.values())))
    if isinstance(electrons_transferred, Mapping):
        raise TypeError("array reaction rates require array-like electron counts")
    rates = jnp.asarray(reaction_rates_mol_m2_s, dtype=float)
    electron_counts = jnp.asarray(electrons_transferred, dtype=float)
    if rates.shape != electron_counts.shape:
        raise ValueError(
            "reaction_rates_mol_m2_s and electrons_transferred must have the same shape, "
            f"got {rates.shape} and {electron_counts.shape}"
        )
    return -FARADAY_C_PER_MOL * jnp.sum(electron_counts * rates)


def capacitive_current_density(
    double_layer_capacitance_f_m2: float | jax.Array,
    surface_potential_scan_rate_v_s: float | jax.Array,
) -> jax.Array:
    """Return ``j_C = C_dl dU_surface/dt`` in ``A m^-2``."""

    capacitance = jnp.asarray(double_layer_capacitance_f_m2, dtype=float)
    if not isinstance(capacitance, jax.core.Tracer) and bool(jnp.any(capacitance < 0.0)):
        raise ValueError("double_layer_capacitance_f_m2 must be non-negative")
    return capacitance * jnp.asarray(surface_potential_scan_rate_v_s, dtype=float)


def total_current_density(
    faradaic_current_density_a_m2: float | jax.Array,
    capacitive_current_density_a_m2: float | jax.Array,
) -> jax.Array:
    """Return ``j_total = j_F + j_C`` in ``A m^-2``."""

    return jnp.asarray(faradaic_current_density_a_m2, dtype=float) + jnp.asarray(
        capacitive_current_density_a_m2, dtype=float
    )


def faradaic_efficiencies(
    partial_currents_a_m2: Mapping[str, float | jax.Array],
) -> dict[str, jax.Array]:
    """Return absolute partial-current fractions with the input mapping order.

    The absolute-current denominator gives stable non-negative fractions even
    when anodic and cathodic channels coexist. If every partial current is zero,
    every efficiency is defined as zero.
    """

    if not partial_currents_a_m2:
        return {}
    magnitudes = {
        key: jnp.abs(jnp.asarray(value, dtype=float))
        for key, value in partial_currents_a_m2.items()
    }
    denominator = jnp.sum(jnp.stack(tuple(magnitudes.values()), axis=0), axis=0)
    return {
        key: jnp.where(denominator > 0.0, value / denominator, 0.0)
        for key, value in magnitudes.items()
    }


def decompose_current_density(
    reaction_rates_mol_m2_s: Mapping[str, float | jax.Array],
    electrons_transferred: Mapping[str, int | float],
    *,
    double_layer_capacitance_f_m2: float | jax.Array = 0.0,
    surface_potential_scan_rate_v_s: float | jax.Array = 0.0,
) -> CurrentDecomposition:
    """Return a complete current decomposition using explicit SI units."""

    partial = partial_faradaic_current_densities(reaction_rates_mol_m2_s, electrons_transferred)
    faradaic = (
        jnp.sum(jnp.stack(tuple(partial.values()))) if partial else jnp.asarray(0.0, dtype=float)
    )
    capacitive = capacitive_current_density(
        double_layer_capacitance_f_m2,
        surface_potential_scan_rate_v_s,
    )
    return CurrentDecomposition(
        faradaic_current_density_a_m2=faradaic,
        capacitive_current_density_a_m2=capacitive,
        total_current_density_a_m2=total_current_density(faradaic, capacitive),
        partial_faradaic_current_densities_a_m2=partial,
        faradaic_efficiencies=faradaic_efficiencies(partial),
    )


def butler_volmer_current_density(
    exchange_current_density_a_m2: float | jax.Array,
    overpotential_v: float | jax.Array,
    *,
    temperature_k: float | jax.Array = 298.15,
    electron_count: int = 1,
    transfer_coefficient: float = 0.5,
) -> jax.Array:
    """Return the conventional anodic-positive Butler--Volmer current.

    ``j = j0 [exp(alpha n F eta / RT) - exp(-(1-alpha) n F eta / RT)]``.
    Thus positive overpotential gives positive anodic current and negative
    overpotential gives negative cathodic current.
    """

    if electron_count <= 0:
        raise ValueError("electron_count must be positive")
    if not 0.0 <= transfer_coefficient <= 1.0:
        raise ValueError("transfer_coefficient must be between 0 and 1")
    temperature = jnp.asarray(temperature_k, dtype=float)
    exchange = jnp.asarray(exchange_current_density_a_m2, dtype=float)
    if not isinstance(temperature, jax.core.Tracer) and bool(jnp.any(temperature <= 0.0)):
        raise ValueError("temperature_k must be positive")
    if not isinstance(exchange, jax.core.Tracer) and bool(jnp.any(exchange < 0.0)):
        raise ValueError("exchange_current_density_a_m2 must be non-negative")
    eta = jnp.asarray(overpotential_v, dtype=float)
    scale = electron_count * FARADAY_C_PER_MOL / (GAS_CONSTANT_J_PER_MOL_K * temperature)
    anodic = jnp.exp(transfer_coefficient * scale * eta)
    cathodic = jnp.exp(-(1.0 - transfer_coefficient) * scale * eta)
    return exchange * (anodic - cathodic)
