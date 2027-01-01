"""Electroneutral Nernst--Planck face relations."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hetkin.core.units import FARADAY, GAS_CONSTANT_J

FARADAY_C_PER_MOL = FARADAY
GAS_CONSTANT_J_PER_MOL_K = GAS_CONSTANT_J


def charge_concentration(concentrations: jax.Array, charges: jax.Array) -> jax.Array:
    """Return ``sum(z_i c_i)`` along the final species axis."""
    return jnp.sum(jnp.asarray(concentrations) * jnp.asarray(charges), axis=-1)


def balance_counterion(
    concentrations: jax.Array,
    charges: jax.Array,
    *,
    counterion_index: int,
    concentration_floor: float = 0.0,
) -> jax.Array:
    """Algebraically enforce local electroneutrality with one reservoir ion.

    Non-counterion concentrations are unchanged. The caller must select a
    counterion with sufficient concentration; clipping at ``concentration_floor``
    is positivity-aware but leaves a nonzero residual if the requested correction
    is physically infeasible.
    """
    concentrations = jnp.asarray(concentrations)
    charges = jnp.asarray(charges)
    if charges.ndim != 1 or concentrations.shape[-1] != charges.shape[0]:
        raise ValueError("charges must match the final concentration axis")
    if not 0 <= counterion_index < charges.shape[0]:
        raise ValueError("counterion_index is outside the species axis")
    counterion_charge = charges[counterion_index]
    safe_charge = jnp.where(counterion_charge != 0.0, counterion_charge, jnp.nan)
    correction = charge_concentration(concentrations, charges) / safe_charge
    balanced = concentrations.at[..., counterion_index].add(-correction)
    corrected = jnp.maximum(balanced[..., counterion_index], concentration_floor)
    return balanced.at[..., counterion_index].set(corrected)


def electroneutral_potential_gradient(
    left: jax.Array,
    right: jax.Array,
    *,
    distance: float | jax.Array,
    diffusivities: jax.Array,
    mobilities: jax.Array,
    charges: jax.Array,
    velocity: float | jax.Array = 0.0,
    denominator_floor: float = 1.0e-30,
) -> jax.Array:
    """Potential gradient that makes the total ionic current zero at one face.

    The approximation closes Nernst--Planck transport without a Poisson solve.
    Neutral species do not contribute to the electric-field calculation.
    """
    left = jnp.asarray(left)
    right = jnp.asarray(right)
    concentrations = 0.5 * (left + right)
    upwind = jnp.where(jnp.asarray(velocity) >= 0.0, left, right)
    gradient = (right - left) / distance
    charges = jnp.asarray(charges)
    numerator = -jnp.sum(charges * diffusivities * gradient)
    numerator = numerator + velocity * jnp.sum(charges * upwind)
    denominator = FARADAY_C_PER_MOL * jnp.sum(charges * charges * mobilities * concentrations)
    safe_denominator = jnp.maximum(denominator, denominator_floor)
    return jnp.where(denominator > denominator_floor, numerator / safe_denominator, 0.0)


def nernst_planck_face_flux(
    left: jax.Array,
    right: jax.Array,
    *,
    distance: float | jax.Array,
    diffusivities: jax.Array,
    mobilities: jax.Array,
    charges: jax.Array,
    velocity: float | jax.Array = 0.0,
    potential_gradient: float | jax.Array | None = None,
    electroneutral: bool = True,
) -> jax.Array:
    """Evaluate one deterministic, shared face flux for every species."""
    left = jnp.asarray(left)
    right = jnp.asarray(right)
    gradient = (right - left) / distance
    face_concentration = 0.5 * (left + right)
    if potential_gradient is None:
        if electroneutral:
            potential_gradient = electroneutral_potential_gradient(
                left,
                right,
                distance=distance,
                diffusivities=diffusivities,
                mobilities=mobilities,
                charges=charges,
                velocity=velocity,
            )
        else:
            potential_gradient = 0.0
    upwind = jnp.where(jnp.asarray(velocity) >= 0.0, left, right)
    return (
        -diffusivities * gradient
        - charges * mobilities * FARADAY_C_PER_MOL * face_concentration * potential_gradient
        + velocity * upwind
    )
