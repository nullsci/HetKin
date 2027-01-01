#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Blowers-Masel activation barrier model (JAX-differentiable).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401


def blowers_masel_barrier(
    intrinsic_barrier: jax.Array,
    delta_h: jax.Array,
    bond_energy: jax.Array | None = None,
) -> jax.Array:
    """Compute activation barriers using the Blowers-Masel approximation.

    Follows the Cantera ``BlowersMaselRate`` convention (Blowers & Masel, 2000).
    The bond dissociation energy *w* defaults to ``2 * intrinsic_barrier``
    when not supplied.

    The formula is:
        Vp  = 2w(w + E0) / (w - E0)
        E_a = (w + dH/2) * (Vp - 2w + dH)^2 / (Vp^2 - 4w^2 + dH^2)

    with piecewise extremes:
        E_a = 0    when  dH <= -4*E0
        E_a = dH   when  dH >  4*E0
    """
    e0 = intrinsic_barrier
    w = bond_energy if bond_energy is not None else 2.0 * e0

    # Guard w == e0 to avoid division by zero in Vp computation.
    w_minus_e0 = w - e0
    safe_denom = jnp.where(jnp.abs(w_minus_e0) < 1.0e-30, 1.0e-30, w_minus_e0)
    vp = 2.0 * w * (w + e0) / safe_denom

    vp_2w_dh = vp - 2.0 * w + delta_h
    denom = vp * vp - 4.0 * w * w + delta_h * delta_h
    safe_denom2 = jnp.where(jnp.abs(denom) < 1.0e-30, 1.0e-30, denom)
    interpolated = (w + delta_h / 2.0) * (vp_2w_dh * vp_2w_dh) / safe_denom2

    extreme = jnp.where(delta_h < 0.0, 0.0, delta_h)
    threshold = 4.0 * e0

    barrier = jnp.where(jnp.abs(delta_h) < threshold, interpolated, extreme)
    return jnp.maximum(barrier, 0.0)
