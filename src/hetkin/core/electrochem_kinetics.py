#!/usr/bin/env python3
"""Pure-JAX electrochemical kinetics primitives (Non-PCET, Stark, Marcus, MHC)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from hetkin.core.units import K_B_EV, LN_10

if TYPE_CHECKING:
    import jax

DEBYE_FIELD_TO_EV = 0.2081943  # 1 Debye * 1 V/A -> eV at 1 A double-layer thickness

KINETICS_MODEL_BUTLER_VOLMER = 0
KINETICS_MODEL_MARCUS = 1
KINETICS_MODEL_MHC = 2

_KINETICS_MODEL_CODES: dict[str, int] = {
    "butler_volmer": KINETICS_MODEL_BUTLER_VOLMER,
    "marcus": KINETICS_MODEL_MARCUS,
    "marcus_hush_chidsey": KINETICS_MODEL_MHC,
}
ALLOWED_ELECTROCHEM_KINETICS_MODELS = tuple(_KINETICS_MODEL_CODES.keys())

_GL_CACHE: tuple[tuple[float, ...], tuple[float, ...]] | None = None
_LOG_FOUR_PI = math.log(4.0 * math.pi)


def _get_gl_quadrature() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Lazily compute and cache 48-point Gauss-Legendre nodes/weights without top-level NumPy."""
    global _GL_CACHE
    if _GL_CACHE is None:
        import numpy as np

        nodes_raw, weights_raw = np.polynomial.legendre.leggauss(48)
        _GL_CACHE = (
            tuple(float(v) for v in nodes_raw),
            tuple(float(v) for v in weights_raw),
        )
    return _GL_CACHE


def coerce_kinetics_model(value: str) -> str:
    """Normalize and validate an electrochemical kinetics model selector."""
    normalized = str(value).strip().lower()
    if normalized not in _KINETICS_MODEL_CODES:
        raise ValueError(
            "electrochem kinetics_model must be one of "
            f"{ALLOWED_ELECTROCHEM_KINETICS_MODELS}; got {value!r}"
        )
    return normalized


def kinetics_model_code(value: str) -> int:
    """Map an electrochemical kinetics model name to its integer array code."""
    return _KINETICS_MODEL_CODES[coerce_kinetics_model(value)]


def double_layer_stark_shift(
    potential_v: Any,
    *,
    dipole_debye: Any = 0.0,
    polarizability_debye_per_v: Any = 0.0,
    pzc_v: Any = 0.0,
    double_layer_thickness_angstrom: Any = 1.0,
) -> Any:
    """Compute double-layer Stark stabilization/destabilization energy shift in eV.

    Evaluates ``mu * alpha_DL * E + 0.5 * alpha * E^2`` where
    ``E = (U - U_PZC) / d`` is the interfacial field in ``V / A``,
    ``alpha_DL = 0.2081943 eV / (Debye * V / A)`` converts ``dipole_debye``
    (in Debye) to ``eV / (V / A)``, and ``polarizability_debye_per_v`` carries
    the second-order Stark coefficient ``alpha`` in ``eV / (V / A)^2``
    (equivalently ``e * A^2 / V``; negative values stabilize with ``E^2``
    following the CatMAP/DFT polynomial convention ``Delta G = mu*E + 0.5*alpha*E^2``).
    Works identically on Python floats and traced JAX arrays.
    """
    u_scaled = (potential_v - pzc_v) / double_layer_thickness_angstrom
    return dipole_debye * DEBYE_FIELD_TO_EV * u_scaled + 0.5 * polarizability_debye_per_v * (
        u_scaled * u_scaled
    )


def electrochem_free_energy_shift_ev(
    *,
    electrons_transferred: Any,
    protons_transferred: Any,
    potential_v: Any,
    ph: Any,
    temperature_k: Any,
) -> Any:
    """Decoupled CHE thermodynamic shift ``n_e * U_SHE + n_H+ * k_B T ln(10) pH`` (eV)."""
    thermal_ph = LN_10 * K_B_EV * temperature_k * ph
    return electrons_transferred * potential_v + protons_transferred * thermal_ph


def marcus_activation_energy_ev(
    delta_g_ev: float | jax.Array,
    reorganization_energy_ev: float | jax.Array,
) -> jax.Array:
    """Return unclipped Marcus barrier ``(lambda + Delta G)^2 / (4 lambda)`` (eV)."""
    import jax.numpy as jnp

    delta_g = jnp.asarray(delta_g_ev, dtype=float)
    reorganization = jnp.maximum(jnp.asarray(reorganization_energy_ev, dtype=float), 1.0e-12)
    return jnp.square(reorganization + delta_g) / (4.0 * reorganization)


def _gl_log_segment(
    lo: jax.Array,
    hi: jax.Array,
    *,
    m: jax.Array,
    inv_4lam: jax.Array,
    log_norm: jax.Array,
    nodes: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Evaluate log of integral over ``[lo, hi]`` with stop-gradient limits."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp

    lo_sg = jax.lax.stop_gradient(lo)
    hi_sg = jax.lax.stop_gradient(hi)
    mid = 0.5 * (lo_sg + hi_sg)
    half = 0.5 * (hi_sg - lo_sg)
    xs = mid[..., None] + half[..., None] * nodes
    dx = xs - m[..., None]
    softplus_x = jnp.logaddexp(0.0, xs)
    log_f = -inv_4lam[..., None] * (dx * dx) - softplus_x - log_norm[..., None]
    log_ws = jnp.log(half)[..., None] + jnp.log(weights)
    return logsumexp(log_f + log_ws, axis=-1)


def marcus_hush_chidsey_log_rate_factor(
    delta_g_ev: float | jax.Array,
    reorganization_energy_ev: float | jax.Array,
    temperature_k: float | jax.Array,
) -> jax.Array:
    """Evaluate ``ln I_MHC(Delta G / kT, lambda / kT)`` accurately via 4-segment GL.

    The normalized Fermi-Dirac-weighted DOS integral is defined as

    ``I(dG_tilde, lam_tilde) = (1 / sqrt(4 pi lam_tilde)) *``
    ``integral_{-inf}^{+inf} exp(-(x - lam_tilde - dG_tilde)^2 / (4 lam_tilde)) / (1 + e^x) dx``

    This satisfies exact detailed balance ``I(dG_tilde) / I(-dG_tilde) = exp(-dG_tilde)``,
    reduces to ``I -> 1`` at high overpotential (``dG_tilde << -lam_tilde``), and uses
    stop-gradient log-space Gauss-Legendre segments around the Fermi edge and Gaussian
    tails for <1e-12 accuracy and clean autodiff.
    """
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp

    temp = jnp.maximum(jnp.asarray(temperature_k, dtype=float), 1.0e-12)
    k_t = K_B_EV * temp
    dg_t = jnp.asarray(delta_g_ev, dtype=float) / k_t
    lam_t = jnp.maximum(jnp.asarray(reorganization_energy_ev, dtype=float) / k_t, 1.0e-12)

    m = lam_t + dg_t
    inv_4lam = 1.0 / (4.0 * lam_t)
    log_norm = 0.5 * (_LOG_FOUR_PI + jnp.log(lam_t))
    half_width = 12.0 * jnp.sqrt(2.0 * lam_t)

    gl_nodes, gl_weights = _get_gl_quadrature()
    nodes = jnp.asarray(gl_nodes, dtype=float)
    weights = jnp.asarray(gl_weights, dtype=float)

    n1_c = jnp.minimum(-25.0, m)
    n1_lo = n1_c - half_width
    n1_hi = jnp.maximum(jnp.minimum(-25.0, n1_c + half_width), n1_lo + 1.0)

    n2_lo = jnp.full_like(m, -25.0)
    n2_hi = jnp.zeros_like(m)

    p1_lo = jnp.zeros_like(m)
    p1_hi = jnp.full_like(m, 25.0)

    p2_c = jnp.maximum(25.0, dg_t - lam_t)
    p2_lo = jnp.maximum(25.0, p2_c - half_width)
    p2_hi = jnp.maximum(p2_c + half_width, p2_lo + 1.0)

    kwargs = {
        "m": m,
        "inv_4lam": inv_4lam,
        "log_norm": log_norm,
        "nodes": nodes,
        "weights": weights,
    }
    segs = jnp.stack(
        [
            _gl_log_segment(n1_lo, n1_hi, **kwargs),
            _gl_log_segment(n2_lo, n2_hi, **kwargs),
            _gl_log_segment(p1_lo, p1_hi, **kwargs),
            _gl_log_segment(p2_lo, p2_hi, **kwargs),
        ],
        axis=0,
    )
    return logsumexp(segs, axis=0)


def marcus_hush_chidsey_barrier_ev(
    delta_g_ev: float | jax.Array,
    reorganization_energy_ev: float | jax.Array,
    temperature_k: float | jax.Array,
) -> jax.Array:
    """Equivalent Arrhenius barrier ``-k_B T ln I_MHC`` reproducing ``k = A I_MHC``."""
    import jax.numpy as jnp

    temp = jnp.maximum(jnp.asarray(temperature_k, dtype=float), 1.0e-12)
    log_i = marcus_hush_chidsey_log_rate_factor(delta_g_ev, reorganization_energy_ev, temp)
    return -(K_B_EV * temp) * log_i


__all__ = [
    "ALLOWED_ELECTROCHEM_KINETICS_MODELS",
    "DEBYE_FIELD_TO_EV",
    "KINETICS_MODEL_BUTLER_VOLMER",
    "KINETICS_MODEL_MARCUS",
    "KINETICS_MODEL_MHC",
    "coerce_kinetics_model",
    "double_layer_stark_shift",
    "electrochem_free_energy_shift_ev",
    "kinetics_model_code",
    "marcus_activation_energy_ev",
    "marcus_hush_chidsey_barrier_ev",
    "marcus_hush_chidsey_log_rate_factor",
]
