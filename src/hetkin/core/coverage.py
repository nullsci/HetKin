#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Nonlinear coverage-dependent activation energy models.

Provides linear, piecewise-linear, and polynomial coverage interaction models
for computing per-reaction lateral shifts from surface coverages.  All
implementations are fully JAX-differentiable (no Python control flow on traced
values).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

ResponseFunctionName = Literal["linear", "piecewise_linear", "smooth_piecewise_linear"]


@dataclass(frozen=True, slots=True)
class LinearCoverageInteraction:
    """Current behavior: epsilon_ij * theta_j, summed over species j.

    Attributes
    ----------
    matrix : jax.Array
        Shape ``(n_reactions, n_species)``.  Element ``[i, j]`` is the
        interaction coefficient epsilon_ij.
    """

    matrix: jax.Array


@dataclass(frozen=True, slots=True)
class PiecewiseLinearCoverageInteraction:
    """CatMAP-style piecewise-linear: different slopes in different coverage regions.

    For each ``(reaction i, species j)`` pair the interaction energy is a
    piecewise-linear function of ``theta_j``:

    .. math::

        E_{ij}(\\theta_j) = \\text{offsets}_{ij}
            + \\sum_{s} \\text{slopes}_{ijs} \\cdot \\Delta\\theta_s

    where the segments are defined by sorted breakpoints and the function is
    evaluated via ``jnp.searchsorted`` to remain JAX-traceable.

    Attributes
    ----------
    breakpoints : jax.Array
        Shape ``(n_reactions, n_species, n_segments + 1)``.  Sorted theta
        values defining segment boundaries.  The first breakpoint is typically
        0 and the last is typically 1.
    slopes : jax.Array
        Shape ``(n_reactions, n_species, n_segments)``.  Slope within each
        segment.
    offsets : jax.Array
        Shape ``(n_reactions, n_species)``.  Energy offset at ``theta_j = 0``.
    """

    breakpoints: jax.Array  # (n_reactions, n_species, n_segments+1)
    slopes: jax.Array  # (n_reactions, n_species, n_segments)
    offsets: jax.Array  # (n_reactions, n_species)


@dataclass(frozen=True, slots=True)
class PolynomialCoverageInteraction:
    """Polynomial coverage interaction: sum_k c_ijk * theta_j^k.

    For each ``(reaction i, species j)`` pair the interaction energy is a
    polynomial in ``theta_j``:

    .. math::

        E_{ij}(\\theta_j) = \\sum_{k=0}^{K} c_{ijk} \\, \\theta_j^k

    The polynomial is evaluated using Horner's method for numerical stability.

    Attributes
    ----------
    coefficients : jax.Array
        Shape ``(n_reactions, n_species, max_order + 1)``.  ``c[..., 0]`` is
        the constant term, ``c[..., 1]`` is the linear coefficient, etc.
    """

    coefficients: jax.Array  # (n_reactions, n_species, max_order+1)


CoverageInteractionModel = (
    LinearCoverageInteraction | PiecewiseLinearCoverageInteraction | PolynomialCoverageInteraction
)


def _linear_lateral_shift(
    model: LinearCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """Linear: matrix @ coverages."""
    return model.matrix @ coverages


def _piecewise_linear_lateral_shift(
    model: PiecewiseLinearCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """Piecewise-linear lateral shift via searchsorted.

    For each (reaction, species) pair, we integrate the piecewise-constant
    slope function from the first breakpoint up to theta_j.
    """
    breakpoints = model.breakpoints  # (n_reactions, n_species, n_segments+1)
    slopes = model.slopes  # (n_reactions, n_species, n_segments)
    offsets = model.offsets  # (n_reactions, n_species)

    n_reactions, n_species, n_bp = breakpoints.shape

    # theta_j broadcast to (n_reactions, n_species)
    theta = jnp.broadcast_to(coverages[None, :], (n_reactions, n_species))

    # Compute cumulative integral at each breakpoint.
    # segment_widths[..., s] = breakpoints[..., s+1] - breakpoints[..., s]
    segment_widths = jnp.diff(breakpoints, axis=-1)  # (n_reactions, n_species, n_segments)
    # segment_integrals[..., s] = slopes[..., s] * segment_widths[..., s]
    segment_integrals = slopes * segment_widths  # (n_reactions, n_species, n_segments)
    # cumulative integral at each breakpoint boundary (including 0 at the start)
    cum_integrals = jnp.concatenate(
        [
            jnp.zeros((*segment_integrals.shape[:-1], 1)),
            jnp.cumsum(segment_integrals, axis=-1),
        ],
        axis=-1,
    )  # (n_reactions, n_species, n_segments+1)

    # Find which segment theta falls into using searchsorted.
    # searchsorted expects 1-D sorted arrays, so we flatten and loop-free via vmap.
    def _per_pair(bp_1d: jax.Array, theta_scalar: jax.Array) -> jax.Array:
        # bp_1d: (n_bp,), theta_scalar: scalar
        seg_idx = jnp.searchsorted(bp_1d, theta_scalar, side="right") - 1
        seg_idx = jnp.clip(seg_idx, 0, bp_1d.shape[0] - 2)
        return seg_idx

    # Flatten (n_reactions, n_species) into a single batch dim for vmap
    bp_flat = breakpoints.reshape(-1, n_bp)  # (n_reactions*n_species, n_bp)
    theta_flat = theta.reshape(-1)  # (n_reactions*n_species,)

    seg_indices = jax.vmap(_per_pair)(bp_flat, theta_flat)  # (n_reactions*n_species,)
    seg_indices = seg_indices.reshape(n_reactions, n_species)

    # Gather the breakpoint at the start of the active segment, the slope,
    # and the cumulative integral up to that breakpoint.
    bp_start = jnp.take_along_axis(breakpoints, seg_indices[..., None], axis=-1).squeeze(
        -1
    )  # (n_reactions, n_species)
    slope_active = jnp.take_along_axis(slopes, seg_indices[..., None], axis=-1).squeeze(
        -1
    )  # (n_reactions, n_species)
    cum_at_start = jnp.take_along_axis(cum_integrals, seg_indices[..., None], axis=-1).squeeze(
        -1
    )  # (n_reactions, n_species)

    # Energy contribution per (reaction, species)
    energy_ij = offsets + cum_at_start + slope_active * (theta - bp_start)
    # Sum over species
    return jnp.sum(energy_ij, axis=-1)  # (n_reactions,)


def _polynomial_lateral_shift(
    model: PolynomialCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """Polynomial lateral shift using Horner's method."""
    coeffs = model.coefficients  # (n_reactions, n_species, max_order+1)
    n_reactions, n_species, n_terms = coeffs.shape

    # theta_j broadcast to (n_reactions, n_species)
    theta = jnp.broadcast_to(coverages[None, :], (n_reactions, n_species))

    # Horner's method: evaluate from highest order down.
    # coeffs[..., k] is the k-th order coefficient.
    # poly = c_K * theta^K + c_{K-1} * theta^{K-1} + ... + c_0
    # Horner: start with c_K, then (result * theta + c_{K-1}), etc.
    result = coeffs[..., -1]
    for k in range(n_terms - 2, -1, -1):
        result = result * theta + coeffs[..., k]

    # Sum over species
    return jnp.sum(result, axis=-1)  # (n_reactions,)


_DISPATCH: dict[type[object], Callable[[Any, jax.Array], jax.Array]] = {
    LinearCoverageInteraction: _linear_lateral_shift,
    PiecewiseLinearCoverageInteraction: _piecewise_linear_lateral_shift,
    PolynomialCoverageInteraction: _polynomial_lateral_shift,
}


def coverage_lateral_shift(
    model: CoverageInteractionModel,
    coverages: jax.Array,
) -> jax.Array:
    """Compute per-reaction lateral shift from coverage interactions.

    Parameters
    ----------
    model : CoverageInteractionModel
        One of :class:`LinearCoverageInteraction`,
        :class:`PiecewiseLinearCoverageInteraction`, or
        :class:`PolynomialCoverageInteraction`.
    coverages : jax.Array
        Species coverages, shape ``(n_species,)``.

    Returns
    -------
    jax.Array
        Per-reaction lateral energy shift, shape ``(n_reactions,)``.
        All implementations are JAX-differentiable.
    """
    handler = _DISPATCH.get(type(model))
    if handler is None:
        raise TypeError(f"Unsupported coverage interaction model type: {type(model).__name__}")
    return handler(model, coverages)


@dataclass(frozen=True, slots=True)
class InteractionResponseParameters:
    """Parameters of the CatMAP-style response function ``F(theta_tot)``.

    Attributes
    ----------
    slope : float
        Slope of the linear part of the response function.
    cutoff : float
        Total-coverage cutoff below which the response vanishes.
    smoothing : float
        Half-width of the quadratic smoothing region around ``cutoff``.
    """

    slope: float = 1.0
    cutoff: float = 0.25
    smoothing: float = 0.05


_DEFAULT_RESPONSE_PARAMETERS: dict[ResponseFunctionName, InteractionResponseParameters] = {
    "linear": InteractionResponseParameters(slope=1.0, cutoff=0.0, smoothing=0.0),
    "piecewise_linear": InteractionResponseParameters(slope=1.0, cutoff=0.25, smoothing=0.0),
    "smooth_piecewise_linear": InteractionResponseParameters(
        slope=1.0, cutoff=0.25, smoothing=0.05
    ),
}

_RESPONSE_FUNCTION_NAMES = tuple(_DEFAULT_RESPONSE_PARAMETERS.keys())


def coverage_response_function(
    theta_tot: jax.Array,
    response: ResponseFunctionName = "smooth_piecewise_linear",
    parameters: InteractionResponseParameters | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate the CatMAP response function ``F(theta_tot)``.

    Mirrors ``catmap.functions.smooth_piecewise_linear``: the return value is
    the ratio ``C(theta_tot) / theta_tot`` of the piecewise-linear interaction
    energy to the total coverage, plus its first and second derivatives with
    respect to ``theta_tot``.  Named presets:

    - ``"linear"``: ``F = 1`` for ``theta_tot > 0`` (interaction energy linear
      in the coverage-weighted sum).
    - ``"piecewise_linear"``: ``F = slope * (theta_tot - cutoff) / theta_tot``
      for ``theta_tot > cutoff``, zero below (interaction energy piecewise
      linear in ``theta_tot``).
    - ``"smooth_piecewise_linear"``: quadratic smoothing of the cutoff over a
      window of width ``2 * smoothing``.

    The implementation is fully vectorized with ``jnp.where`` and is JAX
    differentiable.

    Parameters
    ----------
    theta_tot : jax.Array
        Total adsorbate coverage (scalar or array).
    response : str
        One of ``"linear"``, ``"piecewise_linear"``, ``"smooth_piecewise_linear"``.
    parameters : InteractionResponseParameters | None
        Overrides for ``slope`` / ``cutoff`` / ``smoothing``.  Defaults follow
        the CatMAP presets for the selected ``response``.

    Returns
    -------
    tuple[jax.Array, jax.Array, jax.Array]
        ``(F, dF/dtheta_tot, d2F/dtheta_tot**2)``, shape matching
        ``theta_tot``.
    """
    if response not in _DEFAULT_RESPONSE_PARAMETERS:
        raise ValueError(
            f"Unsupported response function {response!r}; expected one of {_RESPONSE_FUNCTION_NAMES}"
        )
    params = _DEFAULT_RESPONSE_PARAMETERS[response] if parameters is None else parameters
    slope = float(params.slope)
    cutoff = float(params.cutoff)
    smoothing = float(params.smoothing)

    x0 = cutoff - smoothing
    x1 = cutoff + smoothing
    width = x1 - x0
    safe_theta = jnp.maximum(theta_tot, jnp.finfo(float).tiny)
    alpha = slope / (2.0 * jnp.maximum(width, jnp.finfo(float).tiny))

    below = theta_tot <= x0
    smooth = (theta_tot > x0) & (theta_tot <= x1) & (width > 0.0)

    c0_smooth = alpha * (theta_tot - x0) ** 2 / safe_theta
    dc_smooth = alpha * (1.0 - (x0 / safe_theta) ** 2)
    d2c_smooth = 2.0 * alpha * x0**2 / safe_theta**3

    c0_above = slope * (theta_tot - cutoff) / safe_theta
    dc_above = slope * cutoff / safe_theta**2
    d2c_above = -2.0 * slope * cutoff / safe_theta**3

    c0 = jnp.where(below, 0.0, jnp.where(smooth, c0_smooth, c0_above))
    dc = jnp.where(below, 0.0, jnp.where(smooth, dc_smooth, dc_above))
    d2c = jnp.where(below, 0.0, jnp.where(smooth, d2c_smooth, d2c_above))
    return c0, dc, d2c


@dataclass(frozen=True, slots=True)
class SpeciesCoverageInteraction:
    """CatMAP first-order interactions acting on adsorbate binding energies.

    The adsorbate energy of species ``i`` becomes

    .. math::

        E_i(\\theta) = E_i^{(0)} + F(\\theta_\\mathrm{tot}) \\sum_j \\epsilon_{ij}
        \\,\\theta_j

    where ``matrix[i, j] = epsilon_ij`` is the CatMAP interaction parameter
    between adsorbates ``i`` and ``j`` and ``F`` is the response function of
    the total adsorbate coverage (``linear`` / ``piecewise_linear`` /
    ``smooth_piecewise_linear``, see :func:`coverage_response_function`).
    With the ``linear`` response this reduces to the CatMAP default
    ``E_i = E_0 + sum_j(epsilon_ij * theta_j)``.

    Matrix rows and columns for non-adsorbate species (gas, site) are
    conventionally zero; the caller masks both the input coverages and the
    returned shift to adsorbate species.

    Attributes
    ----------
    matrix : jax.Array
        Shape ``(n_species, n_species)``.  Element ``[i, j]`` is the
        interaction coefficient ``epsilon_ij``.
    response_function : str
        One of ``"linear"``, ``"piecewise_linear"``, ``"smooth_piecewise_linear"``.
    response_parameters : InteractionResponseParameters | None
        Optional response-function parameter overrides.
    """

    matrix: jax.Array  # (n_species, n_species)
    response_function: ResponseFunctionName = "linear"
    response_parameters: InteractionResponseParameters | None = None


@dataclass(frozen=True, slots=True)
class SecondOrderCoverageInteraction:
    """CatMAP second-order interactions acting on adsorbate binding energies.

    Follows the differential-energy form of
    ``catmap.thermodynamics.second_order_interactions`` for a single site
    (only the energy term; integral energies and Jacobians are not needed):

    .. math::

        E_k(\\theta) = E_k^{(0)} + F(\\theta_\\mathrm{tot})^2 \\sum_j \\epsilon_{kj}
        \\,\\theta_j + 2\\,F(\\theta_\\mathrm{tot})\\,F'(\\theta_\\mathrm{tot})
        \\sum_{l,m} \\epsilon_{lm}\\,\\theta_l\\,\\theta_m

    with ``theta_tot = 2 * sum_j(theta_j)`` per the CatMAP single-site
    convention.  The last term is the second-order (cross) contribution
    ``~ delta * theta_i * theta_j``; it is active whenever the response
    function has a nonzero derivative (e.g. ``piecewise_linear`` or
    ``smooth_piecewise_linear``).  With the ``linear`` response
    (``F = 1, F' = 0``) the model reduces exactly to the first-order form
    ``E_k = E_0 + sum_j(epsilon_kj * theta_j)``.

    Attributes
    ----------
    matrix : jax.Array
        Shape ``(n_species, n_species)``.  Element ``[l, m]`` is the
        interaction coefficient ``epsilon_lm``.
    response_function : str
        One of ``"linear"``, ``"piecewise_linear"``, ``"smooth_piecewise_linear"``.
        Defaults to ``"smooth_piecewise_linear"`` so the cross term is active
        when the model is enabled without further configuration.
    response_parameters : InteractionResponseParameters | None
        Optional response-function parameter overrides.
    """

    matrix: jax.Array  # (n_species, n_species)
    response_function: ResponseFunctionName = "smooth_piecewise_linear"
    response_parameters: InteractionResponseParameters | None = None


@dataclass(frozen=True, slots=True)
class PairwiseCoverageInteraction:
    """Bilinear (second-order, cross-site) adsorbate interaction.

    The per-species energy shift is quadratic in the coverages:

    .. math::

        E_i(\\theta) = E_i^{(0)} + \\theta_i \\sum_j \\epsilon_{ij} \\, \\theta_j

    so the pair term ``epsilon_ij * theta_i * theta_j`` couples sites
    ``i`` and ``j`` (cross-site interaction, CatMAP ``epsilon_ij`` style).
    Because the shift is already quadratic, it is a *second-order* term in the
    coverages independent of any response function; the CatMAP second-order
    model with a ``linear`` response reduces to this bilinear form on top of
    the first-order term.  Unlike
    :class:`SecondOrderCoverageInteraction` this model is applied **per
    species row** (no response-function averaging over pairs), which matches
    "one epsilon per (adsorbate, partner) pair" microkinetic setups.

    Attributes
    ----------
    matrix : jax.Array
        Shape ``(n_species, n_species)``.  Element ``[i, j]`` is the
        interaction coefficient ``epsilon_ij``.  Rows/columns of
        non-adsorbate species are conventionally zero.
    """

    matrix: jax.Array  # (n_species, n_species)


SpeciesCoverageInteractionModel = (
    SpeciesCoverageInteraction | SecondOrderCoverageInteraction | PairwiseCoverageInteraction
)


def _species_first_order_shift(
    model: SpeciesCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """First-order shift: ``F(theta_tot) * (matrix @ coverages)``."""
    theta_tot = jnp.sum(coverages)
    f, _, _ = coverage_response_function(
        theta_tot, model.response_function, model.response_parameters
    )
    return f * (model.matrix @ coverages)


def _second_order_species_shift(
    model: SecondOrderCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """Second-order shift: ``F**2 * (matrix @ theta) + 2 F dF * (theta^T matrix theta)``."""
    theta_tot = 2.0 * jnp.sum(coverages)
    f, df, _ = coverage_response_function(
        theta_tot, model.response_function, model.response_parameters
    )
    eps_theta = model.matrix @ coverages  # (n_species,)
    eps_theta_theta = coverages @ eps_theta  # scalar cross term sum_lm eps_lm theta_l theta_m
    return f**2 * eps_theta + 2.0 * f * df * eps_theta_theta


def _pairwise_species_shift(
    model: PairwiseCoverageInteraction,
    coverages: jax.Array,
) -> jax.Array:
    """Bilinear per-species shift ``theta_i * (matrix @ theta)_i``.

    Implemented with ``vmap`` across the interaction terms (one per species
    row), so the kernel is ``jit``- and ``vmap``-compatible and the gradient
    with respect to every ``epsilon_ij`` is exact.
    """

    def _row_shift(
        epsilon_row: jax.Array,
        theta_i: jax.Array,
        theta: jax.Array,
    ) -> jax.Array:
        return theta_i * (epsilon_row @ theta)

    return jax.vmap(_row_shift, in_axes=(0, 0, None))(model.matrix, coverages, coverages)


def pairwise_lateral_shift(
    epsilon: jax.Array,
    coverages: jax.Array,
) -> jax.Array:
    """Reaction-level bilinear cross-site lateral shift.

    .. math::

        \\Delta E_r(\\theta) = \\sum_{i,j} \\epsilon_{r i j} \\, \\theta_i \\,
        \\theta_j

    with ``epsilon`` of shape ``(n_reactions, n_species, n_species)``.  The
    interaction terms are summed with ``vmap`` across the reaction dimension
    (and, inside each reaction, across the species pairs), keeping the kernel
    fully vectorized.

    Parameters
    ----------
    epsilon : jax.Array
        Shape ``(n_reactions, n_species, n_species)``.  ``epsilon[r, i, j]``
        is the cross-site coefficient between species ``i`` and ``j`` for
        reaction ``r``.
    coverages : jax.Array
        Species coverages, shape ``(n_species,)``.

    Returns
    -------
    jax.Array
        Per-reaction lateral energy shift, shape ``(n_reactions,)``.
    """

    def _reaction_shift(epsilon_r: jax.Array, theta: jax.Array) -> jax.Array:
        return theta @ epsilon_r @ theta

    return jax.vmap(_reaction_shift, in_axes=(0, None))(epsilon, coverages)


_SPECIES_DISPATCH: dict[type[Any], Callable[..., jax.Array]] = {
    SpeciesCoverageInteraction: _species_first_order_shift,
    SecondOrderCoverageInteraction: _second_order_species_shift,
    PairwiseCoverageInteraction: _pairwise_species_shift,
}


def species_energy_shift(
    model: SpeciesCoverageInteractionModel,
    coverages: jax.Array,
) -> jax.Array:
    """Compute the per-species coverage energy shift.

    Parameters
    ----------
    model : SpeciesCoverageInteraction | SecondOrderCoverageInteraction | PairwiseCoverageInteraction
        Coverage interaction model acting on adsorbate energies.
    coverages : jax.Array
        Species coverages, shape ``(n_species,)``.  Callers integrating with a
        full network should pass an adsorbate-aligned vector (gas/site entries
        zero) so that ``theta_tot`` reflects adsorbate coverage only.

    Returns
    -------
    jax.Array
        Per-species energy shift, shape ``(n_species,)``.  JAX-differentiable
        and JIT-compatible.
    """
    handler = _SPECIES_DISPATCH.get(type(model))
    if handler is None:
        raise TypeError(
            f"Unsupported species coverage interaction model type: {type(model).__name__}"
        )
    return handler(model, coverages)
