#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: KMC time-acceleration helpers — quasi-equilibrium detection and rate rescaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import jax

# Spellings accepted by the published problem-v0.2 JSON contract but backed by
# no implementation.  Selecting one on
# :class:`~hetkin.lattice.models.AcceleratedKMC` fails closed with an explicit
# ``ValueError`` at configuration time (an earlier prototype produced silently
# wrong trajectories, so the code was removed rather than kept behind a
# working-sounding API).
RESERVED_STRATEGIES: frozenset[str] = frozenset({"superbasin", "tau_leaping"})


class AccelerationStrategy(str, Enum):
    """KMC acceleration strategy identifiers.

    ``NONE`` and ``RATE_RESCALING`` are the implemented strategies;
    ``RATE_RESCALING`` is provided by
    :meth:`~hetkin.lattice.models.AcceleratedKMC.run_accelerated`.
    ``SUPERBASIN`` and ``TAU_LEAPING`` exist only so the reserved schema
    spellings can round-trip through this enum; they have no implementation
    and cannot be selected at run time.
    """

    NONE = "none"
    SUPERBASIN = "superbasin"
    RATE_RESCALING = "rate_rescaling"
    TAU_LEAPING = "tau_leaping"


@dataclass(frozen=True, slots=True)
class RateRescalingConfig:
    """Configuration for Zacros-style rate constant rescaling.

    Parameters
    ----------
    detection_window:
        Number of KMC events over which to accumulate forward/reverse counts
        before testing for quasi-equilibration.
    min_events_per_step:
        Minimum number of forward events required before a reaction pair is
        considered for equilibration detection.
    equilibration_threshold:
        A reaction pair is declared quasi-equilibrated when
        ``|n_fwd - n_rev| / (n_fwd + n_rev) < threshold``.
    max_rescale_factor:
        Upper bound on the rescaling factor applied to both forward and reverse
        rate constants.  Prevents excessive rate suppression.
    """

    detection_window: int = 10_000
    min_events_per_step: int = 50
    equilibration_threshold: float = 0.05
    max_rescale_factor: float = 1e6


def detect_quasi_equilibrated_pairs(
    fwd_counts: dict[int, int],
    rev_counts: dict[int, int],
    *,
    n_steps: int,
    min_events: int,
    threshold: float,
) -> frozenset[int]:
    """Identify mechanism-step indices whose forward/reverse counts are balanced.

    A pair is quasi-equilibrated when both:
    1. ``n_fwd >= min_events`` (sufficient statistics)
    2. ``|n_fwd - n_rev| / (n_fwd + n_rev) < threshold``

    Parameters
    ----------
    fwd_counts, rev_counts:
        Per-step event counts accumulated over a detection window.
    n_steps:
        Total number of mechanism steps.
    min_events:
        Minimum forward events required before a step is eligible.
    threshold:
        Equilibration threshold (see class docstring).

    Returns
    -------
    Frozen set of quasi-equilibrated mechanism-step indices.
    """
    equilibrated: set[int] = set()
    for i in range(n_steps):
        fwd = fwd_counts.get(i, 0)
        rev = rev_counts.get(i, 0)
        total = fwd + rev
        if fwd < min_events or total == 0:
            continue
        imbalance = abs(fwd - rev) / total
        if imbalance < threshold:
            equilibrated.add(i)
    return frozenset(equilibrated)


def compute_rescale_factors(
    fwd_counts: dict[int, int],
    rev_counts: dict[int, int],
    equilibrated: frozenset[int],
    *,
    max_factor: float,
) -> dict[int, float]:
    """Compute per-step rescaling factors for quasi-equilibrated pairs.

    For each equilibrated step the rescaling factor is
    ``min((n_fwd + n_rev) / 2, max_factor)`` — both forward and reverse rates
    are divided by this factor so that ``K_eq = k_fwd / k_rev`` is preserved
    exactly while the absolute rate is reduced.

    Parameters
    ----------
    fwd_counts, rev_counts:
        Event counts over the detection window.
    equilibrated:
        Set of quasi-equilibrated step indices.
    max_factor:
        Upper bound on any single rescaling factor.

    Returns
    -------
    Dict mapping step index to its rescaling factor (>= 1.0).
    """
    factors: dict[int, float] = {}
    for idx in equilibrated:
        fwd = fwd_counts.get(idx, 0)
        rev = rev_counts.get(idx, 0)
        total = fwd + rev
        factor = min(float(total) / 2.0, max_factor)
        factors[idx] = max(factor, 1.0)
    return factors


def apply_rate_rescaling(
    base_rates: jax.Array,
    step_slot_ranges: list[tuple[int, int]],
    rescale_factors: dict[int, float],
) -> jax.Array:
    """Return rescaled base rates array.

    Each event slot belonging to a rescaled mechanism step has its base rate
    divided by the corresponding factor.  Non-equilibrated steps keep their
    original rates.

    Parameters
    ----------
    base_rates:
        Original per-slot base rates (1D JAX array).
    step_slot_ranges:
        List of ``(start, end)`` index pairs mapping mechanism steps to
        contiguous event-slot ranges.
    rescale_factors:
        Output of :func:`compute_rescale_factors`.

    Returns
    -------
    New rates array with rescaled values.
    """
    rates = base_rates
    for step_idx, factor in rescale_factors.items():
        if factor <= 1.0:
            continue
        start, end = step_slot_ranges[step_idx]
        inv_factor = 1.0 / factor
        rates = rates.at[start:end].multiply(inv_factor)
    return rates
