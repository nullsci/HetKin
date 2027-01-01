#!/usr/bin/env python3
"""Per-site-type turnover frequency analysis for lattice KMC.

**Experimental.**  Decomposes the total event rate of a KMC run by site type
and coordination number, following the Zacros/MonteCoffee convention of
reporting activity per site class rather than per lattice cell.

Given an :class:`~hetkin.lattice.traces.EventHistory` recorded from a KMC
run, this module counts events per ``(site type, coordination)`` class and
converts the counts into site-normalized turnover frequencies:

    TOF(type, coord) = n_events(type, coord) / (time_span * n_sites(type, coord))

The per-class counting and the count-to-TOF conversion are pure JAX
functions; the conversion is ``jax.vmap``-ed across site-type classes.

Both single-type lattices (:class:`~hetkin.lattice.geometry.Lattice`, one class
labeled by the site token) and multi-type lattices
(:class:`~hetkin.lattice.geometry.MultiSiteLattice`) are supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC
    from hetkin.lattice.traces import EventHistory

__all__ = [
    "SiteTypeTOF",
    "count_events_by_site_type",
    "per_site_type_tof",
]


@dataclass(frozen=True, slots=True)
class SiteTypeTOF:
    """TOF of one (site type, coordination) class.

    Attributes
    ----------
    site_type:
        Site-type label (``kmc.site_token`` for single-type lattices).
    coordination:
        Number of valid lattice neighbors of the sites in this class.
    n_sites:
        Number of lattice sites in this class.
    n_events:
        Number of recorded events touching a site of this class.
    tof:
        ``n_events / (time_span * n_sites)`` — events per site per second.
    event_counts:
        Per-mechanism-step event counts (label -> count).
    tof_per_step:
        Per-mechanism-step site-normalized rates (label -> events/site/s).
    """

    site_type: str
    coordination: int
    n_sites: int
    n_events: int
    tof: float
    event_counts: dict[str, int]
    tof_per_step: dict[str, float]


def _site_type_metadata(
    kmc: EventDrivenKMC,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    """Return (type_codes, coordinations, type_labels, n_sites_by_type)."""
    from hetkin.lattice.geometry import MultiSiteLattice

    if isinstance(kmc.lattice, MultiSiteLattice):
        type_codes = np.asarray(kmc.lattice.site_type_codes, dtype=np.int32)
        type_to_code = kmc.lattice.type_to_code
        labels = tuple(label for label, _ in sorted(type_to_code.items(), key=lambda kv: kv[1]))
    else:
        type_codes = np.zeros(kmc.lattice.size, dtype=np.int32)
        labels = (kmc.site_token,)
    neighbor_matrix = np.asarray(kmc.lattice.neighbor_matrix, dtype=np.int32)
    coordinations = (neighbor_matrix >= 0).sum(axis=1).astype(np.int32)
    n_sites_by_type = np.bincount(type_codes, minlength=len(labels)).astype(np.int32)
    return type_codes, coordinations, labels, n_sites_by_type


def _count_class_matrix(
    sites: jax.Array,
    type_codes: jax.Array,
    coordinations: jax.Array,
    n_types: int,
    max_coord: int,
) -> jax.Array:
    """Count event-site participations per (type, coordination) class.

    ``sites`` is the padded ``(n_events, max_arity)`` array from an event
    history; padded (``-1``) entries are masked out.  Returns an int32 matrix
    of shape ``(n_types, max_coord + 1)``.
    """
    mask = sites >= 0
    safe = jnp.maximum(sites, 0)
    type_of_site = type_codes[safe]
    coord_of_site = coordinations[safe]
    counts = jnp.zeros((n_types, max_coord + 1), dtype=jnp.int32)
    counts = counts.at[type_of_site, coord_of_site].add(mask.astype(jnp.int32))
    return counts


def count_events_by_site_type(
    kmc: EventDrivenKMC, history: EventHistory
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Count event participations per (site type, coordination) class.

    Each site touched by an event contributes once (two-site events count
    for both participants).  Returns ``(counts, coordinations, labels)``
    where ``counts`` has shape ``(n_types, max_coord + 1)``, ``coordinations``
    holds the coordination of each site type (per-class), and ``labels`` are
    the site-type labels in code order.
    """
    type_codes, coordinations, labels, _ = _site_type_metadata(kmc)
    max_coord = int(coordinations.max())
    sites = jnp.asarray(history.sites, dtype=jnp.int32)
    counts = _count_class_matrix(
        sites,
        jnp.asarray(type_codes, dtype=jnp.int32),
        jnp.asarray(coordinations, dtype=jnp.int32),
        len(labels),
        max_coord,
    )
    # Coordination of each class: every site of a given type shares the same
    # coordination in a periodic lattice, so the class coordinate is the
    # type's first site coordination.
    class_coords = np.zeros(len(labels), dtype=np.int32)
    for code in range(len(labels)):
        sites_of_type = np.flatnonzero(type_codes == code)
        if sites_of_type.size:
            class_coords[code] = int(coordinations[sites_of_type[0]])
    return np.asarray(counts, dtype=np.int32), class_coords, labels


def _tof_from_counts_vmapped(
    counts_matrix: jax.Array,
    n_sites_by_type: jax.Array,
    time_span: float,
) -> jax.Array:
    """Convert a (type, coord) count matrix into per-class TOFs.

    The conversion is applied per class row with ``jax.vmap``: the rate
    ``n_events / (time_span * n_sites)`` is parallel across site types.
    """

    def per_row(count_row: jax.Array, n_sites: jax.Array) -> jax.Array:
        denom = jnp.maximum(jnp.asarray(n_sites, dtype=float) * time_span, 1.0e-300)
        return count_row.astype(float) / denom

    return jax.vmap(per_row)(counts_matrix, n_sites_by_type)


def per_site_type_tof(
    kmc: EventDrivenKMC,
    history: EventHistory,
    *,
    time_span: float | None = None,
) -> dict[tuple[str, int], SiteTypeTOF]:
    """Per-(site type, coordination) TOF decomposition of an event history.

    Parameters
    ----------
    kmc:
        The KMC instance the history was recorded from.
    history:
        :class:`~hetkin.lattice.traces.EventHistory` recorded from ``kmc``.
    time_span:
        Simulation time span (s) to normalize by; defaults to
        ``history.duration`` (first to last event time).

    Returns
    -------
    Dict mapping ``(site_type_label, coordination)`` to a
    :class:`SiteTypeTOF` result.  Only classes with at least one site are
    present; classes with zero recorded events carry ``tof == 0``.
    """
    from hetkin.lattice.traces import EventHistory

    if not isinstance(history, EventHistory):
        raise TypeError("history must be an EventHistory")
    time_span = float(history.duration) if time_span is None else float(time_span)
    if time_span < 0.0:
        raise ValueError(f"time_span must be >= 0, got {time_span}")

    type_codes, coordinations, labels, n_sites_by_type = _site_type_metadata(kmc)
    max_coord = int(coordinations.max())
    sites = jnp.asarray(history.sites, dtype=jnp.int32)
    total_counts = np.asarray(
        _count_class_matrix(
            sites,
            jnp.asarray(type_codes, dtype=jnp.int32),
            jnp.asarray(coordinations, dtype=jnp.int32),
            len(labels),
            max_coord,
        ),
        dtype=np.int32,
    )

    # Per-step counts per class (step index -> (n_types, max_coord + 1)).
    per_step_counts: list[np.ndarray] = []
    for j in range(len(kmc.mechanism)):
        mask = history.step_indices == j
        if mask.any():
            per_step_counts.append(
                np.asarray(
                    _count_class_matrix(
                        sites[mask],
                        jnp.asarray(type_codes, dtype=jnp.int32),
                        jnp.asarray(coordinations, dtype=jnp.int32),
                        len(labels),
                        max_coord,
                    ),
                    dtype=np.int32,
                )
            )
        else:
            per_step_counts.append(np.zeros((len(labels), max_coord + 1), dtype=np.int32))

    tof_matrix = np.asarray(
        _tof_from_counts_vmapped(
            jnp.asarray(total_counts, dtype=jnp.int32),
            jnp.asarray(n_sites_by_type, dtype=jnp.int32),
            max(time_span, 1.0e-12),
        ),
        dtype=np.float64,
    )

    results: dict[tuple[str, int], SiteTypeTOF] = {}
    for code, label in enumerate(labels):
        sites_of_type = np.flatnonzero(type_codes == code)
        if not sites_of_type.size:
            continue
        coord = int(coordinations[sites_of_type[0]])
        n_sites = int(n_sites_by_type[code])
        event_counts = {
            step.label: int(per_step_counts[j][code, coord]) for j, step in enumerate(kmc.mechanism)
        }
        tof_per_step = {
            step.label: (
                float(per_step_counts[j][code, coord] / (n_sites * time_span))
                if time_span > 0.0
                else float("nan")
            )
            for j, step in enumerate(kmc.mechanism)
        }
        results[(label, coord)] = SiteTypeTOF(
            site_type=label,
            coordination=coord,
            n_sites=n_sites,
            n_events=int(total_counts[code, coord]),
            tof=float(tof_matrix[code, coord]),
            event_counts=event_counts,
            tof_per_step=tof_per_step,
        )
    return results
