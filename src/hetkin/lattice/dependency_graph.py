"""Site-to-event dependency graph for incremental propensity updates."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .event_catalog import EventCatalog
from .fenwick_sampler import FenwickTree


class DependencyGraph:
    """Map changed lattice sites to event propensities that depend on them."""

    def __init__(self, n_sites: int, site_to_events: tuple[tuple[int, ...], ...]) -> None:
        if len(site_to_events) != n_sites:
            raise ValueError("site_to_events length must equal n_sites")
        self.n_sites = int(n_sites)
        self.site_to_events = site_to_events

    @classmethod
    def from_catalog(cls, catalog: EventCatalog) -> DependencyGraph:
        """Build the reverse dependency index from a compiled catalog."""
        buckets: list[set[int]] = [set() for _ in range(catalog.n_sites)]
        for event_index, sites in enumerate(catalog.dependency_sites):
            for site in sites:
                buckets[site].add(event_index)
        return cls(
            catalog.n_sites,
            tuple(tuple(sorted(event_indices)) for event_indices in buckets),
        )

    def affected_events(self, changed_sites: Iterable[int]) -> tuple[int, ...]:
        """Return sorted unique event indices affected by ``changed_sites``."""
        affected: set[int] = set()
        for raw_site in changed_sites:
            site = int(raw_site)
            if site < 0 or site >= self.n_sites:
                raise IndexError("changed site is outside the lattice")
            affected.update(self.site_to_events[site])
        return tuple(sorted(affected))

    def update_propensities(
        self,
        changed_sites: Iterable[int],
        propensities: np.ndarray,
        sampler: FenwickTree,
        evaluate: Callable[[int], float],
    ) -> tuple[int, ...]:
        """Recompute only dependent propensities and update the Fenwick tree."""
        event_indices = self.affected_events(changed_sites)
        for event_index in event_indices:
            value = float(evaluate(event_index))
            propensities[event_index] = value
            sampler.update(event_index, value)
        return event_indices


__all__ = ["DependencyGraph"]
