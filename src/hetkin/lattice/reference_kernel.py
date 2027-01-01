"""Clear Python reference loop for compiled lattice KMC events."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .dependency_graph import DependencyGraph
from .event_catalog import EventCatalog, LatticeState
from .fenwick_sampler import FenwickTree
from .random_stream import RandomStream, RandomStreamState


@dataclass(frozen=True, slots=True)
class KMCEventRecord:
    """One accepted rejection-free KMC event."""

    step: int
    event_index: int
    time: float
    delta_time: float
    total_propensity: float
    random_counter: int


@dataclass(frozen=True, slots=True)
class ReferenceCheckpoint:
    """Complete restart state for :class:`ReferenceKMC`."""

    species: np.ndarray
    site_types: np.ndarray
    defects: np.ndarray
    subsurface: np.ndarray
    random_stream: RandomStreamState
    time: float
    event_count: int
    event_counts: np.ndarray
    sampler_tree: np.ndarray | None = None
    sampler_updates_since_rebuild: int | None = None


class ReferenceKMC:
    """Correctness-first event loop with incremental propensity maintenance."""

    backend_name = "python_reference"

    def __init__(
        self,
        catalog: EventCatalog,
        initial_state: LatticeState,
        rate_parameters: np.ndarray | list[float] | tuple[float, ...],
        *,
        temperature_k: float,
        seed: int = 0,
        replica_id: int = 0,
        counter: int = 0,
    ) -> None:
        if initial_state.species.size != catalog.n_sites:
            raise ValueError("initial state size must match the event catalog")
        if temperature_k <= 0.0:
            raise ValueError("temperature_k must be positive")
        self.catalog = catalog
        self.state = initial_state.copy()
        self.rate_parameters = np.asarray(rate_parameters, dtype=np.float64).copy()
        self.temperature_k = float(temperature_k)
        self.random_stream = RandomStream(seed, replica_id, counter)
        self.dependency_graph = DependencyGraph.from_catalog(catalog)
        self.propensities = np.asarray(
            [self._evaluate(index) for index in range(len(catalog))], dtype=np.float64
        )
        self.sampler = FenwickTree(self.propensities)
        self.time = 0.0
        self.event_count = 0
        self.event_counts = np.zeros(len(catalog), dtype=np.int64)
        self.last_updated_event_indices: tuple[int, ...] = tuple(range(len(catalog)))

    def step(self) -> KMCEventRecord | None:
        """Execute one event, or return ``None`` when no event is enabled."""
        total = self.sampler.total
        if total <= 0.0:
            return None
        selection = self.random_stream.random()
        waiting = self.random_stream.random()
        event_index = self.sampler.sample(selection * total)
        if self.propensities[event_index] <= 0.0:
            # Extreme rate-scale roundoff in incremental Fenwick sums can land
            # on a disabled zero-propensity event; rebuild from authoritative
            # propensities and resample with the same uniform draw.
            self.sampler._rebuild()
            total = self.sampler.total
            if total <= 0.0:
                return None
            event_index = self.sampler.sample(selection * total)
            if self.propensities[event_index] <= 0.0:
                positive = np.flatnonzero(self.propensities > 0.0)
                if positive.size == 0:
                    return None
                event_index = int(positive[0])
        delta_time = -math.log(waiting) / total
        changed_sites = self.catalog.apply(event_index, self.state)
        self.last_updated_event_indices = self.dependency_graph.update_propensities(
            changed_sites,
            self.propensities,
            self.sampler,
            self._evaluate,
        )
        self.time += delta_time
        self.event_count += 1
        self.event_counts[event_index] += 1
        return KMCEventRecord(
            step=self.event_count,
            event_index=event_index,
            time=self.time,
            delta_time=delta_time,
            total_propensity=total,
            random_counter=self.random_stream.counter,
        )

    def run(self, steps: int) -> list[KMCEventRecord]:
        """Run at most ``steps`` accepted events."""
        if steps < 0:
            raise ValueError("steps must be non-negative")
        records: list[KMCEventRecord] = []
        for _ in range(steps):
            record = self.step()
            if record is None:
                break
            records.append(record)
        return records

    def checkpoint(self) -> ReferenceCheckpoint:
        """Capture exact event-loop and stream state."""
        return ReferenceCheckpoint(
            species=self.state.species.copy(),
            site_types=self.state.site_types.copy(),
            defects=self.state.defects.copy(),
            subsurface=self.state.subsurface.copy(),
            random_stream=self.random_stream.checkpoint(),
            time=self.time,
            event_count=self.event_count,
            event_counts=self.event_counts.copy(),
            # Roundoff state is part of the sampling behaviour: the exact
            # accumulated tree arrays must restart verbatim or a checkpoint
            # restore can make different draws than uninterrupted running.
            sampler_tree=self.sampler._tree.copy(),
            sampler_updates_since_rebuild=self.sampler._updates_since_rebuild,
        )

    def restore(self, checkpoint: ReferenceCheckpoint) -> None:
        """Restore a compatible checkpoint in place."""
        if checkpoint.species.shape != (self.catalog.n_sites,):
            raise ValueError("checkpoint lattice size does not match the catalog")
        self.state = LatticeState(
            checkpoint.species,
            checkpoint.site_types,
            checkpoint.defects,
            checkpoint.subsurface,
        )
        self.random_stream.restore(checkpoint.random_stream)
        self.time = float(checkpoint.time)
        self.event_count = int(checkpoint.event_count)
        if checkpoint.event_counts.shape != (len(self.catalog),):
            raise ValueError("checkpoint event counts do not match the catalog")
        self.event_counts = checkpoint.event_counts.astype(np.int64, copy=True)
        self.propensities = np.asarray(
            [self._evaluate(index) for index in range(len(self.catalog))], dtype=np.float64
        )
        if (
            checkpoint.sampler_tree is not None
            and checkpoint.sampler_updates_since_rebuild is not None
        ):
            self.sampler = FenwickTree.from_state(
                self.propensities,
                checkpoint.sampler_tree,
                checkpoint.sampler_updates_since_rebuild,
            )
        else:  # legacy checkpoints: exact roundoff state unavailable
            self.sampler = FenwickTree(self.propensities)
        self.last_updated_event_indices = tuple(range(len(self.catalog)))

    def _evaluate(self, event_index: int) -> float:
        return self.catalog.propensity(
            event_index,
            self.state,
            self.rate_parameters,
            self.temperature_k,
        )


PythonReferenceKMC = ReferenceKMC
ReferenceKernel = ReferenceKMC

__all__ = [
    "KMCEventRecord",
    "PythonReferenceKMC",
    "ReferenceCheckpoint",
    "ReferenceKMC",
    "ReferenceKernel",
]
