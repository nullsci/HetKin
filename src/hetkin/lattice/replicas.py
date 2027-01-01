#!/usr/bin/env python3
"""Multi-seed lattice helpers (sequential driver; analysis uses ``convergence.batch_means_*``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .engine import EventDrivenKMC


def run_lattice_replica_snapshots(
    factory: Callable[[int], EventDrivenKMC],
    seeds: Sequence[int],
    *,
    steps: int,
    snapshot_every: int = 1,
) -> list[tuple[int, object, object]]:
    """Run ``factory(seed)`` for each seed and collect ``run_with_snapshots`` outputs.

    Returns a list of ``(seed, times, snapshots)`` tuples preserving JAX arrays for
    downstream ``device_get``/NumPy conversion.
    """

    rows: list[tuple[int, object, object]] = []
    for raw_seed in seeds:
        seed = int(raw_seed)
        model = factory(seed)
        times, snapshots = model.run_with_snapshots(
            steps=int(steps),
            snapshot_every=int(snapshot_every),
        )
        rows.append((seed, times, snapshots))
    return rows


__all__ = ["run_lattice_replica_snapshots"]
