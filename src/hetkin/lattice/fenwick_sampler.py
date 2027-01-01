"""Fenwick-tree propensity sampler for rejection-free lattice KMC."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import numpy as np


class FenwickTree:
    """Mutable non-negative weights with logarithmic update and sampling."""

    def __init__(self, weights: Iterable[float]) -> None:
        values = np.asarray(tuple(weights), dtype=np.float64)
        if values.ndim != 1:
            raise ValueError("weights must be one-dimensional")
        if np.any(~np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("weights must be finite and non-negative")
        self._values = values.copy()
        self._tree = np.zeros(values.size + 1, dtype=np.float64)
        self._rebuild()
        # Incremental ``+=`` deltas accumulate float64 roundoff into the tree
        # sums (drift ~ eps * sqrt(updates) relative), and the same sums drive
        # both sampling targets and waiting times, so the tree is rebuilt from
        # the authoritative ``_values`` array every ``size`` updates.  The
        # rebuild is O(n) once every n updates: amortized O(1) per update,
        # and deterministic, so identical update streams stay identical.
        self._updates_since_rebuild = 0

    def __len__(self) -> int:
        return int(self._values.size)

    @property
    def total(self) -> float:
        """Return the sum of all weights."""
        return self.prefix_sum(len(self))

    def value(self, index: int) -> float:
        """Return the weight at ``index``."""
        self._check_index(index)
        return float(self._values[index])

    def values(self) -> np.ndarray:
        """Return a copy of the current weights."""
        return cast(np.ndarray, self._values.copy())

    def prefix_sum(self, stop: int) -> float:
        """Return ``sum(weights[:stop])`` in logarithmic time."""
        if stop < 0 or stop > len(self):
            raise IndexError("prefix stop is outside the tree")
        result = 0.0
        cursor = int(stop)
        while cursor > 0:
            result += float(self._tree[cursor])
            cursor -= cursor & -cursor
        return result

    def update(self, index: int, weight: float) -> None:
        """Set one weight in logarithmic time."""
        self._check_index(index)
        value = float(weight)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("weight must be finite and non-negative")
        delta = value - float(self._values[index])
        self._values[index] = value
        self._add(index, delta)
        self._updates_since_rebuild += 1
        if self._updates_since_rebuild >= len(self):
            self._rebuild()

    def _rebuild(self) -> None:
        """Rebuild tree sums exactly from ``_values`` in O(n)."""
        self._tree[1 : len(self) + 1] = self._values
        for cursor in range(1, len(self) + 1):
            parent = cursor + (cursor & -cursor)
            if parent <= len(self):
                self._tree[parent] += self._tree[cursor]
        self._updates_since_rebuild = 0

    @classmethod
    def from_state(
        cls,
        values: Iterable[float],
        tree: Iterable[float],
        updates_since_rebuild: int,
    ) -> FenwickTree:
        """Restore a tree from a exact state snapshot (checkpoint/restart).

        Roundoff state is part of the sampling behaviour: two trees with
        equal weights but different accumulation history can legitimately
        make different draws at the same target, so checkpointed kernels
        must restore the accumulated arrays verbatim.
        """

        instance = cls(values)
        instance._tree = np.asarray(tuple(tree), dtype=np.float64).copy()
        if instance._tree.shape != (len(instance) + 1,):
            raise ValueError("tree snapshot shape does not match the weights")
        instance._updates_since_rebuild = int(updates_since_rebuild)
        return instance

    def sample(self, target: float) -> int:
        """Return the smallest index whose cumulative weight exceeds ``target``.

        ``target`` must lie in ``[0, total)``.  Zero-weight entries are never
        selected, including when ``target`` is exactly a cumulative boundary.
        """
        total = self.total
        value = float(target)
        if total <= 0.0:
            raise ValueError("cannot sample an empty or zero-total tree")
        if not np.isfinite(value) or value < 0.0 or value >= total:
            raise ValueError("target must satisfy 0 <= target < total")

        index = 0
        bit = 1 << (len(self).bit_length() - 1)
        while bit:
            next_index = index + bit
            if next_index <= len(self) and float(self._tree[next_index]) <= value:
                value -= float(self._tree[next_index])
                index = next_index
            bit >>= 1
        return index

    def _add(self, index: int, delta: float) -> None:
        cursor = index + 1
        while cursor <= len(self):
            self._tree[cursor] += delta
            cursor += cursor & -cursor

    def _check_index(self, index: int) -> None:
        if index < 0 or index >= len(self):
            raise IndexError("Fenwick index is outside the tree")


FenwickSampler = FenwickTree

__all__ = ["FenwickSampler", "FenwickTree"]
