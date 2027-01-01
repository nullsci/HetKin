"""Counter-based random stream for reproducible lattice KMC backends."""

from __future__ import annotations

from dataclasses import dataclass

_MASK_64 = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
_REPLICA_MIX = 0xD2B74407B1CE6E93
_TWO_POW_53 = float(1 << 53)


def random_uint64(seed: int, replica_id: int, counter: int) -> int:
    """Return one deterministic unsigned 64-bit value.

    The implementation is a keyed SplitMix64 permutation.  It has no mutable
    library-global state and uses only integer operations available in Python
    and Numba.
    """
    if counter < 0:
        raise ValueError("counter must be non-negative")
    value = (
        (int(seed) & _MASK_64)
        ^ (((int(replica_id) + 1) * _REPLICA_MIX) & _MASK_64)
        ^ (((int(counter) + 1) * _GOLDEN_GAMMA) & _MASK_64)
    )
    value = (value + _GOLDEN_GAMMA) & _MASK_64
    value = ((value ^ (value >> 30)) * _MIX_A) & _MASK_64
    value = ((value ^ (value >> 27)) * _MIX_B) & _MASK_64
    return (value ^ (value >> 31)) & _MASK_64


def random_float64(seed: int, replica_id: int, counter: int) -> float:
    """Return a deterministic value strictly inside the interval ``(0, 1)``."""
    bits = random_uint64(seed, replica_id, counter)
    return ((bits >> 11) + 0.5) / _TWO_POW_53


@dataclass(frozen=True, slots=True)
class RandomStreamState:
    """Serializable state of a :class:`RandomStream`."""

    seed: int
    replica_id: int
    counter: int


class RandomStream:
    """Auditable counter-based random stream.

    ``seed`` selects a study, ``replica_id`` creates an independent keyed
    stream, and ``counter`` identifies the next value.  Saving those three
    integers is sufficient for exact checkpoint/restart.
    """

    def __init__(self, seed: int, replica_id: int = 0, counter: int = 0) -> None:
        if counter < 0:
            raise ValueError("counter must be non-negative")
        self.seed = int(seed)
        self.replica_id = int(replica_id)
        self.counter = int(counter)

    def random(self) -> float:
        """Return the next uniform value and increment the counter."""
        value = random_float64(self.seed, self.replica_id, self.counter)
        self.counter += 1
        return value

    def values(self, count: int) -> tuple[float, ...]:
        """Return ``count`` values in stream order."""
        if count < 0:
            raise ValueError("count must be non-negative")
        return tuple(self.random() for _ in range(count))

    def checkpoint(self) -> RandomStreamState:
        """Return immutable checkpoint state for the next draw."""
        return RandomStreamState(self.seed, self.replica_id, self.counter)

    @classmethod
    def from_checkpoint(cls, state: RandomStreamState) -> RandomStream:
        """Restore a stream from :meth:`checkpoint` output."""
        return cls(state.seed, state.replica_id, state.counter)

    def restore(self, state: RandomStreamState) -> None:
        """Restore this instance in place."""
        self.seed = int(state.seed)
        self.replica_id = int(state.replica_id)
        self.counter = int(state.counter)


__all__ = [
    "RandomStream",
    "RandomStreamState",
    "random_float64",
    "random_uint64",
]
