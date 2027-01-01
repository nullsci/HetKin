#!/usr/bin/env python3
"""Lattice geometry, multi-site unit cells, and cluster-expansion definitions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .engine import EventDrivenKMC


def _as_int(value: Any) -> int:
    """Convert a validated scalar to ``int`` while preserving conversion failures."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise


def _as_float(value: Any) -> float:
    """Convert a validated scalar to ``float`` while preserving conversion failures."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise


class _PatternNodeLike(Protocol):
    index: int
    species: int
    site_type: int | None
    role: str


class _ReactionPatternLike(Protocol):
    reactant_nodes: tuple[_PatternNodeLike, ...]
    product_species: tuple[int, ...]

    @property
    def all_nodes(self) -> tuple[_PatternNodeLike, ...]: ...

    @property
    def arity(self) -> int: ...


class ActivationEnergyHook(Protocol):
    """Pluggable additive activation-energy modifier for lattice KMC.

    ``EventDrivenKMC.set_activation_energy_hook`` accepts any object
    implementing ``barrier_modifier(state, kmc)``.  The returned per-event
    modifier (in eV) is *added* to each event slot's effective activation
    energy at the step-rate computation site; the KMC event loop itself is
    never touched.  A no-op hook returns zeros and reproduces the default
    rates bit-for-bit.

    Implementations must be traceable (pure JAX ops) because the hook is
    applied inside rate evaluation, which may run under ``jax.jit``.
    """

    def barrier_modifier(
        self,
        state: jax.Array,
        kmc: EventDrivenKMC,
    ) -> jax.Array:
        """Return a per-event-slot barrier modifier in eV.

        The vector must have the same length as the full KMC rate vector
        (classic slots followed by pattern-event slots).
        """
        ...


class Lattice:
    """Periodic N-dimensional lattice with precomputed neighbor slots.

    Supports 1D, 2D, and 3D lattices.  The original ``size_x``/``size_y``
    keyword interface is preserved for backward compatibility; new code
    should prefer the ``shape`` keyword.
    """

    def __init__(
        self,
        *,
        size_x: int | None = None,
        size_y: int | None = None,
        size_z: int | None = None,
        shape: tuple[int, ...] | None = None,
        lattice_type: str = "rectangular",
    ) -> None:
        self.shape: tuple[int, ...]
        if shape is not None:
            self.shape = tuple(_as_int(d) for d in shape)
        elif size_x is not None and size_y is not None and size_z is not None:
            self.shape = (_as_int(size_x), _as_int(size_y), _as_int(size_z))
        elif size_x is not None and size_y is not None:
            self.shape = (_as_int(size_x), _as_int(size_y))
        elif size_x is not None:
            self.shape = (_as_int(size_x),)
        else:
            raise TypeError("Lattice requires either 'shape' or at least 'size_x' and 'size_y'")
        if not self.shape:
            raise ValueError("Lattice shape must not be empty")
        for i, d in enumerate(self.shape):
            if d <= 0:
                raise ValueError(f"Lattice shape axis {i} must be > 0, got {d}")

        self.ndim = len(self.shape)
        # Backward-compatible attributes
        self.size_x = self.shape[0]
        self.size_y = next(iter(self.shape[1:]), 1)
        self.lattice_type = lattice_type.lower()
        self._neighbors_py = tuple(self._build_neighbors())
        self.neighbor_matrix = jnp.asarray(self._neighbors_py, dtype=jnp.int32)

    @property
    def size(self) -> int:
        result = 1
        for d in self.shape:
            result *= d
        return result

    @property
    def coordination_number(self) -> int:
        return len(self._neighbors_py[0]) if self._neighbors_py else 0

    def _coords(self, index: int) -> tuple[int, ...]:
        """Convert flat index to N-D coordinates (row-major with dim-0 fastest)."""
        coords: list[int] = []
        remaining = index
        for dim_size in self.shape:
            coords.append(remaining % dim_size)
            remaining //= dim_size
        return tuple(coords)

    def _index(self, *coords: int) -> int:
        """Convert N-D coordinates to flat index with periodic wrapping."""
        flat = 0
        stride = 1
        for coord, dim_size in zip(coords, self.shape, strict=True):
            flat += (coord % dim_size) * stride
            stride *= dim_size
        return flat

    def _neighbor_offsets(self) -> tuple[tuple[int, ...], ...]:
        if self.ndim == 1:
            if self.lattice_type == "rectangular":
                return ((-1,), (1,))
            raise ValueError(f"lattice_type {self.lattice_type!r} is not supported for 1D lattices")
        if self.ndim == 2:
            if self.lattice_type == "hexagonal":
                return ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))
            if self.lattice_type == "triangular":
                return ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1))
            if self.lattice_type in {"rectangular", "simple_cubic"}:
                return ((-1, 0), (1, 0), (0, -1), (0, 1))
            raise ValueError(f"lattice_type {self.lattice_type!r} is not supported for 2D lattices")
        if self.ndim == 3:
            if self.lattice_type in {"rectangular", "simple_cubic"}:
                return (
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                )
            if self.lattice_type == "fcc":
                # 12 nearest neighbors in FCC on a simple cubic grid
                return (
                    (1, 1, 0),
                    (-1, -1, 0),
                    (1, -1, 0),
                    (-1, 1, 0),
                    (1, 0, 1),
                    (-1, 0, -1),
                    (1, 0, -1),
                    (-1, 0, 1),
                    (0, 1, 1),
                    (0, -1, -1),
                    (0, 1, -1),
                    (0, -1, 1),
                )
            if self.lattice_type == "bcc":
                # 8 nearest neighbors in BCC on a simple cubic grid
                return (
                    (1, 1, 1),
                    (-1, -1, -1),
                    (1, 1, -1),
                    (-1, -1, 1),
                    (1, -1, 1),
                    (-1, 1, -1),
                    (1, -1, -1),
                    (-1, 1, 1),
                )
            raise ValueError(f"lattice_type {self.lattice_type!r} is not supported for 3D lattices")
        # General N-D: axis-aligned nearest neighbors
        offsets: list[tuple[int, ...]] = []
        for axis in range(self.ndim):
            for delta in (-1, 1):
                offset = [0] * self.ndim
                offset[axis] = delta
                offsets.append(tuple(offset))
        return tuple(offsets)

    def _build_neighbors(self) -> list[tuple[int, ...]]:
        offsets = self._neighbor_offsets()
        neighbors: list[tuple[int, ...]] = []
        for index in range(self.size):
            c = self._coords(index)
            neighbors.append(
                tuple(
                    self._index(*(ci + di for ci, di in zip(c, offset, strict=True)))
                    for offset in offsets
                )
            )
        return neighbors

    def get_neighbors(self, index: int) -> list[int]:
        return list(self._neighbors_py[index])

    def get_neighbors_at_shell(self, index: int, shell: int) -> list[int]:
        """Get neighbors at exactly the given shell distance via BFS.

        Parameters
        ----------
        index:
            Source site index.
        shell:
            Shell distance (1 = nearest neighbor, 2 = next-nearest, etc.).
        """
        from hetkin.lattice.cluster_expansion import get_neighbors_at_shell

        return get_neighbors_at_shell(self, index, shell)

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def chain(cls, n: int) -> Lattice:
        """1D periodic chain with *n* sites."""
        return cls(shape=(n,))

    @classmethod
    def simple_cubic(cls, nx: int, ny: int, nz: int) -> Lattice:
        """3D simple-cubic lattice."""
        return cls(shape=(nx, ny, nz), lattice_type="rectangular")


@dataclass(frozen=True, slots=True)
class SiteDefinition:
    """One inequivalent site type in a multi-site unit cell.

    Parameters
    ----------
    site_type:
        Human-readable label (e.g. ``"cus"``, ``"brg"``).
    fractional_coords:
        Position within the unit cell in fractional coordinates.
        Length must match the dimensionality of the lattice (2D or 3D).
    """

    site_type: str
    fractional_coords: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Cluster:
    """N-body lateral interaction cluster.

    Parameters
    ----------
    species:
        Adsorbate tokens involved in the interaction (e.g. ``("CO*", "O*")``).
    site_types:
        Optional site-type constraint per participant.  ``None`` means any site.
    neighbor_shell:
        1 = nearest neighbours, 2 = next-nearest, …
    energy_ev:
        Interaction energy in eV (positive = repulsive).
    multiplicity:
        Symmetry multiplicity (used when the cluster is not self-symmetric).
    """

    species: tuple[str, ...]
    site_types: tuple[str | None, ...] | None = None
    neighbor_shell: int = 1
    energy_ev: float = 0.0
    multiplicity: int = 1


@dataclass(slots=True)
class ClusterExpansion:
    """Lateral interaction model for the KMC propensity.

    Accepts the original ``pair_energies`` dict (backward compatible) and/or
    a tuple of ``Cluster`` objects for multi-body interactions.  When building
    the pair-energy matrix the two sources are merged — ``Cluster`` entries
    with two species are combined with explicit ``pair_energies`` entries
    (``pair_energies`` takes priority on conflicts).
    """

    pair_energies: dict[tuple[str, str], float] = field(default_factory=dict)
    clusters: tuple[Cluster, ...] = field(default_factory=tuple)


class MultiSiteLattice:
    """Periodic N-D lattice with multiple inequivalent site types per unit cell.

    Parameters
    ----------
    cell_vectors:
        Primitive lattice vectors in Angstrom.  For 2D supply two vectors,
        for 3D supply three.  The number of vectors sets the dimensionality.
    sites:
        Ordered sequence of :class:`SiteDefinition` objects (one per site in
        the unit cell).  Sites are replicated over the ``repeat`` supercell.
    repeat:
        Supercell repetitions along each lattice vector.  Length must match
        the number of ``cell_vectors``.
    neighbor_cutoff_ang:
        Distance cut-off (Angstrom) for declaring two sites neighbours.
        Mutually exclusive with ``explicit_neighbors``; exactly one of the
        two must be provided.
    explicit_neighbors:
        Declared neighbor bonds as ``(left_index, right_index, cell_offset)``
        triples, where the indices address sites within one unit cell and
        ``cell_offset`` is the integer unit-cell offset from the left site's
        cell to the right site's cell.  The neighbor graph is the symmetric
        closure of the declared bonds (the reverse direction at the negated
        offset is implied).  Declaring bonds replaces the distance search
        entirely, preserving exact same-cell versus cross-cell pairing.
    lattice_constant_ang:
        Global scaling factor applied to both ``cell_vectors`` and
        ``neighbor_cutoff_ang``.

    Notes
    -----
    The neighbor matrix is padded to uniform width with the sentinel value
    ``-1``.  :class:`EventDrivenKMC` clamps padding entries with
    ``jnp.maximum(..., 0)`` when indexing and excludes them with ``>= 0``
    validity masks so they contribute zero energy and are never selected.
    Padding entries are *not* collapsed onto real site 0 (site 0 may be a
    genuine site with its own occupancy); mask-based exclusion is used
    instead.  Site-type and occupancy validity masks provide further
    protection.
    """

    def __init__(
        self,
        *,
        cell_vectors: tuple[tuple[float, ...], ...],
        sites: tuple[SiteDefinition, ...] | list[SiteDefinition],
        repeat: tuple[int, ...],
        neighbor_cutoff_ang: float | None = None,
        lattice_constant_ang: float = 1.0,
        explicit_neighbors: tuple[tuple[int, int, tuple[int, ...]], ...] | None = None,
    ) -> None:
        ndim = len(cell_vectors)
        if ndim < 1:
            raise ValueError("cell_vectors must contain at least one vector")
        if len(repeat) != ndim:
            raise ValueError(
                f"repeat length ({len(repeat)}) must match number of cell_vectors ({ndim})"
            )
        if (neighbor_cutoff_ang is None) == (explicit_neighbors is None):
            raise ValueError(
                "exactly one of neighbor_cutoff_ang or explicit_neighbors must be provided"
            )
        self._ndim = ndim
        self._cell_vectors = tuple(
            np.asarray(v, dtype=float) * lattice_constant_ang for v in cell_vectors
        )
        # Backward-compatible 2D aliases
        if ndim >= 1:
            self._a1 = self._cell_vectors[0]
        if ndim >= 2:
            self._a2 = self._cell_vectors[1]

        self._sites_per_cell = list(sites)
        self._repeat = tuple(_as_int(r) for r in repeat)
        self._n1 = self._repeat[0]
        self._n2 = self._repeat[1] if ndim >= 2 else 1
        self._n_per_cell = len(self._sites_per_cell)
        cutoff = (
            None
            if neighbor_cutoff_ang is None
            else _as_float(neighbor_cutoff_ang) * _as_float(lattice_constant_ang)
        )
        if cutoff is not None and cutoff <= 0.0:
            raise ValueError("neighbor_cutoff_ang must be positive")

        # Total number of cells
        n_cells = 1
        for r in self._repeat:
            n_cells *= r
        n_total = n_cells * self._n_per_cell

        # Determine spatial dimensionality from cell vectors
        spatial_dim = len(cell_vectors[0])

        # Build Cartesian coordinates for all sites
        coords = np.zeros((n_total, spatial_dim), dtype=float)
        type_labels: list[str] = []
        idx = 0
        cell_indices = self._enumerate_cells()
        for cell_idx in cell_indices:
            for site_def in self._sites_per_cell:
                frac = site_def.fractional_coords
                pos = np.zeros(spatial_dim, dtype=float)
                for d in range(ndim):
                    pos += (cell_idx[d] + (frac[d] if d < len(frac) else 0.0)) * self._cell_vectors[
                        d
                    ]
                coords[idx] = pos
                type_labels.append(site_def.site_type)
                idx += 1

        # Build unique site-type code mapping
        seen: dict[str, int] = {}
        for label in type_labels:
            if label not in seen:
                seen[label] = len(seen)
        self._type_to_code: dict[str, int] = seen
        self._site_type_codes = np.array([seen[lab] for lab in type_labels], dtype=np.int32)

        # Build neighbor lists: either from declared bonds (exact cell-offset
        # pairing) or with PBC minimum-image distance cutoff.
        neighbors_py = self._build_neighbor_lists(coords, cutoff, explicit_neighbors)

        max_neighbors = max((len(nb) for nb in neighbors_py), default=0)
        neighbor_arr = np.full((n_total, max_neighbors), fill_value=-1, dtype=np.int32)
        for i, nb in enumerate(neighbors_py):
            neighbor_arr[i, : len(nb)] = nb

        self._coords = coords
        self._n_total = n_total
        self._type_labels: tuple[str, ...] = tuple(type_labels)
        self.neighbor_matrix = jnp.asarray(neighbor_arr, dtype=jnp.int32)
        self._neighbor_py = neighbors_py

    def _build_neighbor_lists(
        self,
        coords: np.ndarray,
        cutoff: float | None,
        explicit_neighbors: tuple[tuple[int, int, tuple[int, ...]], ...] | None,
    ) -> list[list[int]]:
        """Build per-site neighbor lists in global index order."""
        n_total = len(coords)
        neighbors_py: list[list[int]] = [[] for _ in range(n_total)]
        if explicit_neighbors is not None:
            bonds = self._normalized_explicit_bonds(explicit_neighbors)
            cells = self._enumerate_cells()
            cell_pos = {cell: index for index, cell in enumerate(cells)}
            directed: set[tuple[int, int, tuple[int, ...]]] = set()
            for left, right, offset in bonds:
                directed.add((left, right, offset))
                directed.add((right, left, tuple(-value for value in offset)))
            for left, right, offset in sorted(directed):
                for cell in cells:
                    site_i = cell_pos[cell] * self._n_per_cell + left
                    target_cell = tuple(
                        (cell[axis] + offset[axis]) % self._repeat[axis]
                        for axis in range(self._ndim)
                    )
                    site_j = cell_pos[target_cell] * self._n_per_cell + right
                    if site_j not in neighbors_py[site_i]:
                        neighbors_py[site_i].append(site_j)
            for nb in neighbors_py:
                nb.sort()
            return neighbors_py

        assert cutoff is not None
        L_vectors = [r * v for r, v in zip(self._repeat, self._cell_vectors, strict=True)]
        shift_range = [-1, 0, 1]
        for i in range(n_total):
            for j in range(n_total):
                if i == j:
                    continue
                delta = coords[j] - coords[i]
                for shifts in self._shift_combinations(self._ndim, shift_range):
                    d = delta.copy()
                    for dim_k in range(self._ndim):
                        d = d + shifts[dim_k] * L_vectors[dim_k]
                    if np.linalg.norm(d) <= cutoff + 1e-8:
                        if j not in neighbors_py[i]:
                            neighbors_py[i].append(j)
                        break
        return neighbors_py

    def _normalized_explicit_bonds(
        self,
        explicit_neighbors: tuple[tuple[int, int, tuple[int, ...]], ...],
    ) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
        """Validate declared bonds against the compiled cell geometry."""
        normalized: list[tuple[int, int, tuple[int, ...]]] = []
        for bond in explicit_neighbors:
            if len(bond) != 3:
                raise ValueError(
                    "explicit_neighbors entries must be (left, right, cell_offset) triples"
                )
            left, right, offset = bond
            for name, value in (("left", left), ("right", right)):
                if not 0 <= int(value) < self._n_per_cell:
                    raise ValueError(
                        f"explicit neighbor {name} site index {value} out of range "
                        f"for {self._n_per_cell} sites per cell"
                    )
            offset_tuple = tuple(int(value) for value in offset)
            if len(offset_tuple) != self._ndim:
                raise ValueError(
                    f"explicit neighbor cell_offset length ({len(offset_tuple)}) must match "
                    f"the lattice dimensionality ({self._ndim})"
                )
            if int(left) == int(right) and not any(offset_tuple):
                raise ValueError("explicit neighbor bond must not be a same-site self loop")
            normalized.append((int(left), int(right), offset_tuple))
        return tuple(normalized)

    def _enumerate_cells(self) -> list[tuple[int, ...]]:
        """Return all cell index tuples for the supercell."""
        from itertools import product as _product

        return list(_product(*(range(r) for r in self._repeat)))

    @staticmethod
    def _shift_combinations(
        ndim: int,
        shift_range: list[int],
    ) -> list[tuple[int, ...]]:
        """Return all shift tuples of length *ndim*."""
        from itertools import product as _product

        return list(_product(*(shift_range for _ in range(ndim))))

    # ------------------------------------------------------------------
    # Interface compatible with Lattice
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        return self._n_total

    @property
    def coordination_number(self) -> int:
        return _as_int(self.neighbor_matrix.shape[1])

    @property
    def sites_per_cell(self) -> int:
        return self._n_per_cell

    @property
    def site_types(self) -> tuple[str, ...]:
        """Site type label for each site in global index order."""
        return self._type_labels

    @property
    def site_type_codes(self) -> jax.Array:
        """Integer site-type code for each site (JAX array)."""
        return jnp.asarray(self._site_type_codes, dtype=jnp.int32)

    @property
    def type_to_code(self) -> dict[str, int]:
        return self._type_to_code

    def get_neighbors(self, index: int) -> list[int]:
        return [n for n in self._neighbor_py[index] if n >= 0]

    def get_neighbors_at_shell(self, index: int, shell: int) -> list[int]:
        """Get neighbors at exactly the given shell distance via BFS.

        Parameters
        ----------
        index:
            Source site index.
        shell:
            Shell distance (1 = nearest neighbor, 2 = next-nearest, etc.).
        """
        from hetkin.lattice.cluster_expansion import get_neighbors_at_shell

        return get_neighbors_at_shell(self, index, shell)

    # ------------------------------------------------------------------
    # Named constructors
    # ------------------------------------------------------------------

    @classmethod
    def rectangular(cls, size_x: int, size_y: int) -> MultiSiteLattice:
        """Single-site rectangular lattice (equivalent to ``Lattice``)."""
        return cls(
            cell_vectors=((1.0, 0.0), (0.0, 1.0)),
            sites=[SiteDefinition("*", (0.0, 0.0))],
            repeat=(size_x, size_y),
            neighbor_cutoff_ang=1.05,
            lattice_constant_ang=1.0,
        )

    @classmethod
    def hexagonal(cls, size_x: int, size_y: int) -> MultiSiteLattice:
        """Single-site hexagonal lattice."""
        return cls(
            cell_vectors=((1.0, 0.0), (0.5, math.sqrt(3) / 2)),
            sites=[SiteDefinition("*", (0.0, 0.0))],
            repeat=(size_x, size_y),
            neighbor_cutoff_ang=1.05,
            lattice_constant_ang=1.0,
        )

    @classmethod
    def ruo2_110(
        cls,
        repeat: tuple[int, int] = (10, 20),
        lattice_constant_ang: float = 3.12,
    ) -> MultiSiteLattice:
        """Reuter-Scheffler RuO2(110) cus+bridge lattice.

        Uses the two-site unit cell with a1 = 3.12 Angstrom (row direction)
        and a2 = 6.43 Angstrom (across rows).  Nearest-neighbour cutoff
        captures cus-brg pairs only.
        """
        a = _as_float(lattice_constant_ang)
        b = 2.06 * a  # across-row lattice vector ratio ~ 6.43/3.12
        return cls(
            cell_vectors=((1.0, 0.0), (0.0, b / a)),
            sites=[
                SiteDefinition("cus", (0.0, 0.25)),
                SiteDefinition("brg", (0.0, 0.75)),
            ],
            repeat=repeat,
            neighbor_cutoff_ang=b / (2 * a) + 0.1,
            lattice_constant_ang=a,
        )

    @classmethod
    def simple_cubic(
        cls,
        repeat: tuple[int, int, int],
        *,
        lattice_constant_ang: float = 1.0,
    ) -> MultiSiteLattice:
        """Single-site simple-cubic 3D lattice."""
        return cls(
            cell_vectors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            sites=[SiteDefinition("*", (0.0, 0.0, 0.0))],
            repeat=repeat,
            neighbor_cutoff_ang=1.05,
            lattice_constant_ang=lattice_constant_ang,
        )


class _KMCEventRecorderLike(Protocol):
    def begin(self, *, time: float, state: jax.Array, temperature: float) -> None: ...

    def record_event(
        self,
        *,
        time: float,
        state: jax.Array,
        event_label: str,
        temperature: float,
    ) -> None: ...


def _process_label_table(kmc: EventDrivenKMC) -> list[str]:
    output_module = import_module("hetkin.lattice.output")
    labeler = cast(Callable[[object], object], output_module.process_label_table)
    labels = labeler(kmc)
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise TypeError("process_label_table must return a list of strings")
    return labels


_EPS = 1.0e-12
_RATE_EXPONENT_CAP = 700.0


def _finite_rate_exponent(exponent: jax.Array) -> jax.Array:
    return jnp.clip(exponent, -_RATE_EXPONENT_CAP, _RATE_EXPONENT_CAP)


@dataclass(slots=True)
class KMCTrajectory:
    """Sampled KMC trajectory."""

    times: jax.Array
    coverages: jax.Array


@dataclass(frozen=True, slots=True)
class LatticeSnapshotGrid:
    """Structured snapshot grid used by plotting helpers."""

    rows: int
    cols: int
    site_labels: tuple[str, ...]


class RuntimeEventSlots(NamedTuple):
    """Materialized one/two-site event slot arrays in runtime slot order."""

    site_a: np.ndarray
    site_b: np.ndarray
    arity: np.ndarray
    reactants: np.ndarray
    products: np.ndarray
    base_rates: np.ndarray
    req_type_a: np.ndarray
    req_type_b: np.ndarray
    step_indices: np.ndarray
    diffusion: np.ndarray


_SampleBuffers: TypeAlias = tuple[jax.Array, jax.Array]
_WriteSampleCarry: TypeAlias = tuple[jax.Array, jax.Array, jax.Array, _SampleBuffers]
