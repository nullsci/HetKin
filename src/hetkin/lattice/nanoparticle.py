#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Off-lattice nanoparticle geometry for KMC on arbitrary site graphs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import jax.numpy as jnp
import numpy as np
from scipy.spatial import KDTree  # type: ignore[import-untyped]


@dataclass(frozen=True, slots=True)
class SiteNode:
    """One catalytic site on a nanoparticle surface."""

    index: int
    position: tuple[float, float, float]
    site_type: str  # "terrace", "edge", "corner", "fcc111", etc.
    coordination_number: int
    generalized_cn: float | None = None


@dataclass(frozen=True, slots=True)
class CoordinationRateModifier:
    """d-band center shift approximation for coordination-dependent barriers.

    The modified barrier is ``E_a * (cn / cn_ref) ** alpha``.
    """

    reference_cn: float = 9.0  # bulk FCC coordination
    scaling_exponent: float = 1.0

    def modify_barrier(self, base_barrier: float, cn: float) -> float:
        """Return adjusted activation barrier for the given coordination number."""
        if self.reference_cn <= 0.0:
            return base_barrier
        return float(base_barrier * (cn / self.reference_cn) ** self.scaling_exponent)


class NanoparticleGeometry:
    """Off-lattice site graph for nanoparticle surfaces.

    Stores Cartesian positions and builds a neighbor list via KD-tree.
    The resulting ``neighbor_matrix`` and ``size`` properties make this
    class duck-type-compatible with :class:`Lattice` and
    :class:`MultiSiteLattice`, so it can be passed directly to
    :class:`EventDrivenKMC`.
    """

    def __init__(
        self,
        *,
        sites: Sequence[SiteNode],
        neighbor_cutoff_ang: float,
    ) -> None:
        if not sites:
            raise ValueError("NanoparticleGeometry requires at least one site")
        if neighbor_cutoff_ang <= 0.0:
            raise ValueError("neighbor_cutoff_ang must be positive")

        self._sites = tuple(sites)
        self._cutoff = float(neighbor_cutoff_ang)
        n = len(self._sites)

        # Build positions array
        positions = np.array([s.position for s in self._sites], dtype=np.float64)
        self._positions = positions

        # Build neighbor list via KD-tree
        tree = KDTree(positions)
        pairs = tree.query_pairs(r=self._cutoff, output_type="ndarray")

        # Collect neighbor lists per site
        neighbor_lists: list[list[int]] = [[] for _ in range(n)]
        for row in range(pairs.shape[0]):
            i, j = int(pairs[row, 0]), int(pairs[row, 1])
            neighbor_lists[i].append(j)
            neighbor_lists[j].append(i)

        # Sort neighbor lists for deterministic ordering
        for nb in neighbor_lists:
            nb.sort()

        self._neighbor_lists = neighbor_lists
        max_neighbors = max((len(nb) for nb in neighbor_lists), default=0)

        # Padded neighbor matrix (-1 sentinel for absent neighbors)
        neighbor_arr = np.full((n, max_neighbors), fill_value=-1, dtype=np.int32)
        for i, nb in enumerate(neighbor_lists):
            neighbor_arr[i, : len(nb)] = nb

        self._neighbor_matrix_np = neighbor_arr
        self.neighbor_matrix = jnp.asarray(neighbor_arr, dtype=jnp.int32)

        # Site type codes
        type_labels = [s.site_type for s in self._sites]
        seen: dict[str, int] = {}
        for label in type_labels:
            if label not in seen:
                seen[label] = len(seen)
        self._type_to_code = seen
        self._site_type_codes_np = np.array([seen[label] for label in type_labels], dtype=np.int32)

    # ------------------------------------------------------------------
    # Interface compatible with Lattice / MultiSiteLattice
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Total number of sites."""
        return len(self._sites)

    @property
    def site_type_codes(self) -> jnp.ndarray:
        """Integer site-type code for each site (JAX array)."""
        return jnp.asarray(self._site_type_codes_np, dtype=jnp.int32)

    @property
    def type_to_code(self) -> dict[str, int]:
        """Map from site-type label to integer code."""
        return dict(self._type_to_code)

    @property
    def coordination_number(self) -> int:
        """Maximum coordination number (width of neighbor matrix)."""
        return int(self.neighbor_matrix.shape[1]) if self.size > 0 else 0

    @property
    def site_types(self) -> tuple[str, ...]:
        """Site-type label for each site in index order."""
        return tuple(s.site_type for s in self._sites)

    def get_neighbors(self, site: int) -> list[int]:
        """Return neighbor indices for the given site (no sentinels)."""
        return list(self._neighbor_lists[site])

    @property
    def positions(self) -> np.ndarray:
        """Cartesian positions as (n_sites, 3) array."""
        return np.asarray(self._positions.copy(), dtype=np.float64)

    @property
    def sites(self) -> tuple[SiteNode, ...]:
        """All site nodes."""
        return self._sites

    # ------------------------------------------------------------------
    # Named constructors
    # ------------------------------------------------------------------

    @classmethod
    def icosahedron(
        cls,
        n_shells: int,
        *,
        bond_length: float = 2.77,
    ) -> NanoparticleGeometry:
        """Mackay icosahedron -- standard benchmark nanoparticle geometry.

        Parameters
        ----------
        n_shells:
            Number of shells (1 = 13 atoms, 2 = 55 atoms, 3 = 147 atoms, ...).
        bond_length:
            Nearest-neighbor distance in Angstrom (default: Au-Au ~ 2.77).
        """
        if n_shells < 1:
            raise ValueError("n_shells must be >= 1")
        positions = _build_icosahedron_positions(n_shells, bond_length)
        # Intra-shell vertex bonds in a Mackay icosahedron have length ~1.0515*bond_length,
        # so cutoff must exceed 1.0515*bond_length while remaining well below sqrt(2).
        cutoff = bond_length * 1.08
        return cls.from_positions(positions, neighbor_cutoff_ang=cutoff)

    @classmethod
    def cuboctahedron(
        cls,
        n_shells: int,
        *,
        bond_length: float = 2.77,
    ) -> NanoparticleGeometry:
        """Cuboctahedral nanoparticle.

        Parameters
        ----------
        n_shells:
            Number of shells (1 = 13 atoms, 2 = 55 atoms, 3 = 147 atoms, ...).
        bond_length:
            Nearest-neighbor distance in Angstrom.
        """
        if n_shells < 1:
            raise ValueError("n_shells must be >= 1")
        positions = _build_cuboctahedron_positions(n_shells, bond_length)
        cutoff = bond_length * 1.08
        return cls.from_positions(positions, neighbor_cutoff_ang=cutoff)

    @classmethod
    def from_positions(
        cls,
        positions: np.ndarray,
        *,
        site_types: Sequence[str] | None = None,
        neighbor_cutoff_ang: float = 3.0,
    ) -> NanoparticleGeometry:
        """Build from a raw coordinate array.

        If ``site_types`` is not provided, sites are classified as
        ``"corner"``, ``"edge"``, or ``"terrace"`` based on coordination
        number.
        """
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must be an (N, 3) array")
        n = positions.shape[0]
        if n == 0:
            raise ValueError("positions array must not be empty")

        # Build a temporary KD-tree to get coordination numbers
        tree = KDTree(positions)
        pairs = tree.query_pairs(r=neighbor_cutoff_ang, output_type="ndarray")
        cn = np.zeros(n, dtype=np.int32)
        for row in range(pairs.shape[0]):
            i, j = int(pairs[row, 0]), int(pairs[row, 1])
            cn[i] += 1
            cn[j] += 1

        # Classify sites if no labels provided
        if site_types is not None:
            labels = list(site_types)
            if len(labels) != n:
                raise ValueError(
                    f"site_types length ({len(labels)}) must match number of " f"positions ({n})"
                )
        else:
            labels = _classify_sites_by_cn(cn)

        sites = tuple(
            SiteNode(
                index=i,
                position=(float(positions[i, 0]), float(positions[i, 1]), float(positions[i, 2])),
                site_type=labels[i],
                coordination_number=int(cn[i]),
            )
            for i in range(n)
        )
        return cls(sites=sites, neighbor_cutoff_ang=neighbor_cutoff_ang)


# ---------------------------------------------------------------------------
# Geometry builders
# ---------------------------------------------------------------------------


def _build_icosahedron_positions(n_shells: int, bond_length: float) -> np.ndarray:
    """Build Mackay icosahedron atom positions.

    Uses the standard construction: start with a central atom, then add
    shells of atoms on icosahedral vertices, edges, and faces.
    """
    phi = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio

    # 12 vertices of a unit icosahedron
    ico_vertices = np.array(
        [
            [0, 1, phi],
            [0, 1, -phi],
            [0, -1, phi],
            [0, -1, -phi],
            [1, phi, 0],
            [1, -phi, 0],
            [-1, phi, 0],
            [-1, -phi, 0],
            [phi, 0, 1],
            [phi, 0, -1],
            [-phi, 0, 1],
            [-phi, 0, -1],
        ],
        dtype=np.float64,
    )
    # Normalize to unit distance from origin
    pre_norm = np.linalg.norm(ico_vertices[0])
    ico_vertices /= pre_norm

    # 30 edges of an icosahedron: the raw edge length is 2.0 before normalization
    edge_len = 2.0 / pre_norm
    ico_edges: list[tuple[int, int]] = []
    for i in range(12):
        for j in range(i + 1, 12):
            d = np.linalg.norm(ico_vertices[i] - ico_vertices[j])
            if d < edge_len * 1.05:
                ico_edges.append((i, j))

    # 20 triangular faces
    ico_faces: list[tuple[int, int, int]] = []
    for i in range(12):
        for j in range(i + 1, 12):
            if (i, j) not in ico_edges and (j, i) not in ico_edges:
                continue
            dij = np.linalg.norm(ico_vertices[i] - ico_vertices[j])
            if dij > edge_len * 1.05:
                continue
            for k in range(j + 1, 12):
                dik = np.linalg.norm(ico_vertices[i] - ico_vertices[k])
                djk = np.linalg.norm(ico_vertices[j] - ico_vertices[k])
                if dik < edge_len * 1.05 and djk < edge_len * 1.05:
                    ico_faces.append((i, j, k))

    positions: list[np.ndarray] = [np.zeros(3)]  # central atom

    for shell in range(1, n_shells + 1):
        r = shell * bond_length

        # Vertex atoms: 12 per shell
        for v in ico_vertices:
            positions.append(r * v)

        # Edge atoms: (shell-1) atoms per edge, 30 edges
        for e0, e1 in ico_edges:
            v0, v1 = ico_vertices[e0], ico_vertices[e1]
            for k in range(1, shell):
                t = k / shell
                point = r * ((1.0 - t) * v0 + t * v1)
                positions.append(point)

        # Face atoms: triangular grid interior
        for f0, f1, f2 in ico_faces:
            va, vb, vc = ico_vertices[f0], ico_vertices[f1], ico_vertices[f2]
            for a in range(1, shell):
                for b in range(1, shell - a):
                    c = shell - a - b
                    if c <= 0:
                        continue
                    point = r * (a * va + b * vb + c * vc) / shell
                    positions.append(point)

    return np.array(positions, dtype=np.float64)


def _build_cuboctahedron_positions(n_shells: int, bond_length: float) -> np.ndarray:
    """Build cuboctahedral nanoparticle atom positions.

    Uses the FCC lattice truncated to the cuboctahedral Wigner-Seitz cell.
    """
    # Generate FCC lattice points within a bounding box
    a = bond_length * math.sqrt(2.0)  # FCC lattice constant
    max_index = n_shells + 1

    # FCC basis vectors (primitive cell)
    fcc_basis = (a / 2.0) * np.array(
        [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )

    # Generate all FCC lattice points within range
    candidates: list[np.ndarray] = []
    for i in range(-max_index * 2, max_index * 2 + 1):
        for j in range(-max_index * 2, max_index * 2 + 1):
            for k in range(-max_index * 2, max_index * 2 + 1):
                point = i * fcc_basis[0] + j * fcc_basis[1] + k * fcc_basis[2]
                candidates.append(point)

    candidates_arr = np.array(candidates, dtype=np.float64)

    # Filter to cuboctahedral region:
    # A cuboctahedron is the intersection of a cube and an octahedron.
    # For n_shells, the cutoff radius is n_shells * bond_length.
    r_cut = n_shells * bond_length

    # Octahedral constraint: sum of absolute coordinates <= r_cut * sqrt(2)
    # Cubic constraint: each |coord| <= r_cut
    # For a cuboctahedron: use the FCC nearest-neighbor shell criterion
    # Keep atoms with distance from origin <= r_cut + epsilon
    distances = np.linalg.norm(candidates_arr, axis=1)
    mask = distances <= r_cut + 1e-8

    # Cubic {100} face constraints: each Cartesian coordinate <= n_shells * a/2
    cubic_cut = n_shells * (a / 2.0) + 1e-8
    mask &= np.max(np.abs(candidates_arr), axis=1) <= cubic_cut

    # Additional cuboctahedral face constraints (the 8 {111} faces)
    normals_111 = np.array(
        [
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [1, -1, -1],
            [-1, 1, 1],
            [-1, 1, -1],
            [-1, -1, 1],
            [-1, -1, -1],
        ],
        dtype=np.float64,
    )
    normals_111 = normals_111 / np.linalg.norm(normals_111[0])
    face_cut = r_cut * np.sqrt(2.0 / 3.0) + 1e-8
    for normal in normals_111:
        projections = np.abs(candidates_arr @ normal)
        mask &= projections <= face_cut

    positions = candidates_arr[mask]

    # Remove duplicates (within tolerance)
    if len(positions) > 0:
        positions = _deduplicate_positions(positions, tol=1e-6)

    return np.asarray(positions, dtype=np.float64)


def _deduplicate_positions(positions: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Remove near-duplicate points."""
    if len(positions) == 0:
        return positions
    tree = KDTree(positions)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    remove = set()
    for row in range(pairs.shape[0]):
        remove.add(int(pairs[row, 1]))
    keep = sorted(set(range(len(positions))) - remove)
    return positions[keep]


def _classify_sites_by_cn(cn: np.ndarray) -> list[str]:
    """Classify sites into corner/edge/terrace by coordination number.

    Uses common FCC heuristics:
      - CN <= 6:  corner
      - CN <= 8:  edge
      - CN >= 9:  terrace (or bulk-like)

    For non-FCC arrangements, the thresholds still provide a reasonable
    topological classification.
    """
    labels: list[str] = []
    for c in cn:
        c_int = int(c)
        if c_int <= 6:
            labels.append("corner")
        elif c_int <= 8:
            labels.append("edge")
        else:
            labels.append("terrace")
    return labels


__all__ = [
    "CoordinationRateModifier",
    "NanoparticleGeometry",
    "SiteNode",
]
