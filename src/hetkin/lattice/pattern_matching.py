#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Graph-theoretical event pattern matching for lattice KMC.

Provides reaction pattern dataclasses and subgraph isomorphism matching
that can handle 3+-site reaction patterns.  Reuses the DFS backtracking
infrastructure from cluster_expansion.py.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from hetkin.lattice.geometry import Lattice, MultiSiteLattice
from hetkin.lattice.nanoparticle import NanoparticleGeometry


@dataclass(frozen=True, slots=True)
class PatternNode:
    """One node in a reaction pattern graph.

    Parameters
    ----------
    index:
        Position of this node within the pattern (0-based).
    species:
        Required species code at this site.  ``-1`` means wildcard (any).
    site_type:
        Required site-type code.  ``None`` means any site type.
    role:
        ``"reactant"`` — participates in the reaction and is transformed.
        ``"product"`` — alias for reactant (kept for semantic clarity).
        ``"bystander"`` — must be present but is not changed.
    """

    index: int
    species: int
    site_type: int | None = None
    role: str = "reactant"


@dataclass(frozen=True, slots=True)
class PatternEdge:
    """Edge constraint between two pattern nodes.

    Parameters
    ----------
    node_a:
        Index of one endpoint.
    node_b:
        Index of the other endpoint.
    neighbor_shell:
        Required neighbor-shell distance (1 = nearest, 2 = next-nearest, …).
    """

    node_a: int
    node_b: int
    neighbor_shell: int = 1


@dataclass(frozen=True, slots=True)
class ReactionPattern:
    """Graph-theoretical reaction pattern for lattice KMC.

    A reaction pattern describes:
    - Which sites are involved and what species they must hold (``reactant_nodes``).
    - What species the reactant-role sites become after the event (``product_species``).
    - Connectivity constraints between sites (``edges``).
    - Optional bystander sites that must be present but are unchanged.

    Parameters
    ----------
    reactant_nodes:
        Nodes with ``role="reactant"`` — these are consumed/transformed.
    product_species:
        Species codes that the *reactant-role* sites become after the event.
        Must have the same length as ``reactant_nodes``.
    edges:
        Topology constraints that all nodes (reactant + bystander) must satisfy.
    bystander_nodes:
        Nodes with ``role="bystander"`` — must match but are not changed.
    label:
        Human-readable label.
    """

    reactant_nodes: tuple[PatternNode, ...]
    product_species: tuple[int, ...]
    edges: tuple[PatternEdge, ...]
    bystander_nodes: tuple[PatternNode, ...] = ()
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.product_species) != len(self.reactant_nodes):
            raise ValueError(
                f"product_species length ({len(self.product_species)}) must match "
                f"reactant_nodes length ({len(self.reactant_nodes)})"
            )

    @property
    def all_nodes(self) -> tuple[PatternNode, ...]:
        """All nodes (reactant + bystander) in index order."""
        combined = list(self.reactant_nodes) + list(self.bystander_nodes)
        combined.sort(key=lambda n: n.index)
        return tuple(combined)

    @property
    def arity(self) -> int:
        """Total number of nodes (reactant + bystander)."""
        return len(self.reactant_nodes) + len(self.bystander_nodes)


# ---------------------------------------------------------------------------
# Graph automorphisms (shared by patterns and cluster figures)
# ---------------------------------------------------------------------------


def graph_automorphisms(
    n_nodes: int,
    edges: Iterable[tuple[int, int, int]],
    *,
    node_labels: Sequence[object] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """All graph automorphisms of a node-labeled graph.

    An automorphism is a node permutation that preserves every edge together
    with its neighbor shell (and each node's label, when ``node_labels`` is
    provided).  The identity permutation is always first.  Automorphisms define
    the equivalence relation between embeddings of the same site set: two
    labelings of a site set describe the same physical cluster/event instance
    iff they are related by a label-preserving automorphism.

    Parameters
    ----------
    n_nodes:
        Number of graph nodes.
    edges:
        Iterable of ``(node_a, node_b, neighbor_shell)`` triples.
    node_labels:
        Optional per-node labels of length ``n_nodes`` that must be preserved
        by valid automorphisms (e.g. site-type or species/role constraints).
    """
    if n_nodes <= 1:
        return (tuple(range(n_nodes)),)
    labels = None if node_labels is None else tuple(node_labels)
    if labels is not None and len(labels) != n_nodes:
        raise ValueError(f"node_labels length {len(labels)} does not match n_nodes={n_nodes}")
    edge_list = tuple((int(a), int(b), int(s)) for a, b, s in edges)
    edge_set = {(min(a, b), max(a, b), s) for a, b, s in edge_list}

    def is_automorphism(perm: tuple[int, ...]) -> bool:
        if labels is not None:
            for idx in range(n_nodes):
                if labels[perm[idx]] != labels[idx]:
                    return False
        for a, b, s in edge_list:
            pa, pb = perm[a], perm[b]
            if (min(pa, pb), max(pa, pb), s) not in edge_set:
                return False
        return True

    from itertools import permutations

    autos: list[tuple[int, ...]] = []
    for perm in permutations(range(n_nodes)):
        if is_automorphism(perm):
            autos.append(perm)
    return tuple(autos)


# ---------------------------------------------------------------------------
# Shell-neighbor cache
# ---------------------------------------------------------------------------


def _build_shell_neighbors(
    lattice: Lattice | MultiSiteLattice | NanoparticleGeometry,
    max_shell: int,
) -> list[list[list[int]]]:
    """BFS from every site to compute neighbors at each shell distance."""
    n_sites = lattice.size
    shell_neighbors: list[list[list[int]]] = []
    for _ in range(n_sites):
        shell_neighbors.append([[] for _ in range(max_shell + 1)])

    for site in range(n_sites):
        visited: dict[int, int] = {site: 0}
        frontier = [site]
        for shell in range(1, max_shell + 1):
            next_frontier: list[int] = []
            for current in frontier:
                for nb in lattice.get_neighbors(current):
                    if nb not in visited:
                        visited[nb] = shell
                        next_frontier.append(nb)
                        shell_neighbors[site][shell].append(nb)
            frontier = next_frontier
    return shell_neighbors


def _get_site_type_codes(
    lattice: Lattice | MultiSiteLattice | NanoparticleGeometry,
) -> np.ndarray:
    """Return per-site type codes; -1 for plain Lattice."""
    if isinstance(lattice, MultiSiteLattice):
        return np.array(lattice._site_type_codes, dtype=np.int32)
    return np.full(lattice.size, -1, dtype=np.int32)


# ---------------------------------------------------------------------------
# Shared shell-neighbor subgraph matcher (base for patterns AND cluster figures)
# ---------------------------------------------------------------------------


class ShellNeighborMatcher:
    """Serial DFS subgraph-isomorphism matcher over shell-neighbor graphs.

    This is the shared matcher base used by both consumers:

    - event pattern matching (:class:`ReactionPattern`, via
      :func:`enumerate_pattern_instances`), and
    - cluster figure matching
      (:class:`~hetkin.lattice.cluster_expansion.ClusterFigure`, via
      ``GeneralClusterExpansion``).

    Matching is eager Python (serial) and is intended to run outside any
    JIT-compiled event loop; callers are responsible for caching results.
    Embeddings are canonicalised (the smallest site is always assigned to
    node 0) and deduplicated by site set, so each physical embedding is
    returned exactly once regardless of figure automorphisms.

    Parameters
    ----------
    lattice:
        The target lattice (``Lattice`` or ``MultiSiteLattice``).
    max_neighbor_shell:
        Largest BFS shell pre-computed for candidate generation.  Must be
        >= the largest shell referenced by any edge passed to
        :meth:`enumerate_embeddings`.
    """

    def __init__(
        self,
        lattice: Lattice | MultiSiteLattice | NanoparticleGeometry,
        *,
        max_neighbor_shell: int,
    ) -> None:
        if max_neighbor_shell < 1:
            raise ValueError("max_neighbor_shell must be >= 1")
        self._lattice = lattice
        self._max_shell = int(max_neighbor_shell)
        self._n_sites = lattice.size
        self._shell_neighbors = _build_shell_neighbors(lattice, self._max_shell)
        self._site_type_codes = _get_site_type_codes(lattice)

    def enumerate_embeddings(
        self,
        n_nodes: int,
        edges: tuple[tuple[int, int, int], ...],
        site_type_constraints: tuple[int | None, ...],
        *,
        automorphisms: tuple[tuple[int, ...], ...] | None = None,
    ) -> list[tuple[int, ...]]:
        """Enumerate all valid geometric embeddings of a small labeled graph.

        Parameters
        ----------
        n_nodes:
            Number of graph nodes (arity).
        edges:
            ``(node_a, node_b, neighbor_shell)`` triples defining the graph.
            Node indices must be in ``[0, n_nodes)``.
        site_type_constraints:
            One entry per node: an integer site-type code, ``None`` or ``-1``
            for "any site type".
        automorphisms:
            Automorphism group of the graph (see
            :func:`graph_automorphisms`).  When provided, one embedding per
            automorphism orbit is returned — two labelings of the same site
            set describe the same physical instance iff they are
            automorphism-related, and *different* orbits of the same site
            set are distinct physical instances (e.g. a chain figure whose
            middle role can sit at either end site of a site set).  When
            ``None``, a single embedding per site set is returned (exact
            for fully symmetric graphs).

        Returns
        -------
        List of site-index tuples (one site per node, in node order), one per
        unique physical embedding.
        """
        if n_nodes == 0:
            return []
        if len(site_type_constraints) != n_nodes:
            raise ValueError("site_type_constraints length must match n_nodes")

        # Build adjacency per node from edges
        node_adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
        for node_a, node_b, shell in edges:
            if not (0 <= node_a < n_nodes and 0 <= node_b < n_nodes):
                raise ValueError("edge node index out of range")
            if shell < 1 or shell > self._max_shell:
                raise ValueError(
                    f"edge neighbor_shell {shell} exceeds max_neighbor_shell "
                    f"({self._max_shell})"
                )
            node_adj[node_a].append((node_b, shell))
            node_adj[node_b].append((node_a, shell))

        results: list[tuple[int, ...]] = []

        # Single-node graph
        if n_nodes == 1:
            for site in range(self._n_sites):
                if self._constraint_ok(site_type_constraints[0], site):
                    results.append((site,))
            return results

        # Multi-node: DFS backtracking from every possible root site.
        #
        # Note: no "smallest site must be node 0" canonical pruning is
        # applied here.  Such pruning is INCOMPLETE for asymmetric graphs:
        # the smallest site of a valid embedding may play a non-node-0 role
        # (e.g. a V-shaped embedding of a chain figure whose center site is
        # the smallest).  Enumerating every root without ordering
        # constraints finds every valid node-to-site labeling; duplicate
        # embeddings of the same physical site set are collapsed below.
        for root_site in range(self._n_sites):
            if not self._constraint_ok(site_type_constraints[0], root_site):
                continue
            self._dfs_match(
                node_adj,
                site_type_constraints,
                [root_site],
                1,
                results,
            )

        if automorphisms is not None:
            # Keep one embedding per automorphism orbit.  The canonical
            # representative of an orbit is its lexicographically smallest
            # labeling; a labeling L is canonical when
            #     L == min over automorphisms p of (L[p[0]], ..., L[p[k-1]])
            # Every orbit has exactly one canonical representative, so
            # filtering raw labelings by canonicality deduplicates orbits.
            orbit_reps: dict[tuple[int, ...], tuple[int, ...]] = {}
            for sites in results:
                canon = min(tuple(sites[p[node]] for node in range(n_nodes)) for p in automorphisms)
                if canon not in orbit_reps:
                    orbit_reps[canon] = canon
            return list(orbit_reps.values())

        # Fallback (no automorphism group): keep one embedding per unique set
        # of lattice sites — exact for fully symmetric graphs, where every
        # labeling of a site set is automorphism-equivalent.
        seen: set[frozenset[int]] = set()
        unique: list[tuple[int, ...]] = []
        for sites in results:
            key = frozenset(sites)
            if key not in seen:
                seen.add(key)
                unique.append(sites)
        return unique

    def _constraint_ok(self, constraint: int | None, site: int) -> bool:
        """Check a site against one node's site-type constraint."""
        if constraint is None or constraint == -1:
            return True
        return int(self._site_type_codes[site]) == constraint

    def _dfs_match(
        self,
        node_adj: list[list[tuple[int, int]]],
        site_type_constraints: tuple[int | None, ...],
        partial: list[int],
        node_pos: int,
        results: list[tuple[int, ...]],
    ) -> None:
        """DFS backtracking to find all valid embeddings rooted at partial[0]."""
        if node_pos == len(node_adj):
            results.append(tuple(partial))
            return

        # Gather candidate sites: must be a neighbor (at the correct shell) of
        # at least one already-assigned node that this node is connected to.
        candidates: set[int] | None = None
        for assigned_pos, shell in node_adj[node_pos]:
            if assigned_pos >= node_pos:
                continue  # Not yet assigned
            assigned_site = partial[assigned_pos]
            shell_nbs = set(self._shell_neighbors[assigned_site][shell])
            candidates = shell_nbs if candidates is None else candidates & shell_nbs

        if candidates is None:
            # This node has no edges to already-assigned nodes.  For
            # disconnected graphs a full search is needed, but figures and
            # patterns should normally be connected.
            candidates = set(range(self._n_sites))

        used = set(partial)
        for site in sorted(candidates):
            if site in used:
                continue
            if not self._constraint_ok(site_type_constraints[node_pos], site):
                continue
            if not self._edges_satisfied(node_adj, partial, node_pos, site):
                continue
            partial.append(site)
            self._dfs_match(
                node_adj,
                site_type_constraints,
                partial,
                node_pos + 1,
                results,
            )
            partial.pop()

    def _edges_satisfied(
        self,
        node_adj: list[list[tuple[int, int]]],
        partial: list[int],
        node_pos: int,
        candidate_site: int,
    ) -> bool:
        """Check that all edges between node_pos and already-assigned nodes hold."""
        for other_pos, shell in node_adj[node_pos]:
            if other_pos >= node_pos:
                continue
            other_site = partial[other_pos]
            if candidate_site not in self._shell_neighbors[other_site][shell]:
                return False
        return True


# ---------------------------------------------------------------------------
# Pattern instance enumeration via the shared matcher
# ---------------------------------------------------------------------------


def enumerate_pattern_instances(
    lattice: Lattice | MultiSiteLattice | NanoparticleGeometry,
    pattern: ReactionPattern,
    *,
    max_neighbor_shell: int | None = None,
) -> list[tuple[int, ...]]:
    """Find all valid geometric placements of *pattern* on *lattice*.

    Returns a list of site-index tuples (one per node in the pattern, ordered
    by ``PatternNode.index``).  Each tuple is a unique embedding found via
    DFS backtracking on the shared :class:`ShellNeighborMatcher` base, which
    is also used by cluster-figure matching
    (:class:`~hetkin.lattice.cluster_expansion.GeneralClusterExpansion`).

    Parameters
    ----------
    lattice:
        Target lattice.
    pattern:
        The reaction pattern whose geometry is to be matched.
    max_neighbor_shell:
        Largest shell to pre-compute.  Defaults to the largest shell
        referenced by any edge.
    """
    all_nodes = pattern.all_nodes
    n_nodes = len(all_nodes)
    if n_nodes == 0:
        return []

    # Determine required shell depth
    required_shell = max((e.neighbor_shell for e in pattern.edges), default=1)
    if max_neighbor_shell is None or max_neighbor_shell < required_shell:
        max_neighbor_shell = required_shell

    # Map PatternNode.index -> position in all_nodes
    idx_to_pos: dict[int, int] = {}
    for pos, node in enumerate(all_nodes):
        idx_to_pos[node.index] = pos

    edges = tuple(
        (idx_to_pos[edge.node_a], idx_to_pos[edge.node_b], edge.neighbor_shell)
        for edge in pattern.edges
    )
    site_type_constraints = tuple(
        node.site_type if node.site_type is not None else None for node in all_nodes
    )
    reactant_product_by_index = {
        rn.index: pattern.product_species[i] for i, rn in enumerate(pattern.reactant_nodes)
    }
    node_labels = tuple(
        (
            node.role,
            node.site_type,
            node.species,
            reactant_product_by_index.get(node.index, -1),
        )
        for node in all_nodes
    )
    automorphisms = graph_automorphisms(n_nodes, edges, node_labels=node_labels)

    matcher = ShellNeighborMatcher(lattice, max_neighbor_shell=max_neighbor_shell)
    return matcher.enumerate_embeddings(
        n_nodes,
        edges,
        site_type_constraints,
        automorphisms=automorphisms,
    )


# ---------------------------------------------------------------------------
# Pattern matching against current lattice state
# ---------------------------------------------------------------------------


def check_pattern_match(
    pattern: ReactionPattern,
    site_indices: tuple[int, ...] | list[int],
    state: np.ndarray,
    lattice: Lattice | MultiSiteLattice,
) -> bool:
    """Check whether *pattern* matches the current *state* at *site_indices*.

    Verifies:
    1. Species at each site matches the corresponding node requirement.
    2. Neighbor-shell connectivity between sites satisfies all edges.

    Parameters
    ----------
    pattern:
        The reaction pattern to check.
    site_indices:
        One lattice site index per pattern node, ordered by ``PatternNode.index``.
    state:
        1-D integer array of species codes (length = lattice.size).
    lattice:
        The lattice providing neighbor information.

    Returns
    -------
    ``True`` if all species and connectivity constraints are satisfied.
    """
    all_nodes = pattern.all_nodes
    if len(site_indices) != len(all_nodes):
        return False

    state_np = np.asarray(state, dtype=np.int32)

    # Build index mapping
    idx_to_pos: dict[int, int] = {}
    for pos, node in enumerate(all_nodes):
        idx_to_pos[node.index] = pos

    # Check species constraints
    for pos, node in enumerate(all_nodes):
        site = site_indices[pos]
        if site < 0 or site >= len(state_np):
            return False
        if node.species != -1 and int(state_np[site]) != node.species:
            return False

    # Check edge constraints
    for edge in pattern.edges:
        pos_a = idx_to_pos[edge.node_a]
        pos_b = idx_to_pos[edge.node_b]
        site_a = site_indices[pos_a]
        site_b = site_indices[pos_b]
        neighbors_at_shell = lattice.get_neighbors_at_shell(site_a, edge.neighbor_shell)
        if site_b not in neighbors_at_shell:
            return False

    return True


# ---------------------------------------------------------------------------
# Apply a matched pattern (execute the reaction)
# ---------------------------------------------------------------------------


def apply_pattern(
    pattern: ReactionPattern,
    site_indices: tuple[int, ...] | list[int],
    state: np.ndarray,
) -> np.ndarray:
    """Apply the reaction: set product species at reactant-role sites.

    Parameters
    ----------
    pattern:
        The reaction pattern to apply.
    site_indices:
        One lattice site index per pattern node, ordered by ``PatternNode.index``.
    state:
        1-D integer array of species codes.  **Modified in-place and returned.**

    Returns
    -------
    The modified state array.
    """
    new_state = np.array(state, dtype=np.int32)
    all_nodes = pattern.all_nodes

    # Build mapping from node.index to position in site_indices
    idx_to_pos: dict[int, int] = {}
    for pos, node in enumerate(all_nodes):
        idx_to_pos[node.index] = pos

    # Apply product species to reactant-role nodes
    for r_idx, r_node in enumerate(pattern.reactant_nodes):
        pos = idx_to_pos[r_node.index]
        site = site_indices[pos]
        new_state[site] = pattern.product_species[r_idx]

    return new_state
