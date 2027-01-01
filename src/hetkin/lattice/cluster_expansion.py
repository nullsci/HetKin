#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: General cluster expansion framework with subgraph isomorphism matching.

Supports arbitrary-range, arbitrary-size cluster figures (point / pair /
3+ body many-body figures, long-range figures, site-type variants) on any
lattice topology.  Each cluster figure is a small labeled graph; instances
are enumerated via DFS backtracking over the lattice neighbor lists, with
canonical ordering to avoid counting the same physical embedding twice.

Figure matching reuses the shared ``ShellNeighborMatcher`` base from
:mod:`hetkin.lattice.pattern_matching` (the same matcher used by event
pattern matching).  Matching is eager Python (serial) and stays outside the
JIT-compiled event loop; results are cached lazily per figure.  Energy
evaluation is available both as a serial Python path and as a JIT path
(:meth:`GeneralClusterExpansion.compute_energy_jit`) that vmaps the species
match over the pre-enumerated instance list.

The module also provides the experimental Zacros-style ``prox_factor``
coverage-dependent activation-energy mechanism
(:class:`ProxFactorBarrier`), which plugs into the KMC activation-energy
hook, and a schema lowering helper
(:func:`cluster_figures_from_cluster_terms`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.lattice.engine import EventDrivenKMC
from hetkin.lattice.geometry import (
    ActivationEnergyHook as ActivationEnergyHook,
    Lattice,
    MultiSiteLattice,
)
from hetkin.lattice.pattern_matching import (
    ShellNeighborMatcher,
    enumerate_pattern_instances,
    graph_automorphisms,
)
from hetkin.schema.lattice import ClusterTermDef


@dataclass(frozen=True, slots=True)
class ClusterFigure:
    """A graph-defined cluster figure for general cluster expansion.

    Parameters
    ----------
    node_species:
        Species code per node.  Use ``-1`` for "any species" (wildcard).
    edges:
        Tuple of ``(node_i, node_j, neighbor_shell)`` edges that define the
        cluster topology.  Each edge constrains that the lattice sites assigned
        to ``node_i`` and ``node_j`` must be neighbors at exactly the given
        shell distance.
    energy_ev:
        Interaction energy in eV (positive = repulsive).
    label:
        Optional human-readable label.
    site_types:
        Optional site-type constraint per node (integer codes).
        ``None`` means no constraint; individual entries of ``-1`` also mean
        "any site type".
    """

    node_species: tuple[int, ...]
    edges: tuple[tuple[int, int, int], ...]
    energy_ev: float
    label: str = ""
    site_types: tuple[int, ...] | None = None

    @property
    def arity(self) -> int:
        """Number of nodes in the cluster figure."""
        return len(self.node_species)

    @property
    def max_shell(self) -> int:
        """Largest neighbor shell referenced by any edge."""
        if not self.edges:
            return 0
        return max(shell for _, _, shell in self.edges)


@dataclass(frozen=True, slots=True)
class ClusterInstance:
    """A specific embedding of a :class:`ClusterFigure` onto lattice sites.

    Parameters
    ----------
    figure_index:
        Index into the parent :class:`GeneralClusterExpansion`'s figure list.
    site_indices:
        Lattice site indices assigned to each node of the figure, in the same
        order as ``ClusterFigure.node_species``.
    """

    figure_index: int
    site_indices: tuple[int, ...]


def _graph_automorphisms(figure: ClusterFigure) -> tuple[tuple[int, ...], ...]:
    """All graph automorphisms of a figure (node permutations preserving edges).

    The identity permutation is always first.  Automorphisms are used for
    species matching: a figure instance matches a lattice state if the state
    satisfies the species pattern under *some* automorphism of the figure
    graph.  Using the automorphism group (rather than all permutations) is
    essential for asymmetric figures, where a non-automorphism permutation
    would accept geometrically invalid species assignments.

    The computation itself is shared with event pattern matching
    (:func:`hetkin.lattice.pattern_matching.graph_automorphisms`).
    """
    return graph_automorphisms(figure.arity, figure.edges, node_labels=figure.site_types)


class GeneralClusterExpansion:
    """Graph-theoretical cluster expansion with arbitrary cluster figures.

    Pre-enumerates all valid geometric embeddings of each figure onto the
    lattice using the shared :class:`ShellNeighborMatcher` base (the same
    matcher used by event pattern matching).  Matching is eager Python and
    runs outside the JIT-compiled event loop; per-figure results are cached
    lazily on first query.  At query time species matching is applied to
    compute energies.

    Species matching uses each figure's graph-automorphism group, so
    asymmetric figures (e.g. a V-shaped 3-body figure with distinct species)
    are matched correctly.

    Parameters
    ----------
    lattice:
        A :class:`Lattice` or :class:`MultiSiteLattice` instance.
    figures:
        Sequence of :class:`ClusterFigure` objects defining the expansion.
    max_neighbor_shell:
        Maximum neighbor shell to pre-compute.  Must be >= the largest shell
        referenced by any figure edge.
    """

    def __init__(
        self,
        lattice: Lattice | MultiSiteLattice,
        figures: Sequence[ClusterFigure],
        *,
        max_neighbor_shell: int = 3,
    ) -> None:
        self._lattice = lattice
        self._figures = list(figures)
        self._n_sites = lattice.size

        # Validate max_neighbor_shell
        required_shell = max((f.max_shell for f in figures), default=1)
        if max_neighbor_shell < required_shell:
            max_neighbor_shell = required_shell

        # Shared shell-neighbor matcher (also used by event pattern matching).
        self._matcher = ShellNeighborMatcher(
            lattice,
            max_neighbor_shell=max_neighbor_shell,
        )

        # Pre-compute automorphism groups per figure (static).
        self._figure_autos: list[tuple[tuple[int, ...], ...]] = [
            _graph_automorphisms(figure) for figure in self._figures
        ]

        # Lazy per-figure instance cache: instances are enumerated on first
        # query (serial, outside the event loop) and reused afterwards.
        self._figure_instance_cache: list[list[tuple[int, ...]] | None] = [
            None for _ in self._figures
        ]
        self._instances: list[ClusterInstance] = []
        # reverse_index[site] -> list of (instance_index, node_position_in_instance)
        self._reverse_index: list[list[tuple[int, int]]] = [[] for _ in range(self._n_sites)]

        # JIT energy evaluation state (built lazily after full enumeration).
        self._jit_ready = False
        self._jit_core = jax.jit(_jit_energy_core)

    # ------------------------------------------------------------------
    # Lazy instance enumeration
    # ------------------------------------------------------------------

    def _enumerate_figure(self, fig_idx: int) -> list[tuple[int, ...]]:
        """Enumerate (and cache) all geometric instances of one figure."""
        cached = self._figure_instance_cache[fig_idx]
        if cached is not None:
            return cached
        figure = self._figures[fig_idx]
        constraints: tuple[int | None, ...] = tuple(
            (
                None
                if figure.site_types is None or figure.site_types[node] == -1
                else int(figure.site_types[node])
            )
            for node in range(figure.arity)
        )
        instances = self._matcher.enumerate_embeddings(
            figure.arity,
            figure.edges,
            constraints,
            automorphisms=self._figure_autos[fig_idx],
        )
        self._figure_instance_cache[fig_idx] = instances
        for sites in instances:
            inst_idx = len(self._instances)
            self._instances.append(ClusterInstance(figure_index=fig_idx, site_indices=sites))
            for node_pos, site in enumerate(sites):
                self._reverse_index[site].append((inst_idx, node_pos))
        return instances

    def _ensure_fully_enumerated(self) -> None:
        """Materialize every figure's instance list (lazy, serial, cached)."""
        for fig_idx in range(len(self._figures)):
            self._enumerate_figure(fig_idx)

    def enumerate_instances(self, figure: ClusterFigure) -> list[tuple[int, ...]]:
        """Find all canonical embeddings of a cluster figure onto the lattice.

        Pure geometric query (does not touch the instance cache): uses the
        shared :class:`ShellNeighborMatcher` base with DFS backtracking.
        Canonical ordering ensures the smallest-index site is always assigned
        to node 0 of the figure, preventing duplicate embeddings from
        permutations.

        Parameters
        ----------
        figure:
            The cluster figure to embed.

        Returns
        -------
        List of site-index tuples, one per unique embedding.
        """
        constraints: tuple[int | None, ...] = tuple(
            (
                None
                if figure.site_types is None or figure.site_types[node] == -1
                else int(figure.site_types[node])
            )
            for node in range(figure.arity)
        )
        return self._matcher.enumerate_embeddings(
            figure.arity,
            figure.edges,
            constraints,
            automorphisms=_graph_automorphisms(figure),
        )

    @property
    def figures(self) -> list[ClusterFigure]:
        """The cluster figures in this expansion."""
        return list(self._figures)

    @property
    def instances(self) -> list[ClusterInstance]:
        """All pre-enumerated cluster instances (materializing the cache)."""
        self._ensure_fully_enumerated()
        return list(self._instances)

    @property
    def instance_count(self) -> int:
        """Number of enumerated instances (materializing the cache)."""
        self._ensure_fully_enumerated()
        return len(self._instances)

    # ------------------------------------------------------------------
    # Serial energy evaluation
    # ------------------------------------------------------------------

    def compute_energy(self, state: jax.Array) -> float:
        """Total cluster expansion energy for the current lattice state.

        Sums the energy of every instance whose species pattern matches the
        current lattice occupation.  Serial Python evaluation; use
        :meth:`compute_energy_jit` for a JIT-compiled equivalent.

        Parameters
        ----------
        state:
            1-D integer array of species codes, length = lattice size.
        """
        self._ensure_fully_enumerated()
        state_np = np.asarray(state, dtype=np.int32)
        total = 0.0
        for inst in self._instances:
            fig = self._figures[inst.figure_index]
            if self._species_match(
                fig, inst.site_indices, state_np, self._figure_autos[inst.figure_index]
            ):
                total += fig.energy_ev
        return total

    def site_energy_contribution(self, site: int, state: jax.Array) -> float:
        """Energy contribution from all clusters involving a given site.

        Parameters
        ----------
        site:
            Lattice site index.
        state:
            1-D integer array of species codes.
        """
        self._ensure_fully_enumerated()
        state_np = np.asarray(state, dtype=np.int32)
        total = 0.0
        for inst_idx, _node_pos in self._reverse_index[site]:
            inst = self._instances[inst_idx]
            fig = self._figures[inst.figure_index]
            if self._species_match(
                fig, inst.site_indices, state_np, self._figure_autos[inst.figure_index]
            ):
                total += fig.energy_ev
        return total

    def sites_energy_contribution(self, sites: Sequence[int], state: jax.Array) -> float:
        """Energy contribution from all clusters involving any of the given sites.

        Each cluster instance is counted at most once, even when it touches
        several of the given sites.  This differs from summing
        :meth:`site_energy_contribution` over the sites, which would count an
        instance once per site it touches.

        Parameters
        ----------
        sites:
            Lattice site indices.
        state:
            1-D integer array of species codes.
        """
        self._ensure_fully_enumerated()
        state_np = np.asarray(state, dtype=np.int32)
        total = 0.0
        seen: set[int] = set()
        for site in sites:
            if site < 0 or site >= self._n_sites:
                continue
            for inst_idx, _node_pos in self._reverse_index[site]:
                if inst_idx in seen:
                    continue
                seen.add(inst_idx)
                inst = self._instances[inst_idx]
                fig = self._figures[inst.figure_index]
                if self._species_match(
                    fig, inst.site_indices, state_np, self._figure_autos[inst.figure_index]
                ):
                    total += fig.energy_ev
        return total

    def energy_difference(
        self, site: int, old_species: int, new_species: int, state: jax.Array
    ) -> float:
        """Delta energy when changing one site's species.

        Computes the energy change efficiently by only examining clusters
        that touch the given site.

        Parameters
        ----------
        site:
            Lattice site index being changed.
        old_species:
            Current species code at the site (must match ``state[site]``).
        new_species:
            New species code to place at the site.
        state:
            Current 1-D integer state array.
        """
        self._ensure_fully_enumerated()
        state_np = np.asarray(state, dtype=np.int32)
        new_state_np = state_np.copy()
        new_state_np[site] = new_species

        delta = 0.0
        for inst_idx, _node_pos in self._reverse_index[site]:
            inst = self._instances[inst_idx]
            fig = self._figures[inst.figure_index]
            old_match = self._species_match(
                fig, inst.site_indices, state_np, self._figure_autos[inst.figure_index]
            )
            new_match = self._species_match(
                fig, inst.site_indices, new_state_np, self._figure_autos[inst.figure_index]
            )
            if new_match and not old_match:
                delta += fig.energy_ev
            elif old_match and not new_match:
                delta -= fig.energy_ev
        return delta

    # ------------------------------------------------------------------
    # JIT energy evaluation (vmap over the instance list)
    # ------------------------------------------------------------------

    def _build_jit_arrays(self) -> None:
        """Build the static arrays consumed by the JIT energy core."""
        if self._jit_ready:
            return
        self._ensure_fully_enumerated()
        n_instances = len(self._instances)
        n_figures = len(self._figures)
        max_arity = max((figure.arity for figure in self._figures), default=0)
        max_perms = max((len(autos) for autos in self._figure_autos), default=0)

        sites = np.full((n_instances, max_arity), -1, dtype=np.int32)
        fig_idx = np.zeros(n_instances, dtype=np.int32)
        for inst_idx, inst in enumerate(self._instances):
            sites[inst_idx, : len(inst.site_indices)] = inst.site_indices
            fig_idx[inst_idx] = inst.figure_index

        energies = np.array([figure.energy_ev for figure in self._figures], dtype=np.float64)
        required = np.full((n_figures, max_arity), -1, dtype=np.int32)
        for f, figure in enumerate(self._figures):
            required[f, : figure.arity] = figure.node_species

        # (n_figures, max_perms, max_arity), padded with -1; a padded row is
        # skipped by the validity mask in the JIT core.
        perms = np.full((n_figures, max_perms, max_arity), -1, dtype=np.int32)
        for f, autos in enumerate(self._figure_autos):
            for p_idx, perm in enumerate(autos):
                perms[f, p_idx, : len(perm)] = perm

        self._jit_sites = jnp.asarray(sites, dtype=jnp.int32)
        self._jit_fig_idx = jnp.asarray(fig_idx, dtype=jnp.int32)
        self._jit_energies = jnp.asarray(energies, dtype=float)
        self._jit_required = jnp.asarray(required, dtype=jnp.int32)
        self._jit_perms = jnp.asarray(perms, dtype=jnp.int32)
        self._jit_ready = True

    def compute_energy_jit(self, state: jax.Array) -> jax.Array:
        """JIT-compiled total cluster-expansion energy.

        Species matching is unrolled per figure automorphism (static Python
        loop at trace time) and vmap'd over the pre-enumerated instance
        list, giving the same result as :meth:`compute_energy` on a JAX
        path.  Returns a scalar :class:`jax.Array`.
        """
        self._build_jit_arrays()
        return cast(
            jax.Array,
            self._jit_core(
                jnp.asarray(state, dtype=jnp.int32),
                self._jit_fig_idx,
                self._jit_sites,
                self._jit_energies,
                self._jit_required,
                self._jit_perms,
            ),
        )

    def build_event_touch_table(
        self,
        site_a: np.ndarray,
        site_b: np.ndarray,
        arity: np.ndarray,
    ) -> jax.Array:
        """Build padded ``(n_events, max_touching)`` unique instance index table."""
        self._build_jit_arrays()
        n_events = int(len(site_a))
        per_event: list[list[int]] = []
        max_touch = 0
        for ev in range(n_events):
            sa = int(site_a[ev])
            sb = int(site_b[ev])
            seen: set[int] = set()
            touched_ids: list[int] = []
            if 0 <= sa < self._n_sites:
                for inst_idx, _pos in self._reverse_index[sa]:
                    if inst_idx not in seen:
                        seen.add(inst_idx)
                        touched_ids.append(inst_idx)
            if int(arity[ev]) == 2 and 0 <= sb < self._n_sites:
                for inst_idx, _pos in self._reverse_index[sb]:
                    if inst_idx not in seen:
                        seen.add(inst_idx)
                        touched_ids.append(inst_idx)
            if len(touched_ids) > max_touch:
                max_touch = len(touched_ids)
            per_event.append(touched_ids)
        table = np.full((n_events, max_touch), -1, dtype=np.int32)
        for ev, ids in enumerate(per_event):
            if ids:
                table[ev, : len(ids)] = ids
        return jnp.asarray(table, dtype=jnp.int32)

    def events_energy_contribution_jax(
        self,
        state: jax.Array,
        site_a: jax.Array,
        site_b: jax.Array,
        prod_a: jax.Array,
        prod_b: jax.Array,
        arity: jax.Array,
        touch_table: jax.Array,
    ) -> jax.Array:
        """JIT-safe post-event interaction energies summed uniquely per event."""
        self._build_jit_arrays()
        if touch_table.shape[1] == 0:
            return jnp.zeros((site_a.shape[0],), dtype=float)

        valid_touch = touch_table >= 0
        safe_inst = jnp.maximum(touch_table, 0)
        fig = self._jit_fig_idx[safe_inst]
        sites = self._jit_sites[safe_inst]  # (E, T, max_arity)

        raw_sp = state[jnp.maximum(sites, 0)]
        is_pair = arity == 2
        post_sp = jnp.where(
            sites == site_a[:, None, None],
            prod_a[:, None, None],
            jnp.where(
                is_pair[:, None, None]
                & (site_b[:, None, None] >= 0)
                & (sites == site_b[:, None, None]),
                prod_b[:, None, None],
                raw_sp,
            ),
        )
        matched = jax.vmap(
            jax.vmap(
                lambda f_i, sp_row: _match_instance_jax(
                    f_i, sp_row, self._jit_required, self._jit_perms
                )
            )
        )(fig, post_sp)
        energies = jnp.where(valid_touch & matched, self._jit_energies[fig], 0.0)
        return jnp.sum(energies, axis=1)

    # ------------------------------------------------------------------
    # Species matching
    # ------------------------------------------------------------------

    def _species_match(
        self,
        figure: ClusterFigure,
        site_indices: tuple[int, ...],
        state: np.ndarray,
        automorphisms: tuple[tuple[int, ...], ...],
    ) -> bool:
        """Check if the species at the given sites match the figure pattern.

        Since instances are deduplicated by site-set, we must check all
        *graph automorphisms* of the figure (not arbitrary permutations):
        an automorphism maps the figure onto itself, so any automorphic
        assignment of species to sites is a valid embedding of the same
        physical site set.
        """
        species_at_sites = tuple(int(state[s]) for s in site_indices)
        required = figure.node_species

        # Fast path: all wildcards
        if all(r == -1 for r in required):
            return True

        # Fast path: direct match with the stored ordering (identity automorphism)
        if all(r == -1 or r == s for r, s in zip(required, species_at_sites, strict=True)):
            return True

        for perm in automorphisms[1:]:
            if all(
                required[node] == -1 or required[node] == species_at_sites[perm[node]]
                for node in range(len(required))
            ):
                return True
        return False


def _match_instance_jax(
    fig: jax.Array,
    sp: jax.Array,
    required: jax.Array,
    perms: jax.Array,
) -> jax.Array:
    """Match a single instance species vector against its figure automorphisms."""
    n_figures = required.shape[0]
    max_perms = perms.shape[1]
    acc = jnp.zeros((), dtype=jnp.bool_)
    for f in range(n_figures):
        figure_match = jnp.zeros((), dtype=jnp.bool_)
        for p_idx in range(max_perms):
            perm_row = perms[f, p_idx, :]
            # A padded (all -1) automorphism row contributes nothing.
            row_valid = jnp.any(perm_row >= 0)
            perm_match = jnp.ones((), dtype=jnp.bool_)
            for n in range(required.shape[1]):
                pn = perm_row[n]
                perm_match = perm_match & (
                    (pn < 0) | (required[f, n] < 0) | (sp[pn] == required[f, n])
                )
            figure_match = figure_match | (row_valid & perm_match)
        acc = acc | ((fig == f) & figure_match)
    return acc


def _jit_energy_core(
    state: jax.Array,
    fig_idx: jax.Array,
    sites: jax.Array,
    energies: jax.Array,
    required: jax.Array,
    perms: jax.Array,
) -> jax.Array:
    """JIT core: vmap the automorphism-based species match over instances.

    ``required`` is ``(n_figures, max_arity)`` (padded -1 = no constraint)
    and ``perms`` is ``(n_figures, max_perms, max_arity)`` padded with -1
    rows that are skipped via the ``perm_value < 0`` validity mask.
    """

    species = state[jnp.maximum(sites, 0)]  # (n_instances, max_arity)
    matches = jax.vmap(lambda fig, sp: _match_instance_jax(fig, sp, required, perms))(
        fig_idx, species
    )
    return jnp.sum(jnp.where(matches, energies[fig_idx], 0.0))


# ActivationEnergyHook is canonically defined in hetkin.lattice.geometry and
# re-exported here for backwards compatibility.


class ProxFactorBarrier:
    """Coverage-dependent activation-energy modifier (experimental).

    Implements Zacros-style ``prox_factor`` semantics: the transition-state
    lateral interaction energy is interpolated between the initial and the
    final state,

        E_TS = (1 - omega) * E_initial + omega * E_final,

    so the effective activation energy is

        E_act = E_act^0 + omega * (E_final - E_initial)

    (Brønsted–Evans–Polanyi interpolation; ``omega = 0`` freezes the
    barrier against coverage changes, ``omega = 1`` makes it track the
    final-state lateral energy).  The base KMC rates already fold in the
    final-state lateral energy, ``rate = base * exp(-E_final / kT)``;
    :meth:`barrier_modifier` therefore returns the *net* modifier

        modifier = (omega - 1) * E_final - omega * E_initial

    so the hooked rate equals ``base * exp(-omega (E_final - E_initial)/kT)``.
    This keeps detailed balance intact: for a reversible forward/reverse
    pair the lateral-energy terms cancel to the exact Boltzmann factor
    when the two steps' prox factors sum to one (use ``0.5`` for both
    directions of a reversible pair).

    Capability level: experimental.  The modifier currently accounts for
    pair (2-body) lateral interactions only; higher-order lateral
    contributions to the transition state are not included (cluster and
    general-CE corrections stay applied at the final-state convention).

    Parameters
    ----------
    step_prox_factors:
        One prox factor per mechanism step, in ``kmc.mechanism`` order.

    Examples
    --------
    >>> barrier = ProxFactorBarrier([0.5, 0.5])   # reversible pair, detailed balance
    >>> barrier.bind(kmc)
    >>> kmc.set_activation_energy_hook(barrier)
    """

    def __init__(self, step_prox_factors: Sequence[float]) -> None:
        self._step_prox_factors = tuple(float(value) for value in step_prox_factors)
        self._bound = False

    def bind(self, kmc: EventDrivenKMC) -> None:
        """Bind to a KMC instance: resolve per-slot step attribution.

        One-time serial Python prep (outside the event loop): the slot
        layout mirrors ``EventDrivenKMC._build_event_slots`` — classic
        (1-site / 2-site) slots are laid out per mechanism step in order,
        followed by pattern (3+ site) slots.
        """
        if len(self._step_prox_factors) != len(kmc.mechanism):
            raise ValueError(
                "step_prox_factors length must match the number of mechanism steps "
                f"({len(kmc.mechanism)}), got {len(self._step_prox_factors)}"
            )

        classic_step_idx: list[int] = []
        pattern_step_idx: list[int] = []
        n_classic_expected = 0
        n_pattern_expected = 0
        for step_idx, step in enumerate(kmc.mechanism):
            step_pattern = getattr(step, "reaction_pattern", None)
            if step_pattern is not None and step_pattern.arity > 2:
                n_instances = len(
                    enumerate_pattern_instances(
                        cast(Lattice | MultiSiteLattice, kmc.lattice), step_pattern
                    )
                )
                pattern_step_idx.extend([step_idx] * n_instances)
                n_pattern_expected += n_instances
            else:
                order = len(step.surface_reactants)
                if order == 1:
                    n_slots = kmc.lattice.size
                elif order == 2:
                    n_slots = sum(
                        len(kmc.lattice.get_neighbors(site)) for site in range(kmc.lattice.size)
                    )
                else:
                    raise ValueError(
                        "unsupported surface participant count "
                        f"({order}) for step {step.label!r}"
                    )
                classic_step_idx.extend([step_idx] * n_slots)
                n_classic_expected += n_slots

        n_classic = int(kmc._event_site_a.shape[0])
        if n_classic_expected != n_classic:
            raise ValueError(
                "classic slot counting mismatch: expected "
                f"{n_classic_expected} slots, KMC has {n_classic}"
            )
        has_pattern = bool(getattr(kmc, "_has_pattern_events", False))
        n_pattern = int(kmc._pattern_event_sites.shape[0]) if has_pattern else 0
        if n_pattern_expected != n_pattern:
            raise ValueError(
                "pattern slot counting mismatch: expected "
                f"{n_pattern_expected} slots, KMC has {n_pattern}"
            )

        prox = jnp.asarray(self._step_prox_factors, dtype=float)
        self._classic_prox = prox[jnp.asarray(classic_step_idx, dtype=jnp.int32)]
        self._pattern_prox = prox[jnp.asarray(pattern_step_idx, dtype=jnp.int32)]
        self._has_pattern = has_pattern
        self._bound = True

    def barrier_modifier(
        self,
        state: jax.Array,
        kmc: EventDrivenKMC,
    ) -> jax.Array:
        """Per-event-slot barrier modifier in eV (pure JAX, traceable).

        The core rates already apply ``exp(-E_final / kT)``; the modifier
        converts that final-state convention into the requested
        transition-state interpolation:

            modifier = (omega - 1) * E_final - omega * E_initial

        where ``E_final`` is the pair-matrix post-event interaction energy
        of the event sites (``kmc._pair_interaction_corrections`` /
        ``kmc._pattern_event_corrections``) and ``E_initial`` the
        pre-event one (:meth:`_classic_lateral` / :meth:`_pattern_lateral`).
        The resulting hooked rate is
        ``base * exp(-omega * (E_final - E_initial) / kT)``.
        """
        if not self._bound:
            raise RuntimeError("ProxFactorBarrier must be bound to a KMC via bind() first")
        state = jnp.asarray(state, dtype=jnp.int32)
        classic_final = kmc._pair_interaction_corrections(state)
        classic_mod = (
            self._classic_prox - 1.0
        ) * classic_final - self._classic_prox * self._classic_lateral(state, kmc)
        if self._has_pattern:
            pattern_final = kmc._pattern_event_corrections(state)
            pattern_mod = (
                self._pattern_prox - 1.0
            ) * pattern_final - self._pattern_prox * self._pattern_lateral(state, kmc)
            return jnp.concatenate([classic_mod, pattern_mod])
        return classic_mod

    def _classic_lateral(self, state: jax.Array, kmc: EventDrivenKMC) -> jax.Array:
        """Initial-state lateral interaction energy for classic slots."""
        pair_matrix = kmc._pair_energy_matrix
        site_a = kmc._event_site_a
        site_b = kmc._event_site_b
        reactants = kmc._event_reactants  # (n, 2)
        is_pair = kmc._event_arity == 2
        safe_site_b = jnp.maximum(site_b, 0)

        neighbors_a = kmc.lattice.neighbor_matrix[site_a]
        valid_a = neighbors_a >= 0
        neighbor_codes_a = state[jnp.maximum(neighbors_a, 0)]
        lat_a = jnp.sum(
            jnp.where(valid_a, pair_matrix[reactants[:, 0, None], neighbor_codes_a], 0.0),
            axis=1,
        )

        neighbors_b = kmc.lattice.neighbor_matrix[safe_site_b]
        valid_b = neighbors_b >= 0
        neighbor_codes_b = state[jnp.maximum(neighbors_b, 0)]
        lat_b = jnp.sum(
            jnp.where(valid_b, pair_matrix[reactants[:, 1, None], neighbor_codes_b], 0.0),
            axis=1,
        )
        lat_b = jnp.where(is_pair, lat_b, 0.0)

        # The event's own (a, b) pair is counted in both lat_a and lat_b;
        # subtract one copy so each pair is counted exactly once.
        ab_pair = jnp.where(is_pair, pair_matrix[reactants[:, 0], reactants[:, 1]], 0.0)
        return lat_a + lat_b - ab_pair

    def _pattern_lateral(self, state: jax.Array, kmc: EventDrivenKMC) -> jax.Array:
        """Initial-state lateral interaction energy for pattern (3+ site) slots.

        Follows the same convention as the classic path: every pair that
        involves at least one reacting (reactant-role) pattern node is
        counted exactly once at the initial state.
        """
        pair_matrix = kmc._pair_energy_matrix
        sites = kmc._pattern_event_sites  # (n, max_pat), padded -1
        req_sp = kmc._pattern_event_reactant_sp  # (n, max_pat), -1 = bystander/pad
        is_reactant = (req_sp >= 0) & (sites >= 0)
        n_nodes = sites.shape[1]
        safe_sites = jnp.maximum(sites, 0)

        neighbors = kmc.lattice.neighbor_matrix[safe_sites]  # (n, max_pat, max_nb)
        valid_neighbor = neighbors >= 0
        neighbor_codes = state[jnp.maximum(neighbors, 0)]
        lat_node = jnp.sum(
            jnp.where(
                valid_neighbor & is_reactant[:, :, None],
                pair_matrix[jnp.maximum(req_sp[:, :, None], 0), neighbor_codes],
                0.0,
            ),
            axis=2,
        )
        lat_sum = jnp.sum(lat_node, axis=1)

        # Pairs of reacting nodes are counted once via the upper triangle.
        adjacency = jnp.any(
            neighbors[:, :, :, None] == sites[:, None, None, :], axis=2
        )  # (n, max_pat, max_pat)
        upper = jnp.arange(n_nodes)[:, None] < jnp.arange(n_nodes)[None, :]
        double = jnp.sum(
            jnp.where(
                is_reactant[:, :, None] & is_reactant[:, None, :] & adjacency & upper[None, :, :],
                pair_matrix[jnp.maximum(req_sp[:, :, None], 0), jnp.maximum(req_sp[:, None, :], 0)],
                0.0,
            ),
            axis=(1, 2),
        )
        return lat_sum - double


# ---------------------------------------------------------------------------
# Schema lowering: ClusterTermDef -> ClusterFigure
# ---------------------------------------------------------------------------


def cluster_figures_from_cluster_terms(
    cluster_terms: Sequence[ClusterTermDef],
    species_to_code: dict[str, int],
    site_type_to_code: dict[str, int] | None = None,
) -> list[ClusterFigure]:
    """Lower canonical :class:`ClusterTermDef` entries into general CE figures.

    - ``term.edges`` (when present) becomes the figure edge list verbatim,
      enabling 3+ body, long-range and site-type-variant figures.
    - Otherwise the legacy complete graph at ``term.neighbor_shell`` is used.
    - Energy follows the legacy convention: ``energy_ev * multiplicity``.
    - Site-type labels are translated via ``site_type_to_code``; labels that
      cannot be resolved fall back to ``-1`` (any site type).

    Terms whose species cannot be resolved in ``species_to_code`` are skipped
    (the caller must record the corresponding import loss).

    Parameters
    ----------
    cluster_terms:
        Canonical cluster terms from a :class:`LatticeModelDef`.
    species_to_code:
        Species token -> integer code mapping.
    site_type_to_code:
        Optional site-type label -> integer code mapping.

    Returns
    -------
    List of :class:`ClusterFigure` objects, one per resolvable term.
    """
    figures: list[ClusterFigure] = []
    for term in cluster_terms:
        species_codes = [species_to_code[sp] for sp in term.species if sp in species_to_code]
        if len(species_codes) != len(term.species):
            continue
        arity = len(species_codes)

        if term.edges is not None:
            edges = tuple((int(a), int(b), int(s)) for a, b, s in term.edges)
        else:
            shell = int(term.neighbor_shell)
            edges = tuple((i, j, shell) for i in range(arity) for j in range(i + 1, arity))

        st_codes: tuple[int, ...] | None = None
        if term.site_types is not None:
            resolved = []
            for st in term.site_types:
                if st is None:
                    resolved.append(-1)
                elif site_type_to_code is not None and st in site_type_to_code:
                    resolved.append(site_type_to_code[st])
                else:
                    resolved.append(-1)
            st_codes = tuple(resolved)

        figures.append(
            ClusterFigure(
                node_species=tuple(species_codes),
                edges=edges,
                energy_ev=float(term.energy_ev) * float(term.multiplicity),
                label="_".join(term.species),
                site_types=st_codes,
            )
        )
    return figures


# ---------------------------------------------------------------------------
# Lattice.get_neighbors_at_shell extension
# ---------------------------------------------------------------------------


def get_neighbors_at_shell(
    lattice: Lattice | MultiSiteLattice, index: int, shell: int
) -> list[int]:
    """Get neighbors at exactly the given shell distance via BFS.

    Parameters
    ----------
    lattice:
        A :class:`Lattice` or :class:`MultiSiteLattice` instance.
    index:
        Source site index.
    shell:
        Shell distance (1 = nearest neighbor, 2 = next-nearest, etc.).

    Returns
    -------
    List of site indices at exactly the given shell distance.
    """
    if shell < 1:
        return []
    visited: set[int] = {index}
    frontier = [index]
    for current_shell in range(1, shell + 1):
        next_frontier: list[int] = []
        for site in frontier:
            for nb in lattice.get_neighbors(site):
                if nb not in visited:
                    visited.add(nb)
                    next_frontier.append(nb)
        frontier = next_frontier
        if current_shell == shell:
            return frontier
    return []
