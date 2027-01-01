#!/usr/bin/env python3
"""Event-rate evaluation and incremental Fenwick/segment-tree KMC step kernels."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core.units import K_B_EV

from .geometry import (
    _EPS,
    _as_float,
    _as_int,
    _finite_rate_exponent,
)

if TYPE_CHECKING:
    from .engine import EventDrivenKMC


def _interaction_corrections(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    pair_corr = kmc._pair_interaction_corrections(state)
    # Use general CE if attached, otherwise fall back to bounded logic
    gce = getattr(kmc, "_general_ce", None)
    if gce is not None:
        cluster_corr = kmc._general_ce_interaction_corrections(state)
    else:
        cluster_corr = kmc._cluster_interaction_corrections(state)
    return pair_corr + cluster_corr


def _pair_interaction_corrections(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    """Pair-interaction correction for 1-site and 2-site events.

    The correction is the post-event interaction energy of pairs that
    involve at least one event site, with every pair counted exactly
    once.  In particular the event's own (a, b) pair is included in both
    ``corr_a`` (from site a) and ``corr_b`` (from site b); one copy is
    subtracted below so it is never double-counted.

    Neighbor-matrix padding entries (``-1``, possible for
    :class:`MultiSiteLattice` with non-uniform coordination numbers) are
    clamped for indexing and masked out, so they contribute nothing.
    """
    site_a = kmc._event_site_a
    site_b = kmc._event_site_b
    prod_a = kmc._event_products[:, 0]
    prod_b = kmc._event_products[:, 1]
    is_pair = site_b >= 0

    neighbors_a = kmc.lattice.neighbor_matrix[site_a]
    valid_a = neighbors_a >= 0
    neighbor_codes_a = state[jnp.maximum(neighbors_a, 0)]
    neighbor_codes_a = jnp.where(
        is_pair[:, None] & (neighbors_a == site_b[:, None]),
        prod_b[:, None],
        neighbor_codes_a,
    )
    corr_a = jnp.sum(
        jnp.where(
            valid_a,
            kmc._pair_energy_matrix[prod_a[:, None], neighbor_codes_a],
            0.0,
        ),
        axis=1,
    )

    safe_site_b = jnp.maximum(site_b, 0)
    neighbors_b = kmc.lattice.neighbor_matrix[safe_site_b]
    valid_b = neighbors_b >= 0
    neighbor_codes_b = state[jnp.maximum(neighbors_b, 0)]
    neighbor_codes_b = jnp.where(
        neighbors_b == site_a[:, None],
        prod_a[:, None],
        neighbor_codes_b,
    )
    corr_b = jnp.sum(
        jnp.where(
            valid_b,
            kmc._pair_energy_matrix[prod_b[:, None], neighbor_codes_b],
            0.0,
        ),
        axis=1,
    )
    corr_b = jnp.where(is_pair, corr_b, 0.0)

    # The event's own (a, b) pair is counted in both corr_a and corr_b;
    # subtract one copy so each pair is counted exactly once.
    ab_pair = jnp.where(is_pair, kmc._pair_energy_matrix[prod_a, prod_b], 0.0)
    return corr_a + corr_b - ab_pair


def _cluster_interaction_corrections(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    if not kmc.cluster_expansion.clusters:
        return jnp.zeros_like(kmc._event_base_rates)

    corrections = jnp.zeros_like(kmc._event_base_rates)
    site_a = kmc._event_site_a
    site_b = kmc._event_site_b
    safe_site_b = jnp.maximum(site_b, 0)
    prod_a = kmc._event_products[:, 0]
    prod_b = kmc._event_products[:, 1]
    event_is_pair = kmc._event_arity == 2
    lattice_site_types = kmc._lattice_site_type_codes
    actual_type_a = lattice_site_types[site_a] if lattice_site_types is not None else None
    actual_type_b = lattice_site_types[safe_site_b] if lattice_site_types is not None else None
    neighbors_a = kmc.lattice.neighbor_matrix[site_a]
    neighbors_b = kmc.lattice.neighbor_matrix[safe_site_b]

    for cluster in kmc.cluster_expansion.clusters:
        arity = len(cluster.species)
        if any(species not in kmc._token_to_code for species in cluster.species):
            continue
        if arity > 3:
            continue
        if _as_int(cluster.neighbor_shell) != 1:
            continue

        cluster_codes = tuple(kmc._token_to_code[species] for species in cluster.species)
        cluster_site_types = cluster.site_types or (None,) * arity
        required_type_codes = tuple(
            kmc._required_site_code(site_type) for site_type in cluster_site_types
        )
        energy = _as_float(cluster.energy_ev) * _as_float(cluster.multiplicity)

        if arity == 1:
            anchor_a = prod_a == cluster_codes[0]
            if actual_type_a is not None and required_type_codes[0] >= 0:
                anchor_a = anchor_a & (actual_type_a == required_type_codes[0])
            anchor_b = event_is_pair & (prod_b == cluster_codes[0])
            if actual_type_b is not None and required_type_codes[0] >= 0:
                anchor_b = anchor_b & (actual_type_b == required_type_codes[0])
            corrections = corrections + energy * (anchor_a.astype(float) + anchor_b.astype(float))
            continue

        if arity == 2:
            if cluster.site_types is None and _as_int(cluster.multiplicity) == 1:
                continue
            c0, c1 = cluster_codes
            t0, t1 = required_type_codes
            safe_nb_a = jnp.maximum(neighbors_a, 0)
            valid_nb_a = neighbors_a >= 0
            sp_nb_a = jnp.where(
                event_is_pair[:, None] & (neighbors_a == site_b[:, None]),
                prod_b[:, None],
                state[safe_nb_a],
            )
            fwd_a = (prod_a[:, None] == c0) & (sp_nb_a == c1)
            rev_a = (prod_a[:, None] == c1) & (sp_nb_a == c0)
            if actual_type_a is not None and lattice_site_types is not None:
                nb_type_a = lattice_site_types[safe_nb_a]
                if t0 >= 0:
                    fwd_a = fwd_a & (actual_type_a[:, None] == t0)
                    rev_a = rev_a & (nb_type_a == t0)
                if t1 >= 0:
                    fwd_a = fwd_a & (nb_type_a == t1)
                    rev_a = rev_a & (actual_type_a[:, None] == t1)
            count_a = jnp.sum(valid_nb_a & (fwd_a | rev_a), axis=1, dtype=float)

            safe_nb_b = jnp.maximum(neighbors_b, 0)
            valid_nb_b = (
                event_is_pair[:, None] & (neighbors_b >= 0) & (neighbors_b != site_a[:, None])
            )
            sp_nb_b = state[safe_nb_b]
            fwd_b = (prod_b[:, None] == c0) & (sp_nb_b == c1)
            rev_b = (prod_b[:, None] == c1) & (sp_nb_b == c0)
            if actual_type_b is not None and lattice_site_types is not None:
                nb_type_b = lattice_site_types[safe_nb_b]
                if t0 >= 0:
                    fwd_b = fwd_b & (actual_type_b[:, None] == t0)
                    rev_b = rev_b & (nb_type_b == t0)
                if t1 >= 0:
                    fwd_b = fwd_b & (nb_type_b == t1)
                    rev_b = rev_b & (actual_type_b[:, None] == t1)
            count_b = jnp.sum(valid_nb_b & (fwd_b | rev_b), axis=1, dtype=float)

            corrections = corrections + energy * (count_a + count_b)
            continue

        # arity == 3 nearest-neighbour triangles touching the changed site(s).
        c0, c1, c2 = cluster_codes
        t0, t1, t2 = required_type_codes
        k_cols = neighbors_a.shape[1]
        upper_k = jnp.arange(k_cols)[:, None] < jnp.arange(k_cols)[None, :]
        nbr_mat = kmc.lattice.neighbor_matrix

        def _triangle_match(
            sp_a: jax.Array,
            sp_1: jax.Array,
            sp_2: jax.Array,
            ta: jax.Array | None,
            tp1: jax.Array | None,
            tp2: jax.Array | None,
            _cluster_codes: tuple[int, ...] = tuple(cluster_codes),
            _required_type_codes: tuple[int, ...] = tuple(required_type_codes),
        ) -> jax.Array:
            matched = jnp.zeros(sp_1.shape, dtype=jnp.bool_)
            for p0, p1, p2 in (
                (0, 1, 2),
                (0, 2, 1),
                (1, 0, 2),
                (1, 2, 0),
                (2, 0, 1),
                (2, 1, 0),
            ):
                codes_p = (_cluster_codes[p0], _cluster_codes[p1], _cluster_codes[p2])
                types_p = (
                    _required_type_codes[p0],
                    _required_type_codes[p1],
                    _required_type_codes[p2],
                )
                m = (sp_a == codes_p[0]) & (sp_1 == codes_p[1]) & (sp_2 == codes_p[2])
                if ta is not None and tp1 is not None and tp2 is not None:
                    if types_p[0] >= 0:
                        m = m & (ta == types_p[0])
                    if types_p[1] >= 0:
                        m = m & (tp1 == types_p[1])
                    if types_p[2] >= 0:
                        m = m & (tp2 == types_p[2])
                matched = matched | m
            return matched

        safe_nb_a = jnp.maximum(neighbors_a, 0)
        nb1_a = safe_nb_a[:, :, None]
        nb2_a = safe_nb_a[:, None, :]
        valid_pair_a = (
            (neighbors_a[:, :, None] >= 0) & (neighbors_a[:, None, :] >= 0) & upper_k[None, :, :]
        )
        edge_a = jnp.any(nbr_mat[nb1_a] == nb2_a[..., None], axis=-1)
        tri_a = valid_pair_a & edge_a
        sp_nb_a = jnp.where(
            event_is_pair[:, None] & (neighbors_a == site_b[:, None]),
            prod_b[:, None],
            state[safe_nb_a],
        )
        ta_grid = None if actual_type_a is None else actual_type_a[:, None, None]
        tp1_a = None if lattice_site_types is None else lattice_site_types[nb1_a]
        tp2_a = None if lattice_site_types is None else lattice_site_types[nb2_a]
        count_tri_a = jnp.sum(
            tri_a
            & _triangle_match(
                prod_a[:, None, None],
                sp_nb_a[:, :, None],
                sp_nb_a[:, None, :],
                ta_grid,
                tp1_a,
                tp2_a,
            ),
            axis=(1, 2),
            dtype=float,
        )

        safe_nb_b = jnp.maximum(neighbors_b, 0)
        nb1_b = safe_nb_b[:, :, None]
        nb2_b = safe_nb_b[:, None, :]
        valid_pair_b = (
            event_is_pair[:, None, None]
            & (neighbors_b[:, :, None] >= 0)
            & (neighbors_b[:, None, :] >= 0)
            & (neighbors_b[:, :, None] != site_a[:, None, None])
            & (neighbors_b[:, None, :] != site_a[:, None, None])
            & upper_k[None, :, :]
        )
        edge_b = jnp.any(nbr_mat[nb1_b] == nb2_b[..., None], axis=-1)
        tri_b = valid_pair_b & edge_b
        sp_nb_b = state[safe_nb_b]
        tb_grid = None if actual_type_b is None else actual_type_b[:, None, None]
        tp1_b = None if lattice_site_types is None else lattice_site_types[nb1_b]
        tp2_b = None if lattice_site_types is None else lattice_site_types[nb2_b]
        count_tri_b = jnp.sum(
            tri_b
            & _triangle_match(
                prod_b[:, None, None],
                sp_nb_b[:, :, None],
                sp_nb_b[:, None, :],
                tb_grid,
                tp1_b,
                tp2_b,
            ),
            axis=(1, 2),
            dtype=float,
        )
        corrections = corrections + energy * (count_tri_a + count_tri_b)
    return corrections


def _pattern_event_corrections(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    """Pair-interaction correction for pattern (3+ site) events.

    Follows the same convention as :meth:`_pair_interaction_corrections`:
    the correction is the post-event interaction energy of pairs that
    involve at least one changed (reactant-role) pattern node, with each
    pair counted exactly once.

    - Pairs where both endpoints are reactant nodes are lattice
      neighbours (guaranteed by the pattern edges) and are counted once
      via the upper triangle of the node-pair matrix.
    - Pairs between a reactant node and an unchanged neighbour (ordinary
      lattice site or bystander pattern node) are counted once from the
      reactant side; bystander species are unchanged so the post-event
      code is the current state code.
    - Padded slots (``-1``) and empty products (code 0) contribute
      nothing.

    Returns a 1-D array of length ``n_pattern_events``.
    """
    sites = kmc._pattern_event_sites  # (E, max_pat), padded with -1
    prods = kmc._pattern_event_product_sp  # (E, max_pat), -1 = bystander/pad
    is_reactant = prods >= 0  # (E, max_pat)
    n_nodes = sites.shape[1]

    safe_sites = jnp.maximum(sites, 0)
    neighbors = kmc.lattice.neighbor_matrix[safe_sites]  # (E, max_pat, max_nb)
    valid_neighbor = neighbors >= 0
    neighbor_codes = state[jnp.maximum(neighbors, 0)]  # (E, max_pat, max_nb)

    # Pair term: adjacent reactant-node pairs, counted once (j > i).
    adjacency = jnp.any(
        neighbors[:, :, :, None] == sites[:, None, None, :], axis=2
    )  # (E, max_pat, max_pat): sites[e, j] in neighbours of sites[e, i]
    upper = jnp.arange(n_nodes)[:, None] < jnp.arange(n_nodes)[None, :]
    pair_term = jnp.sum(
        jnp.where(
            is_reactant[:, :, None] & is_reactant[:, None, :] & adjacency & upper[None, :, :],
            kmc._pair_energy_matrix[
                jnp.maximum(prods[:, :, None], 0), jnp.maximum(prods[:, None, :], 0)
            ],
            0.0,
        ),
        axis=(1, 2),
    )

    # Neighbour term: reactant node vs unchanged neighbour that is not
    # another reactant node.
    reactant_sites = jnp.where(is_reactant, safe_sites, -1)
    is_reactant_neighbour = jnp.any(
        neighbors[:, :, :, None] == reactant_sites[:, None, None, :], axis=3
    )  # (E, max_pat, max_nb)
    neighbour_term = jnp.sum(
        jnp.where(
            is_reactant[:, :, None] & valid_neighbor & ~is_reactant_neighbour,
            kmc._pair_energy_matrix[jnp.maximum(prods[:, :, None], 0), neighbor_codes],
            0.0,
        ),
        axis=(1, 2),
    )

    return pair_term + neighbour_term


def _pattern_event_rates(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    """Compute rates for pattern-based events (3+ site patterns).

    Rates carry the same lateral-interaction correction as classic
    events: ``base_rate * exp(-correction / kT)``.

    Returns a 1-D rate vector of length ``n_pattern_events``.
    """
    if not kmc._has_pattern_events:
        return jnp.array([], dtype=float)

    # sites shape: (n_pat_events, max_pat_size), padded with -1
    sites = kmc._pattern_event_sites
    req_sp = kmc._pattern_event_reactant_sp
    req_types = kmc._pattern_event_req_types

    # Clamp site indices for safe indexing (pad slots map to site 0)
    safe_sites = jnp.maximum(sites, 0)  # (n, max_pat)
    site_valid = sites >= 0  # (n, max_pat) — True for real nodes

    # Species check: state[site] must match req_sp (or req_sp == -1)
    state_at_sites = state[safe_sites]  # (n, max_pat)
    species_ok = (req_sp < 0) | (state_at_sites == req_sp)
    species_ok = species_ok | (~site_valid)  # padded slots always ok
    all_species_ok = jnp.all(species_ok, axis=1)

    # Site-type check
    if kmc._lattice_site_type_codes is not None:
        actual_types = kmc._lattice_site_type_codes[safe_sites]  # (n, max_pat)
        type_ok = (req_types < 0) | (actual_types == req_types)
        type_ok = type_ok | (~site_valid)
        all_type_ok = jnp.all(type_ok, axis=1)
    else:
        all_type_ok = jnp.ones(sites.shape[0], dtype=jnp.bool_)

    valid = all_species_ok & all_type_ok
    corrections = kmc._pattern_event_corrections(state)
    rates = kmc._pattern_event_base_rates * jnp.exp(
        _finite_rate_exponent(-corrections / (K_B_EV * kmc.temperature))
    )
    return jnp.where(valid, rates, 0.0)


def _event_rates(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    state_a = state[kmc._event_site_a]
    safe_site_b = jnp.maximum(kmc._event_site_b, 0)
    state_b = state[safe_site_b]
    valid_single = (kmc._event_arity == 1) & (state_a == kmc._event_reactants[:, 0])
    valid_pair = (
        (kmc._event_arity == 2)
        & (state_a == kmc._event_reactants[:, 0])
        & (state_b == kmc._event_reactants[:, 1])
    )
    valid = valid_single | valid_pair

    # Site-type filtering (only active for MultiSiteLattice)
    if kmc._lattice_site_type_codes is not None:
        actual_type_a = kmc._lattice_site_type_codes[kmc._event_site_a]
        actual_type_b = kmc._lattice_site_type_codes[safe_site_b]
        type_ok_a = (kmc._event_req_type_a < 0) | (actual_type_a == kmc._event_req_type_a)
        type_ok_b = (kmc._event_req_type_b < 0) | (actual_type_b == kmc._event_req_type_b)
        valid = valid & type_ok_a & type_ok_b

    gce = getattr(kmc, "_general_ce", None)
    has_pair = getattr(kmc, "_has_pair_interactions", True)
    if not has_pair and not kmc.cluster_expansion.clusters and gce is None:
        classic_rates = jnp.where(valid, kmc._event_base_rates, 0.0)
    else:
        corrections = kmc._interaction_corrections(state)
        rates = kmc._event_base_rates * jnp.exp(
            _finite_rate_exponent(-corrections / (K_B_EV * kmc.temperature))
        )
        classic_rates = jnp.where(valid, rates, 0.0)

    if not kmc._has_pattern_events:
        combined = classic_rates
    else:
        pattern_rates = kmc._pattern_event_rates(state)
        combined = jnp.concatenate([classic_rates, pattern_rates])

    return kmc._apply_activation_energy_hook(combined, state)


def _supports_incremental_rates(kmc: EventDrivenKMC) -> bool:
    """True when classic event rates depend only on a bounded site neighborhood."""
    return (
        not kmc._has_pattern_events
        and getattr(kmc, "_general_ce", None) is None
        and kmc._activation_energy_hook is None
        and not kmc.cluster_expansion.clusters
    )


def _get_incremental_touch_table(kmc: EventDrivenKMC) -> tuple[jax.Array, bool]:
    """Return ``(site_touch_slots, has_pair_energies)`` for O(1) rate updates."""
    has_pair = bool(getattr(kmc, "_has_pair_interactions", True))
    cached = getattr(kmc, "_incremental_touch_cache", None)
    if cached is not None and cached[0] == has_pair:
        return cached[1], has_pair

    n_sites = int(kmc.lattice.size)
    n_events = int(kmc._event_site_a.shape[0])
    sa_np = np.asarray(kmc._event_site_a, dtype=np.int32)
    sb_np = np.asarray(kmc._event_site_b, dtype=np.int32)

    # Direct slots touching each site.
    direct: list[list[int]] = [[] for _ in range(n_sites)]
    for slot in range(n_events):
        direct[int(sa_np[slot])].append(slot)
        if sb_np[slot] >= 0:
            direct[int(sb_np[slot])].append(slot)

    if has_pair:
        neighbors_np = np.asarray(kmc.lattice.neighbor_matrix, dtype=np.int32)
        expanded: list[list[int]] = []
        for site in range(n_sites):
            seen = set(direct[site])
            for nb in neighbors_np[site]:
                if nb >= 0:
                    seen.update(direct[int(nb)])
            expanded.append(sorted(seen))
        per_site = expanded
    else:
        per_site = direct

    max_touch = max((len(slots) for slots in per_site), default=1)
    table = np.full((n_sites, max_touch), n_events, dtype=np.int32)
    for site, slots in enumerate(per_site):
        if slots:
            table[site, : len(slots)] = np.asarray(slots, dtype=np.int32)
    table_jax = jnp.asarray(table, dtype=jnp.int32)
    kmc._incremental_touch_cache = (has_pair, table_jax)
    return table_jax, has_pair


def _subset_classic_event_rates(
    kmc: EventDrivenKMC,
    state: jax.Array,
    safe_slots: jax.Array,
    *,
    has_pair: bool,
) -> jax.Array:
    """Evaluate exact event rates for a compact fixed-shape list of slot indices."""
    site_a = kmc._event_site_a[safe_slots]
    site_b = kmc._event_site_b[safe_slots]
    arity = kmc._event_arity[safe_slots]
    reactants = kmc._event_reactants[safe_slots]
    products = kmc._event_products[safe_slots]
    base_rates = kmc._event_base_rates[safe_slots]

    state_a = state[site_a]
    safe_site_b = jnp.maximum(site_b, 0)
    state_b = state[safe_site_b]
    valid = ((arity == 1) & (state_a == reactants[:, 0])) | (
        (arity == 2) & (state_a == reactants[:, 0]) & (state_b == reactants[:, 1])
    )
    if kmc._lattice_site_type_codes is not None:
        actual_a = kmc._lattice_site_type_codes[site_a]
        actual_b = kmc._lattice_site_type_codes[safe_site_b]
        req_a = kmc._event_req_type_a[safe_slots]
        req_b = kmc._event_req_type_b[safe_slots]
        valid = valid & ((req_a < 0) | (actual_a == req_a)) & ((req_b < 0) | (actual_b == req_b))

    if not has_pair:
        return jnp.where(valid, base_rates, 0.0)

    prod_a = products[:, 0]
    prod_b = products[:, 1]
    is_pair = site_b >= 0
    neighbors_a = kmc.lattice.neighbor_matrix[site_a]
    valid_a = neighbors_a >= 0
    neighbor_codes_a = state[jnp.maximum(neighbors_a, 0)]
    neighbor_codes_a = jnp.where(
        is_pair[:, None] & (neighbors_a == site_b[:, None]),
        prod_b[:, None],
        neighbor_codes_a,
    )
    corr_a = jnp.sum(
        jnp.where(valid_a, kmc._pair_energy_matrix[prod_a[:, None], neighbor_codes_a], 0.0),
        axis=1,
    )
    neighbors_b = kmc.lattice.neighbor_matrix[safe_site_b]
    valid_b = neighbors_b >= 0
    neighbor_codes_b = state[jnp.maximum(neighbors_b, 0)]
    neighbor_codes_b = jnp.where(
        neighbors_b == site_a[:, None],
        prod_a[:, None],
        neighbor_codes_b,
    )
    corr_b = jnp.sum(
        jnp.where(valid_b, kmc._pair_energy_matrix[prod_b[:, None], neighbor_codes_b], 0.0),
        axis=1,
    )
    corr_b = jnp.where(is_pair, corr_b, 0.0)
    ab_pair = jnp.where(is_pair, kmc._pair_energy_matrix[prod_a, prod_b], 0.0)
    corrections = corr_a + corr_b - ab_pair
    rates = base_rates * jnp.exp(_finite_rate_exponent(-corrections / (K_B_EV * kmc.temperature)))
    return jnp.where(valid, rates, 0.0)


def _segment_tree_params(kmc: EventDrivenKMC) -> tuple[int, int]:
    n_events = int(kmc._event_site_a.shape[0])
    tree_cap = 1 << max(int(math.ceil(math.log2(max(n_events, 1)))), 1)
    depth = int(math.log2(tree_cap))
    return tree_cap, depth


def _build_segment_tree(
    kmc: EventDrivenKMC,
    init_rates: jax.Array,
    *,
    tree_cap: int,
    depth: int,
) -> jax.Array:
    n_events = int(kmc._event_site_a.shape[0])
    tree = jnp.zeros((2 * tree_cap + 1,), dtype=float)
    if n_events > 0:
        tree = tree.at[tree_cap : tree_cap + n_events].set(init_rates)
    for level in range(depth - 1, -1, -1):
        start = 1 << level
        end = 1 << (level + 1)
        left_children = tree[2 * start : 2 * end : 2]
        right_children = tree[2 * start + 1 : 2 * end + 1 : 2]
        tree = tree.at[start:end].set(left_children + right_children)
    return tree


def _kmc_step_incremental(
    kmc: EventDrivenKMC,
    state: jax.Array,
    time: jax.Array,
    key: jax.Array,
    tree: jax.Array,
    touch_table: jax.Array,
    *,
    has_pair: bool,
    tree_cap: int,
    depth: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    n_events = int(kmc._event_site_a.shape[0])
    total_rate = tree[1]
    active_total = (total_rate > 0.0) & jnp.isfinite(total_rate)
    choice_key, wait_key, next_key = jax.random.split(key, 3)

    def advance(
        _: None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        threshold = jax.random.uniform(choice_key, dtype=float) * total_rate
        node = jnp.asarray(1, dtype=jnp.int32)
        rem = threshold
        for _lvl in range(depth):
            left = node * 2
            lval = tree[left]
            rval = tree[left + 1]
            go_right = (rem >= lval) & (rval > 0.0)
            rem = jnp.where(go_right, jnp.maximum(rem - lval, 0.0), rem)
            node = jnp.where(go_right, left + 1, left)
        event_index = jnp.clip(node - tree_cap, 0, n_events - 1).astype(jnp.int32)
        next_state = kmc._apply_classic_event(state, event_index)
        sa = kmc._event_site_a[event_index]
        sb = kmc._event_site_b[event_index]
        slots_a = touch_table[sa]
        slots_b = jax.lax.cond(
            sb >= 0,
            lambda idx: touch_table[idx],
            lambda _idx: jnp.full_like(slots_a, n_events),
            jnp.maximum(sb, 0),
        )
        touched = jnp.concatenate([slots_a, slots_b])
        is_valid = touched < n_events
        safe_slots = jnp.minimum(touched, max(n_events - 1, 0))
        updated = kmc._subset_classic_event_rates(next_state, safe_slots, has_pair=has_pair)
        leaf_nodes = tree_cap + safe_slots
        leaf_targets = jnp.where(is_valid, leaf_nodes, 2 * tree_cap)
        next_tree = tree.at[leaf_targets].set(jnp.where(is_valid, updated, 0.0))
        for lvl in range(1, depth + 1):
            parents = jnp.where(is_valid, leaf_nodes >> lvl, 0)
            left_c = next_tree[2 * parents]
            right_c = next_tree[2 * parents + 1]
            next_tree = next_tree.at[parents].set(jnp.where(is_valid, left_c + right_c, 0.0))
        wait = -jnp.log(jnp.maximum(jax.random.uniform(wait_key, dtype=float), _EPS)) / total_rate
        return next_state, time + wait, next_key, jnp.array(True), event_index, next_tree

    def stalled(
        _: None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return (
            state,
            time,
            next_key,
            jnp.array(False),
            jnp.asarray(0, dtype=jnp.int32),
            tree,
        )

    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        jax.lax.cond(active_total, advance, stalled, operand=None),
    )


def _apply_activation_energy_hook(
    kmc: EventDrivenKMC,
    rates: jax.Array,
    state: jax.Array,
) -> jax.Array:
    """Additively apply the pluggable activation-energy hook (if any).

    The hook contributes a per-slot barrier modifier in eV which is
    folded into the rate as ``exp(-modifier / kT)``.  With no hook
    attached the rates pass through unchanged.
    """
    hook = kmc._activation_energy_hook
    if hook is None:
        return rates
    modifier = hook.barrier_modifier(state, kmc)
    return rates * jnp.exp(_finite_rate_exponent(-modifier / (K_B_EV * kmc.temperature)))


def _apply_event(kmc: EventDrivenKMC, state: jax.Array, event_index: jax.Array) -> jax.Array:
    if not kmc._has_pattern_events:
        return kmc._apply_classic_event(state, event_index)

    n_classic = kmc._event_site_a.shape[0]
    if n_classic == 0:
        # Pattern-only mechanism: there are no classic slots, so every
        # event index is a pattern event (and the classic branch below
        # cannot even be traced, since it would index an empty array).
        return kmc._apply_pattern_event(state, event_index)

    def classic_branch(current: jax.Array) -> jax.Array:
        return kmc._apply_classic_event(current, event_index)

    def pattern_branch(current: jax.Array) -> jax.Array:
        pat_idx = event_index - n_classic
        return kmc._apply_pattern_event(current, pat_idx)

    is_pattern = event_index >= n_classic
    return cast(
        jax.Array,
        jax.lax.cond(is_pattern, pattern_branch, classic_branch, state),
    )


def _apply_classic_event(
    kmc: EventDrivenKMC, state: jax.Array, event_index: jax.Array
) -> jax.Array:
    """Apply a classic 1-site or 2-site event."""
    site_a = kmc._event_site_a[event_index]
    site_b = kmc._event_site_b[event_index]
    products = kmc._event_products[event_index]

    def apply_single(current: jax.Array) -> jax.Array:
        return current.at[site_a].set(products[0])

    def apply_pair(current: jax.Array) -> jax.Array:
        return current.at[jnp.asarray([site_a, site_b], dtype=jnp.int32)].set(products)

    branch = jnp.where(site_b >= 0, 1, 0)
    return cast(jax.Array, jax.lax.switch(branch, (apply_single, apply_pair), state))


def _apply_pattern_event(kmc: EventDrivenKMC, state: jax.Array, pat_idx: jax.Array) -> jax.Array:
    """Apply a pattern-based event (3+ site)."""
    sites = kmc._pattern_event_sites[pat_idx]  # (max_pat_size,)
    prod_sp = kmc._pattern_event_product_sp[pat_idx]  # (max_pat_size,)

    # Apply product species where prod_sp >= 0 and site >= 0
    def body_fn(
        carry: jax.Array,
        x: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        current = carry
        site_idx, new_sp = x
        is_valid = (site_idx >= 0) & (new_sp >= 0)
        safe_site = jnp.maximum(site_idx, 0)
        updated = current.at[safe_site].set(new_sp)
        current = jnp.where(is_valid, updated, current)
        return current, None

    result, _ = jax.lax.scan(body_fn, state, (sites, prod_sp))
    return result


def _kmc_step_with_event(
    kmc: EventDrivenKMC,
    state: jax.Array,
    time: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    rates = kmc._event_rates(state)
    total_rate = jnp.sum(rates)
    # A non-finite total rate (unclipped pathological interactions) must
    # stall exactly like a zero total rate instead of dividing wait=0.
    active_total = (total_rate > 0.0) & jnp.isfinite(total_rate)
    choice_key, wait_key, next_key = jax.random.split(key, 3)

    def advance(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        threshold = jax.random.uniform(choice_key, dtype=float) * total_rate
        cumulative = jnp.cumsum(rates)
        # searchsorted(side="right") picks the first event whose cumulative
        # rate *strictly exceeds* the threshold: zero-rate slots can never
        # be selected (argmax picked slot 0 when u == 0.0) and float64
        # cumsum drift below the threshold falls through to the last slot
        # instead of silently firing event 0.
        event_index = jnp.clip(
            jnp.searchsorted(cumulative, threshold, side="right"),
            0,
            cumulative.shape[0] - 1,
        ).astype(jnp.int32)
        next_state = kmc._apply_event(state, event_index)
        wait = -jnp.log(jnp.maximum(jax.random.uniform(wait_key, dtype=float), _EPS)) / total_rate
        return next_state, time + wait, next_key, jnp.array(True), event_index

    def stalled(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return state, time, next_key, jnp.array(False), jnp.asarray(0, dtype=jnp.int32)

    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        jax.lax.cond(active_total, advance, stalled, operand=None),
    )


def _kmc_step(
    kmc: EventDrivenKMC,
    state: jax.Array,
    time: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    next_state, next_time, next_key, active, _ = kmc._kmc_step_with_event(state, time, key)
    return next_state, next_time, next_key, active


def _coverage_vector(kmc: EventDrivenKMC, state: jax.Array) -> jax.Array:
    counts = jnp.bincount(state, length=len(kmc.surface_species) + 1)
    occupied = counts[1:] / kmc.lattice.size
    empty = counts[0:1] / kmc.lattice.size
    return jnp.concatenate([occupied, empty])
