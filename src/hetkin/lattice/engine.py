#!/usr/bin/env python3
"""Core EventDrivenKMC engine and static runtime event slot compilation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from math import exp
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ElementaryStep
from hetkin.core._cache import BoundedIdentityCache
from hetkin.core.species import SpeciesRole, infer_species_role
from hetkin.core.units import K_B_EV
from hetkin.lattice.nanoparticle import NanoparticleGeometry

from . import rates as _kmc_rates, sampling as _kmc_sampling
from .geometry import (
    ActivationEnergyHook,
    ClusterExpansion,
    KMCTrajectory,
    Lattice,
    LatticeSnapshotGrid,
    MultiSiteLattice,
    RuntimeEventSlots,
    _as_float,
    _as_int,
    _ReactionPatternLike,
)

if TYPE_CHECKING:
    from .models import TemperatureProgramResult, TemperatureSchedule


class EventDrivenKMC:
    """Static-slot rejection-free KMC with JAX loops and batched sampling.

    Accepts either a :class:`Lattice` (single site type) or a
    :class:`MultiSiteLattice` (multiple site types).  When ``MultiSiteLattice``
    is used, :class:`ElementaryStep` objects may carry a ``site_types`` field
    that restricts which site-type each surface participant must occupy.
    """

    _runtime_step_slot_ranges: dict[int, tuple[int, int]]
    _event_step_indices: jax.Array

    _kmc_step_jit_cache: BoundedIdentityCache[Any] | None = None
    _simulate_steps_jit_cache: BoundedIdentityCache[Any] | None = None
    _simulate_traj_jit_cache: BoundedIdentityCache[Any] | None = None
    _process_count_loop_cache: BoundedIdentityCache[Any] | None = None
    _incremental_touch_cache: tuple[bool, jax.Array] | None = None
    _traces_jit_cache: BoundedIdentityCache[Any] | None = None
    _hybrid_euler_jit: BoundedIdentityCache[Any] | None = None

    def __init__(
        self,
        *,
        lattice: Lattice | MultiSiteLattice | NanoparticleGeometry,
        mechanism: Sequence[ElementaryStep],
        cluster_expansion: ClusterExpansion,
        temperature: float,
        pressure_bar: float | None = None,
        gas_composition: Mapping[str, float] | None = None,
        random_seed: int | None = None,
        pressure: float | None = None,
        molar_fractions: Mapping[str, float] | None = None,
        backend: str = "python_baseline",
    ) -> None:
        self.lattice = lattice
        self.mechanism = list(mechanism)
        self.cluster_expansion = cluster_expansion
        self.temperature = _as_float(temperature)
        self.pressure_bar = _as_float(
            pressure_bar if pressure_bar is not None else (pressure or 1.0)
        )
        self.gas_composition = dict(
            gas_composition if gas_composition is not None else (molar_fractions or {})
        )
        self.random_seed = 0 if random_seed is None else _as_int(random_seed)
        resolved_backend = str(backend).strip().lower()
        if resolved_backend not in {"python_baseline", "numba"}:
            raise ValueError(f"unsupported lattice backend {resolved_backend!r}")
        self.backend = resolved_backend
        if resolved_backend == "numba":
            from .numba_kernel import NUMBA_AVAILABLE

            self._numba_jitted = bool(NUMBA_AVAILABLE)
        else:
            self._numba_jitted = False

        self.site_token = self._infer_site_token()
        self.surface_species = self._ordered_surface_species()
        self.coverage_species = tuple(self.surface_species) + ("empty",)
        self._token_to_code = {self.site_token: 0}
        self._token_to_code.update(
            {token: idx + 1 for idx, token in enumerate(self.surface_species)}
        )
        self._code_to_token = {code: token for token, code in self._token_to_code.items()}
        self._pair_energy_matrix = self._build_pair_energy_matrix()
        self._has_pair_interactions = bool(np.any(np.asarray(self._pair_energy_matrix) != 0.0))
        # Site-type codes per site (for MultiSiteLattice and NanoparticleGeometry); None for plain Lattice
        if isinstance(lattice, (MultiSiteLattice, NanoparticleGeometry)):
            self._lattice_site_type_codes: jax.Array | None = lattice.site_type_codes
            self._site_type_to_code: dict[str, int] = lattice.type_to_code
        else:
            self._lattice_site_type_codes = None
            self._site_type_to_code = {}
        self._general_ce: object | None = None
        self._general_ce_touch_table: jax.Array | None = None
        self._build_event_slots()

        self._state = jnp.zeros((self.lattice.size,), dtype=jnp.int32)
        self._key: jax.Array = jax.random.PRNGKey(self.random_seed)
        self._ramp_pref_classic: jax.Array | None = None
        self._ramp_ea_classic: jax.Array | None = None
        self._ramp_pref_pattern: jax.Array | None = None
        self._ramp_ea_pattern: jax.Array | None = None
        self._ramp_total_rate_jit: Callable[..., Any] | None = None
        self._process_count_step_kernel: Callable[..., Any] | None = None
        self._reverse_step_map: dict[int, int | None] | None = None
        self._numba_slot_runner_cache: tuple[tuple[object, ...], object] | None = None
        self.time = 0.0
        self.step_number = 0

        # Pluggable additive activation-energy hook (see
        # set_activation_energy_hook).  None = default behavior.
        self._activation_energy_hook: ActivationEnergyHook | None = None

    def _infer_site_token(self) -> str:
        for step in self.mechanism:
            for token in (*step.reactants, *step.products):
                if infer_species_role(token) is SpeciesRole.SITE:
                    return token
        return "*"

    def _ordered_surface_species(self) -> tuple[str, ...]:
        seen: set[str] = set()
        ordered: list[str] = []
        for step in self.mechanism:
            for token in (*step.reactants, *step.products):
                role = infer_species_role(token)
                if role is SpeciesRole.SURFACE and token not in seen:
                    ordered.append(token)
                    seen.add(token)
        return tuple(ordered)

    def _build_pair_energy_matrix(self) -> jax.Array:
        size = len(self.surface_species) + 1
        matrix = jnp.zeros((size, size), dtype=float)
        # First: only simple nearest-neighbour 2-body cluster entries that can be
        # represented losslessly in the dense pair matrix (lower priority).
        for cluster in self.cluster_expansion.clusters:
            if len(cluster.species) != 2:
                continue
            if cluster.site_types is not None:
                continue
            if _as_int(cluster.neighbor_shell) != 1:
                continue
            if _as_int(cluster.multiplicity) != 1:
                continue
            left, right = cluster.species
            if left not in self._token_to_code or right not in self._token_to_code:
                continue
            lc = self._token_to_code[left]
            rc = self._token_to_code[right]
            matrix = matrix.at[lc, rc].set(_as_float(cluster.energy_ev))
            matrix = matrix.at[rc, lc].set(_as_float(cluster.energy_ev))
        # Then: explicit pair_energies dict (higher priority — overwrites clusters)
        for (left, right), value in self.cluster_expansion.pair_energies.items():
            if left not in self._token_to_code or right not in self._token_to_code:
                continue
            left_code = self._token_to_code[left]
            right_code = self._token_to_code[right]
            matrix = matrix.at[left_code, right_code].set(_as_float(value))
            matrix = matrix.at[right_code, left_code].set(_as_float(value))
        return matrix

    def _surface_codes(
        self,
        tokens: Sequence[str],
        *,
        fill_site: bool,
        expected: int,
    ) -> tuple[int, ...]:
        surface_tokens = [
            token
            for token in tokens
            if infer_species_role(token) in {SpeciesRole.SITE, SpeciesRole.SURFACE}
        ]
        if len(surface_tokens) > expected:
            raise NotImplementedError("HetKin KMC currently supports site arity up to 2")
        padded = list(surface_tokens)
        if fill_site:
            while len(padded) < expected:
                padded.append(self.site_token)
        return tuple(self._token_to_code[token] for token in padded)

    def _step_base_rate(self, step: ElementaryStep) -> float:
        barrier = max(_as_float(step.activation_energy), 0.0)
        thermal = exp(-barrier / (K_B_EV * self.temperature)) if barrier > 0.0 else 1.0
        gas_factor = 1.0
        if step.gas_reactants:
            gas_factor = self.pressure_bar
            for token in step.gas_reactants:
                gas_factor *= self.gas_composition.get(token, 0.0)
        return _as_float(step.pre_exponential) * thermal * gas_factor

    def _step_prefactor_and_barrier(self, step: ElementaryStep) -> tuple[float, float]:
        """Temperature-independent ``(prefactor, barrier)`` pair of a step.

        ``prefactor * exp(-barrier / (K_B_EV * T))`` reproduces
        :meth:`_step_base_rate` at every temperature: the prefactor carries
        the pre-exponential and the gas-phase factor (pressure times the
        product of gas mole fractions), while the barrier is the clamped
        activation energy.  Used to store per-slot Arrhenius parameters for
        temperature-programmed runs.
        """
        gas_factor = 1.0
        if step.gas_reactants:
            gas_factor = self.pressure_bar
            for token in step.gas_reactants:
                gas_factor *= self.gas_composition.get(token, 0.0)
        barrier = max(_as_float(step.activation_energy), 0.0)
        return _as_float(step.pre_exponential) * _as_float(gas_factor), barrier

    def _required_site_code(self, site_type: str | None) -> int:
        """Translate a site-type label to its integer code, or -1 for 'any'."""
        if site_type is None:
            return -1
        return self._site_type_to_code.get(site_type, -1)

    def _build_event_slots(self) -> None:
        pattern_matching = import_module("hetkin.lattice.pattern_matching")
        enumerate_pattern_instances = cast(
            Callable[
                [Lattice | MultiSiteLattice, _ReactionPatternLike],
                Sequence[Sequence[int]],
            ],
            pattern_matching.enumerate_pattern_instances,
        )

        site_a: list[int] = []
        site_b: list[int] = []
        arity: list[int] = []
        reactants: list[tuple[int, int]] = []
        products: list[tuple[int, int]] = []
        base_rates: list[float] = []
        prefactors: list[float] = []
        barriers_ev: list[float] = []
        req_type_a: list[int] = []  # required site type code for site_a (-1=any)
        req_type_b: list[int] = []  # required site type code for site_b (-1=any)
        is_diffusion: list[bool] = []
        classic_slot_counts: dict[int, int] = {}
        pattern_slot_counts: dict[int, int] = {}

        # Pattern-based event data (variable-width, for 3+ site patterns)
        pattern_event_sites: list[list[int]] = []
        pattern_event_reactant_sp: list[list[int]] = []
        pattern_event_product_sp: list[list[int]] = []
        pattern_event_req_types: list[list[int]] = []
        pattern_event_base_rates: list[float] = []
        pattern_event_prefactors: list[float] = []
        pattern_event_barriers_ev: list[float] = []
        pattern_event_arities: list[int] = []
        pattern_event_diffusion: list[bool] = []

        has_pattern_events = False

        for step_index, step in enumerate(self.mechanism):
            # Check for pattern-based reactions (3+ site)
            raw_step_pattern = getattr(step, "reaction_pattern", None)
            step_pattern: _ReactionPatternLike | None = None
            if raw_step_pattern is not None:
                raw_arity = getattr(raw_step_pattern, "arity", None)
                if not isinstance(raw_arity, int):
                    raise TypeError("reaction_pattern.arity must be an integer")
                step_pattern = cast(_ReactionPatternLike, raw_step_pattern)
            if step_pattern is not None:
                has_pattern_events = True
                base_rate = self._step_base_rate(step)
                step_pref, step_barrier = self._step_prefactor_and_barrier(step)
                instances = enumerate_pattern_instances(
                    cast(Lattice | MultiSiteLattice, self.lattice), step_pattern
                )
                pattern_slot_counts[step_index] = len(instances)
                all_nodes = step_pattern.all_nodes

                # Build reactant/product species and site-type arrays per node
                node_reactant_sp: list[int] = []
                node_product_sp: list[int] = []
                node_req_types: list[int] = []
                idx_to_pos: dict[int, int] = {}
                for pos, node in enumerate(all_nodes):
                    idx_to_pos[node.index] = pos
                    node_reactant_sp.append(node.species)
                    node_req_types.append(node.site_type if node.site_type is not None else -1)

                # Build product species: reactant-role nodes get transformed,
                # bystander nodes keep their reactant species (no change marker = -1)
                for _pos, node in enumerate(all_nodes):
                    if node.role == "bystander":
                        node_product_sp.append(-1)
                    else:
                        # Find this node in reactant_nodes and get its product
                        r_idx = next(
                            i
                            for i, rn in enumerate(step_pattern.reactant_nodes)
                            if rn.index == node.index
                        )
                        node_product_sp.append(step_pattern.product_species[r_idx])

                for inst_sites in instances:
                    pattern_event_sites.append(list(inst_sites))
                    pattern_event_reactant_sp.append(list(node_reactant_sp))
                    pattern_event_product_sp.append(list(node_product_sp))
                    pattern_event_req_types.append(list(node_req_types))
                    pattern_event_base_rates.append(base_rate)
                    pattern_event_prefactors.append(step_pref)
                    pattern_event_barriers_ev.append(step_barrier)
                    pattern_event_arities.append(step_pattern.arity)
                    pattern_event_diffusion.append(getattr(step, "is_diffusion", False))
                continue

            surface_reactants = tuple(step.surface_reactants)
            order = len(surface_reactants)
            if order > 2 and step_pattern is None:
                raise NotImplementedError(
                    "Reactions with 3+ surface participants require a "
                    "ReactionPattern (set via step.reaction_pattern)"
                )
            if order not in {1, 2}:
                raise NotImplementedError(
                    "HetKin KMC supports one-site and two-site events only "
                    "(or 3+ site via ReactionPattern)"
                )
            reactant_codes = self._surface_codes(step.reactants, fill_site=True, expected=order)
            product_codes = self._surface_codes(step.products, fill_site=True, expected=order)
            base_rate = self._step_base_rate(step)
            step_pref, step_barrier = self._step_prefactor_and_barrier(step)

            # Resolve site-type constraints from ElementaryStep.site_types
            step_site_types: tuple[str | None, ...] = (None, None)
            raw_site_types = getattr(step, "site_types", None)
            if raw_site_types is not None:
                st = tuple(raw_site_types)
                step_site_types = st + (None,) * (2 - len(st))
            rta = self._required_site_code(step_site_types[0])
            rtb = self._required_site_code(step_site_types[1])
            step_is_diffusion = step.is_diffusion

            if order == 1:
                classic_slot_counts[step_index] = self.lattice.size
                for site in range(self.lattice.size):
                    site_a.append(site)
                    site_b.append(-1)
                    arity.append(1)
                    reactants.append((reactant_codes[0], 0))
                    products.append((product_codes[0], 0))
                    base_rates.append(base_rate)
                    prefactors.append(step_pref)
                    barriers_ev.append(step_barrier)
                    req_type_a.append(rta)
                    req_type_b.append(-1)
                    is_diffusion.append(step_is_diffusion)
            else:
                # Directed-pair enumeration: each undirected pair {i,j} yields
                # both (i→j) and (j→i) slots.  For a fully symmetric 2-site
                # step (reactants AND products identical on both sites) the two
                # slots describe the SAME physical transition, so the per-slot
                # rate must be halved to match per-undirected-pair conventions
                # used by common lattice-event conventions. For asymmetric steps each directed slot
                # encodes a distinct transition and the full rate is retained.
                is_symmetric = (
                    reactant_codes[0] == reactant_codes[1]
                    and product_codes[0] == product_codes[1]
                    and rta == rtb
                )
                slot_rate = base_rate * (0.5 if is_symmetric else 1.0)
                slot_pref = step_pref * (0.5 if is_symmetric else 1.0)
                classic_slot_counts[step_index] = sum(
                    len(self.lattice.get_neighbors(site)) for site in range(self.lattice.size)
                )
                for site in range(self.lattice.size):
                    for neighbor in self.lattice.get_neighbors(site):
                        site_a.append(site)
                        site_b.append(neighbor)
                        arity.append(2)
                        reactants.append((reactant_codes[0], reactant_codes[1]))
                        products.append((product_codes[0], product_codes[1]))
                        base_rates.append(slot_rate)
                        prefactors.append(slot_pref)
                        barriers_ev.append(step_barrier)
                        req_type_a.append(rta)
                        req_type_b.append(rtb)
                        is_diffusion.append(step_is_diffusion)

        # Persist the exact runtime slot layout once.  Event tracing and
        # hybrid aggregation must not independently re-enumerate patterns:
        # a mixed mechanism is physically stored as classic slots followed
        # by pattern slots, not in mechanism order.
        step_slot_ranges: dict[int, tuple[int, int]] = {}
        slot = 0
        for step_index in range(len(self.mechanism)):
            if step_index in classic_slot_counts:
                count = classic_slot_counts[step_index]
                step_slot_ranges[step_index] = (slot, slot + count)
                slot += count
        for step_index in range(len(self.mechanism)):
            if step_index in pattern_slot_counts:
                count = pattern_slot_counts[step_index]
                step_slot_ranges[step_index] = (slot, slot + count)
                slot += count
        self._runtime_step_slot_ranges = step_slot_ranges
        self._event_step_indices = jnp.asarray(
            [
                step_index
                for step_index, (start, end) in step_slot_ranges.items()
                for _ in range(end - start)
            ],
            dtype=jnp.int32,
        )

        self._event_site_a = jnp.asarray(site_a, dtype=jnp.int32)
        self._event_site_b = jnp.asarray(site_b, dtype=jnp.int32)
        self._event_arity = jnp.asarray(arity, dtype=jnp.int32)
        # Reactant/product rows are always 2-tuples; keep the arrays 2-D even
        # when there are no classic events (pattern-only mechanisms), so the
        # column indexing ``[:, 0]`` used by the correction paths is valid.
        reactants_arr = jnp.asarray(reactants, dtype=jnp.int32)
        products_arr = jnp.asarray(products, dtype=jnp.int32)
        self._event_reactants = (
            reactants_arr if reactants_arr.ndim == 2 else reactants_arr.reshape((0, 2))
        )
        self._event_products = (
            products_arr if products_arr.ndim == 2 else products_arr.reshape((0, 2))
        )
        self._event_base_rates = jnp.asarray(base_rates, dtype=float)
        # Per-slot Arrhenius parameters (temperature independent): they
        # reproduce ``base_rates`` at the construction temperature via
        # ``prefactors * exp(-barriers_ev / (K_B_EV * temperature))`` and
        # are consumed by temperature-programmed run control (see
        # ``_capture_ramp_rate_profile``).
        self._event_prefactors = jnp.asarray(prefactors, dtype=float)
        self._event_barriers_ev = jnp.asarray(barriers_ev, dtype=float)
        self._event_req_type_a = jnp.asarray(req_type_a, dtype=jnp.int32)
        self._event_req_type_b = jnp.asarray(req_type_b, dtype=jnp.int32)
        self._diffusion_event_mask = jnp.asarray(is_diffusion, dtype=jnp.bool_)

        # Build pattern event arrays (variable-width, padded with -1)
        if has_pattern_events and pattern_event_sites:
            max_pat = max(len(s) for s in pattern_event_sites)

            def _pad(rows: list[list[int]], width: int, fill: int = -1) -> np.ndarray:
                arr = np.full((len(rows), width), fill, dtype=np.int32)
                for i, row in enumerate(rows):
                    arr[i, : len(row)] = row
                return arr

            self._pattern_event_sites = jnp.asarray(
                _pad(pattern_event_sites, max_pat), dtype=jnp.int32
            )
            self._pattern_event_reactant_sp = jnp.asarray(
                _pad(pattern_event_reactant_sp, max_pat), dtype=jnp.int32
            )
            self._pattern_event_product_sp = jnp.asarray(
                _pad(pattern_event_product_sp, max_pat), dtype=jnp.int32
            )
            self._pattern_event_req_types = jnp.asarray(
                _pad(pattern_event_req_types, max_pat), dtype=jnp.int32
            )
            self._pattern_event_base_rates = jnp.asarray(pattern_event_base_rates, dtype=float)
            self._pattern_event_prefactors = jnp.asarray(pattern_event_prefactors, dtype=float)
            self._pattern_event_barriers_ev = jnp.asarray(pattern_event_barriers_ev, dtype=float)
            self._pattern_event_arities = jnp.asarray(pattern_event_arities, dtype=jnp.int32)
            self._pattern_event_diffusion = jnp.asarray(pattern_event_diffusion, dtype=jnp.bool_)
            self._max_pattern_size = max_pat
            self._has_pattern_events = True
        else:
            self._has_pattern_events = False
            self._max_pattern_size = 0
        if getattr(self, "_general_ce", None) is not None:
            self._refresh_general_ce_touch_table()

    def runtime_event_slots(self) -> RuntimeEventSlots:
        """Return the materialized one/two-site event slot layout.

        The arrays follow the exact runtime slot order used by the JAX
        kernel (classic slots in mechanism order); ``step_indices`` maps
        each slot to its mechanism step.  Pattern-event slots (3+ site
        mechanisms) are excluded from this view.
        """
        return RuntimeEventSlots(
            site_a=np.asarray(self._event_site_a, dtype=np.int32),
            site_b=np.asarray(self._event_site_b, dtype=np.int32),
            arity=np.asarray(self._event_arity, dtype=np.int32),
            reactants=np.asarray(self._event_reactants, dtype=np.int32),
            products=np.asarray(self._event_products, dtype=np.int32),
            base_rates=np.asarray(self._event_base_rates, dtype=float),
            req_type_a=np.asarray(self._event_req_type_a, dtype=np.int32),
            req_type_b=np.asarray(self._event_req_type_b, dtype=np.int32),
            step_indices=np.asarray(self._event_step_indices, dtype=np.int32),
            diffusion=np.asarray(self._diffusion_event_mask, dtype=np.bool_),
        )

    def set_activation_energy_hook(self, hook: ActivationEnergyHook | None) -> None:
        """Attach a pluggable additive activation-energy modifier.

        The hook is applied at the step-rate computation site only — the
        event loop is never touched.  When set, ``hook.barrier_modifier(
        state, kmc)`` must return one barrier modifier (eV) per event slot
        (classic slots followed by pattern-event slots), and the per-slot
        rate becomes ``rate * exp(-modifier / kT)``.  Pass ``None`` to
        restore the default (no modification).  Hooks must be traceable
        (pure JAX ops) because rate evaluation may run under ``jax.jit``.

        A concrete experimental implementation with Zacros-style
        ``prox_factor`` semantics is provided by
        :class:`~hetkin.lattice.cluster_expansion.ProxFactorBarrier`.
        """
        self._activation_energy_hook = hook

    def _refresh_general_ce_touch_table(self) -> None:
        from hetkin.lattice.cluster_expansion import GeneralClusterExpansion

        gce = getattr(self, "_general_ce", None)
        if not isinstance(gce, GeneralClusterExpansion):
            self._general_ce_touch_table = None
            return
        self._general_ce_touch_table = gce.build_event_touch_table(
            np.asarray(self._event_site_a, dtype=np.int32),
            np.asarray(self._event_site_b, dtype=np.int32),
            np.asarray(self._event_arity, dtype=np.int32),
        )

    def set_general_cluster_expansion(self, gce: object | None) -> None:
        """Attach a :class:`GeneralClusterExpansion` for energy corrections.

        When set, ``_general_ce_interaction_corrections`` is used alongside the
        pair-energy matrix.  Pass ``None`` to revert to the bounded built-in
        cluster logic only.
        """
        self._general_ce = gce
        self._kmc_step_jit_cache = None
        self._process_count_step_kernel = None
        if gce is None:
            self._general_ce_touch_table = None
        else:
            self._refresh_general_ce_touch_table()

    def _general_ce_interaction_corrections(self, state: jax.Array) -> jax.Array:
        """Compute interaction corrections using the attached GeneralClusterExpansion.

        The correction is the post-event interaction energy of the event
        sites using precomputed touching-cluster index tables so it stays
        purely JAX-traceable without host transfers or a-b double counting.
        """
        from hetkin.lattice.cluster_expansion import GeneralClusterExpansion

        if not isinstance(self._general_ce, GeneralClusterExpansion):
            raise RuntimeError("general cluster expansion is not attached")
        if self._general_ce_touch_table is None:
            self._refresh_general_ce_touch_table()
        touch_table = self._general_ce_touch_table
        assert touch_table is not None
        return self._general_ce.events_energy_contribution_jax(
            state,
            self._event_site_a,
            self._event_site_b,
            self._event_products[:, 0],
            self._event_products[:, 1],
            self._event_arity,
            touch_table,
        )

    def _interaction_corrections(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._interaction_corrections(self, state)

    def _pair_interaction_corrections(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._pair_interaction_corrections(self, state)

    def _cluster_interaction_corrections(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._cluster_interaction_corrections(self, state)

    def _pattern_event_corrections(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._pattern_event_corrections(self, state)

    def _pattern_event_rates(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._pattern_event_rates(self, state)

    def _event_rates(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._event_rates(self, state)

    def _supports_incremental_rates(self) -> bool:
        return _kmc_rates._supports_incremental_rates(self)

    def _get_incremental_touch_table(self) -> tuple[jax.Array, bool]:
        return _kmc_rates._get_incremental_touch_table(self)

    def _subset_classic_event_rates(
        self, state: jax.Array, safe_slots: jax.Array, *, has_pair: bool
    ) -> jax.Array:
        return _kmc_rates._subset_classic_event_rates(self, state, safe_slots, has_pair=has_pair)

    def _segment_tree_params(self) -> tuple[int, int]:
        return _kmc_rates._segment_tree_params(self)

    def _build_segment_tree(self, init_rates: jax.Array, *, tree_cap: int, depth: int) -> jax.Array:
        return _kmc_rates._build_segment_tree(self, init_rates, tree_cap=tree_cap, depth=depth)

    def _kmc_step_incremental(
        self,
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
        return _kmc_rates._kmc_step_incremental(
            self,
            state,
            time,
            key,
            tree,
            touch_table,
            has_pair=has_pair,
            tree_cap=tree_cap,
            depth=depth,
        )

    def _apply_activation_energy_hook(self, rates: jax.Array, state: jax.Array) -> jax.Array:
        return _kmc_rates._apply_activation_energy_hook(self, rates, state)

    def _apply_event(self, state: jax.Array, event_index: jax.Array) -> jax.Array:
        return _kmc_rates._apply_event(self, state, event_index)

    def _apply_classic_event(self, state: jax.Array, event_index: jax.Array) -> jax.Array:
        return _kmc_rates._apply_classic_event(self, state, event_index)

    def _apply_pattern_event(self, state: jax.Array, pat_idx: jax.Array) -> jax.Array:
        return _kmc_rates._apply_pattern_event(self, state, pat_idx)

    def _kmc_step_with_event(
        self, state: jax.Array, time: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return _kmc_rates._kmc_step_with_event(self, state, time, key)

    def _kmc_step(
        self, state: jax.Array, time: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _kmc_rates._kmc_step(self, state, time, key)

    def _coverage_vector(self, state: jax.Array) -> jax.Array:
        return _kmc_rates._coverage_vector(self, state)

    def _simulate_steps(
        self, *, initial_state: jax.Array, initial_time: float, key: jax.Array, steps: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _kmc_sampling._simulate_steps(
            self, initial_state=initial_state, initial_time=initial_time, key=key, steps=steps
        )

    def _simulate_trajectory_at_steps(
        self, *, key: jax.Array, sample_steps: jax.Array
    ) -> KMCTrajectory:
        return _kmc_sampling._simulate_trajectory_at_steps(self, key=key, sample_steps=sample_steps)

    def snapshot_grid(self) -> LatticeSnapshotGrid:
        return _kmc_sampling.snapshot_grid(self)

    def _state_to_snapshot_frame(self, state: jax.Array) -> np.ndarray:
        return _kmc_sampling._state_to_snapshot_frame(self, state)

    def step(self) -> None:
        return _kmc_sampling.step(self)

    def run(self, *, steps: int) -> int:
        return _kmc_sampling.run(self, steps=steps)

    def run_with_process_counts(self, *, steps: int) -> tuple[int, np.ndarray]:
        return _kmc_sampling.run_with_process_counts(self, steps=steps)

    def run_many(self, *, keys: jax.Array, steps: int) -> jax.Array:
        return _kmc_sampling.run_many(self, keys=keys, steps=steps)

    def _step_jit_for_temperature(self) -> Callable[..., Any]:
        return _kmc_sampling._step_jit_for_temperature(self)

    def run_with_snapshots(
        self, *, steps: int, snapshot_every: int = 1, key: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array]:
        return _kmc_sampling.run_with_snapshots(
            self, steps=steps, snapshot_every=snapshot_every, key=key
        )

    def run_trajectory(self, *, key: jax.Array, steps: int, sample_count: int) -> KMCTrajectory:
        return _kmc_sampling.run_trajectory(self, key=key, steps=steps, sample_count=sample_count)

    def run_trajectory_at_steps(self, *, key: jax.Array, sample_steps: jax.Array) -> KMCTrajectory:
        return _kmc_sampling.run_trajectory_at_steps(self, key=key, sample_steps=sample_steps)

    def coverages(self) -> dict[str, float]:
        return _kmc_sampling.coverages(self)

    def get_coverage(self) -> dict[str, float]:
        return _kmc_sampling.get_coverage(self)

    def _capture_ramp_rate_profile(self) -> None:
        return _kmc_sampling._capture_ramp_rate_profile(self)

    def _sum_rates_at_temperature(
        self, state: jax.Array, temperature: Any, modifier: jax.Array | None
    ) -> jax.Array:
        return _kmc_sampling._sum_rates_at_temperature(self, state, temperature, modifier)

    def _rates_at_temperature(
        self, state: jax.Array, temperature: float, modifier: jax.Array | None = None
    ) -> jax.Array:
        return _kmc_sampling._rates_at_temperature(self, state, temperature, modifier)

    @staticmethod
    def _simpson_step(
        f: Callable[[float], float], a: float, b: float, fa: float, fb: float, fm: float
    ) -> float:
        return _kmc_sampling._simpson_step(f, a, b, fa, fb, fm)

    def _adaptive_simpson(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        fa: float,
        fb: float,
        fm: float,
        whole: float,
        tol: float,
        depth: int,
    ) -> float:
        return _kmc_sampling._adaptive_simpson(self, f, a, b, fa, fb, fm, whole, tol, depth)

    def _solve_event_time(
        self,
        state: jax.Array,
        schedule: TemperatureSchedule,
        t0: float,
        r0: float,
        eta: float,
        total_rate_fn: Callable[[Any, Any, Any], Any],
        modifier: jax.Array,
        tau_max: float,
        max_iterations: int,
        quad_depth: int = 28,
    ) -> float:
        return _kmc_sampling._solve_event_time(
            self,
            state,
            schedule,
            t0,
            r0,
            eta,
            total_rate_fn,
            modifier,
            tau_max,
            max_iterations,
            quad_depth,
        )

    def run_temperature_program(
        self,
        *,
        schedule: TemperatureSchedule,
        t_end: float,
        max_events: int = 2000000,
        wall_time_budget_s: float | None = None,
        recorder: object | None = None,
        start_time: float | None = None,
        quadrature_subdivisions: int = 4,
        max_nr_iterations: int = 60,
        wall_clock: Callable[[], float] | None = None,
    ) -> TemperatureProgramResult:
        return _kmc_sampling.run_temperature_program(
            self,
            schedule=schedule,
            t_end=t_end,
            max_events=max_events,
            wall_time_budget_s=wall_time_budget_s,
            recorder=recorder,
            start_time=start_time,
            quadrature_subdivisions=quadrature_subdivisions,
            max_nr_iterations=max_nr_iterations,
            wall_clock=wall_clock,
        )

    def run_with_reporting(self, *, steps: int, recorder: object | None) -> int:
        return _kmc_sampling.run_with_reporting(self, steps=steps, recorder=recorder)
