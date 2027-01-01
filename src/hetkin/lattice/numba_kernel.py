"""Optional Numba CPU primitives for the production lattice KMC loop."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
import math
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import identity_token
from hetkin.core.units import K_B_EV

from .event_catalog import EventCatalog, LatticeState
from .geometry import _EPS, KMCTrajectory
from .random_stream import random_float64
from .reference_kernel import KMCEventRecord, ReferenceKMC

if TYPE_CHECKING:
    from .engine import EventDrivenKMC

_MASK_64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
_REPLICA_MIX = 0xD2B74407B1CE6E93


def _load_numba_njit() -> Any:
    try:  # Numba is an optional ``lattice``/``perf`` dependency.
        return getattr(import_module("numba"), "njit", None)
    except (ImportError, OSError, RuntimeError):  # pragma: no cover - environment fallback
        return None


njit: Any = _load_numba_njit()
NUMBA_AVAILABLE = njit is not None


def _fenwick_sample_impl(tree: np.ndarray, size: int, target: float) -> int:
    index = 0
    bit = 1
    while (bit << 1) <= size:
        bit <<= 1
    while bit:
        next_index = index + bit
        if next_index <= size and tree[next_index] <= target:
            target -= tree[next_index]
            index = next_index
        bit >>= 1
    return index


def _random_float64_numba_impl(seed: int, replica_id: int, counter: int) -> float:
    seed_u = np.uint64(seed)
    replica_u = np.uint64(replica_id + 1)
    counter_u = np.uint64(counter + 1)
    value = seed_u ^ (replica_u * np.uint64(_REPLICA_MIX))
    value ^= counter_u * np.uint64(_GOLDEN_GAMMA)
    value += np.uint64(_GOLDEN_GAMMA)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(_MIX_A)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(_MIX_B)
    value ^= value >> np.uint64(31)
    return (float(value >> np.uint64(11)) + 0.5) / float(1 << 53)


if NUMBA_AVAILABLE:
    fenwick_sample_numba = cast(
        Callable[[np.ndarray, int, float], int],
        njit(cache=True)(_fenwick_sample_impl),
    )
    random_float64_numba = cast(
        Callable[[int, int, int], float],
        njit(cache=True)(_random_float64_numba_impl),
    )
else:
    fenwick_sample_numba = _fenwick_sample_impl
    random_float64_numba = random_float64


class NumbaKMC(ReferenceKMC):
    """CPU backend sharing exact catalog, stream, and event semantics.

    The control loop deliberately remains identical to :class:`ReferenceKMC`;
    the logarithmic sampling primitive is compiled with Numba when the optional
    dependency is usable.  If Numba is absent, the class remains a deterministic
    compatibility backend so checkpoints and parity tests do not depend on an
    optional installation.
    """

    backend_name = "numba_cpu"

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
        super().__init__(
            catalog,
            initial_state,
            rate_parameters,
            temperature_k=temperature_k,
            seed=seed,
            replica_id=replica_id,
            counter=counter,
        )
        self.is_jitted = NUMBA_AVAILABLE

    def step(self) -> KMCEventRecord | None:
        """Execute one event using the Numba-compatible Fenwick sampler."""
        total = self.sampler.total
        if total <= 0.0:
            return None
        selection = self.random_stream.random()
        waiting = self.random_stream.random()
        event_index = int(
            fenwick_sample_numba(self.sampler._tree, len(self.sampler), selection * total)
        )
        if self.propensities[event_index] <= 0.0:
            # Extreme rate-scale roundoff in incremental Fenwick sums can land
            # on a disabled zero-propensity event; rebuild from authoritative
            # propensities and resample with the same uniform draw.
            self.sampler._rebuild()
            total = self.sampler.total
            if total <= 0.0:
                return None
            event_index = int(
                fenwick_sample_numba(self.sampler._tree, len(self.sampler), selection * total)
            )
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


def _fenwick_build_impl(rates: np.ndarray, n_events: int, tree: np.ndarray) -> None:
    for idx in range(n_events + 1):
        tree[idx] = 0.0
    for idx in range(1, n_events + 1):
        tree[idx] = rates[idx - 1]
    for idx in range(1, n_events + 1):
        parent = idx + (idx & -idx)
        if parent <= n_events:
            tree[parent] += tree[idx]


def _fenwick_update_impl(
    tree: np.ndarray,
    rates: np.ndarray,
    n_events: int,
    slot: int,
    new_rate: float,
) -> None:
    delta = new_rate - rates[slot]
    if delta == 0.0:
        return
    rates[slot] = new_rate
    idx = slot + 1
    while idx <= n_events:
        tree[idx] += delta
        idx += idx & -idx


def _fenwick_total_impl(tree: np.ndarray, n_events: int) -> float:
    total = 0.0
    idx = n_events
    while idx > 0:
        total += tree[idx]
        idx -= idx & -idx
    return total


def _slot_rate_impl(
    slot: int,
    state: np.ndarray,
    site_a: np.ndarray,
    site_b: np.ndarray,
    arity: np.ndarray,
    reactants: np.ndarray,
    products: np.ndarray,
    base_rates: np.ndarray,
    has_site_types: bool,
    site_type_codes: np.ndarray,
    req_type_a: np.ndarray,
    req_type_b: np.ndarray,
    has_pair: bool,
    neighbor_matrix: np.ndarray,
    pair_energy_matrix: np.ndarray,
    inv_kbt: float,
) -> float:
    sa = int(site_a[slot])
    sb = int(site_b[slot])
    if arity[slot] == 1:
        if state[sa] != reactants[slot, 0]:
            return 0.0
    else:
        if state[sa] != reactants[slot, 0] or state[sb] != reactants[slot, 1]:
            return 0.0

    if has_site_types:
        rta = int(req_type_a[slot])
        if rta >= 0 and state[sa] >= 0 and site_type_codes[sa] != rta:
            return 0.0
        rtb = int(req_type_b[slot])
        if rtb >= 0 and sb >= 0 and site_type_codes[sb] != rtb:
            return 0.0

    rate = float(base_rates[slot])
    if not has_pair:
        return rate

    pa = int(products[slot, 0])
    pb = int(products[slot, 1])
    corr = 0.0
    n_nbr = neighbor_matrix.shape[1]
    for k in range(n_nbr):
        nb = int(neighbor_matrix[sa, k])
        if nb >= 0:
            code = pb if (sb >= 0 and nb == sb) else int(state[nb])
            corr += float(pair_energy_matrix[pa, code])
    if sb >= 0:
        for k in range(n_nbr):
            nb = int(neighbor_matrix[sb, k])
            if nb >= 0:
                code = pa if nb == sa else int(state[nb])
                corr += float(pair_energy_matrix[pb, code])
        corr -= float(pair_energy_matrix[pa, pb])
    exp_arg = -corr * inv_kbt
    if exp_arg > 700.0:
        exp_arg = 700.0
    elif exp_arg < -700.0:
        exp_arg = -700.0
    return rate * math.exp(exp_arg)


if NUMBA_AVAILABLE:
    _slot_fenwick_build = cast(
        Callable[[np.ndarray, int, np.ndarray], None],
        njit(cache=True)(_fenwick_build_impl),
    )
    _slot_fenwick_update = cast(
        Callable[[np.ndarray, np.ndarray, int, int, float], None],
        njit(cache=True)(_fenwick_update_impl),
    )
    _slot_fenwick_total = cast(
        Callable[[np.ndarray, int], float],
        njit(cache=True)(_fenwick_total_impl),
    )
    _slot_rate_eval = cast(Any, njit(cache=True)(_slot_rate_impl))
    _slot_random_float64 = random_float64_numba
else:
    _slot_fenwick_build = _fenwick_build_impl
    _slot_fenwick_update = _fenwick_update_impl
    _slot_fenwick_total = _fenwick_total_impl
    _slot_rate_eval = _slot_rate_impl
    _slot_random_float64 = random_float64


def _rebuild_slot_fenwick_impl(
    state: np.ndarray,
    rates: np.ndarray,
    tree: np.ndarray,
    n_events: int,
    site_a: np.ndarray,
    site_b: np.ndarray,
    arity: np.ndarray,
    reactants: np.ndarray,
    products: np.ndarray,
    base_rates: np.ndarray,
    has_site_types: bool,
    site_type_codes: np.ndarray,
    req_type_a: np.ndarray,
    req_type_b: np.ndarray,
    has_pair: bool,
    neighbor_matrix: np.ndarray,
    pair_energy_matrix: np.ndarray,
    inv_kbt: float,
) -> float:
    for e in range(n_events):
        rates[e] = _slot_rate_eval(
            e,
            state,
            site_a,
            site_b,
            arity,
            reactants,
            products,
            base_rates,
            has_site_types,
            site_type_codes,
            req_type_a,
            req_type_b,
            has_pair,
            neighbor_matrix,
            pair_energy_matrix,
            inv_kbt,
        )
    _slot_fenwick_build(rates, n_events, tree)
    return _slot_fenwick_total(tree, n_events)


_slot_rebuild_fenwick = (
    cast(Any, njit(cache=True)(_rebuild_slot_fenwick_impl))
    if NUMBA_AVAILABLE
    else _rebuild_slot_fenwick_impl
)


def _run_kmc_chunk_numba_impl(
    state: np.ndarray,
    rates: np.ndarray,
    tree: np.ndarray,
    n_events: int,
    site_a: np.ndarray,
    site_b: np.ndarray,
    arity: np.ndarray,
    reactants: np.ndarray,
    products: np.ndarray,
    base_rates: np.ndarray,
    has_site_types: bool,
    site_type_codes: np.ndarray,
    req_type_a: np.ndarray,
    req_type_b: np.ndarray,
    has_pair: bool,
    neighbor_matrix: np.ndarray,
    pair_energy_matrix: np.ndarray,
    inv_kbt: float,
    touch_table: np.ndarray,
    step_indices: np.ndarray,
    counts: np.ndarray,
    n_steps: int,
    time_in: float,
    seed: int,
    rng_counter: int,
) -> tuple[float, int, int]:
    if n_steps <= 0 or n_events <= 0:
        return time_in, 0, rng_counter
    time_out = time_in
    executed = 0
    max_touch = touch_table.shape[1]
    for step_idx in range(n_steps):
        if (step_idx & 2047) == 2047:
            total = _slot_rebuild_fenwick(
                state,
                rates,
                tree,
                n_events,
                site_a,
                site_b,
                arity,
                reactants,
                products,
                base_rates,
                has_site_types,
                site_type_codes,
                req_type_a,
                req_type_b,
                has_pair,
                neighbor_matrix,
                pair_energy_matrix,
                inv_kbt,
            )
        else:
            total = _slot_fenwick_total(tree, n_events)
        if total <= 0.0 or not math.isfinite(total):
            break
        u_choice = _slot_random_float64(seed, 0, rng_counter)
        u_wait = _slot_random_float64(seed, 0, rng_counter + 1)
        rng_counter += 2
        ev = fenwick_sample_numba(tree, n_events, u_choice * total)
        if ev < 0 or ev >= n_events or rates[ev] <= 0.0:
            total = _slot_rebuild_fenwick(
                state,
                rates,
                tree,
                n_events,
                site_a,
                site_b,
                arity,
                reactants,
                products,
                base_rates,
                has_site_types,
                site_type_codes,
                req_type_a,
                req_type_b,
                has_pair,
                neighbor_matrix,
                pair_energy_matrix,
                inv_kbt,
            )
            if total <= 0.0 or not math.isfinite(total):
                break
            ev = fenwick_sample_numba(tree, n_events, u_choice * total)
            if ev < 0 or ev >= n_events or rates[ev] <= 0.0:
                found = -1
                for idx in range(n_events - 1, -1, -1):
                    if rates[idx] > 0.0:
                        found = idx
                        break
                if found < 0:
                    break
                ev = found

        if u_wait < 1.0e-12:
            u_wait = 1.0e-12
        time_out += -math.log(u_wait) / total

        sa = int(site_a[ev])
        sb = int(site_b[ev])
        state[sa] = products[ev, 0]
        if arity[ev] == 2 and sb >= 0:
            state[sb] = products[ev, 1]
        counts[step_indices[ev]] += 1
        executed += 1

        for k in range(max_touch):
            slot = int(touch_table[sa, k])
            if slot >= n_events:
                break
            new_rate = _slot_rate_eval(
                slot,
                state,
                site_a,
                site_b,
                arity,
                reactants,
                products,
                base_rates,
                has_site_types,
                site_type_codes,
                req_type_a,
                req_type_b,
                has_pair,
                neighbor_matrix,
                pair_energy_matrix,
                inv_kbt,
            )
            _slot_fenwick_update(tree, rates, n_events, slot, new_rate)

        if arity[ev] == 2 and sb >= 0:
            for k in range(max_touch):
                slot = int(touch_table[sb, k])
                if slot >= n_events:
                    break
                new_rate = _slot_rate_eval(
                    slot,
                    state,
                    site_a,
                    site_b,
                    arity,
                    reactants,
                    products,
                    base_rates,
                    has_site_types,
                    site_type_codes,
                    req_type_a,
                    req_type_b,
                    has_pair,
                    neighbor_matrix,
                    pair_energy_matrix,
                    inv_kbt,
                )
                _slot_fenwick_update(tree, rates, n_events, slot, new_rate)

    return time_out, executed, rng_counter


_run_kmc_chunk_numba = (
    cast(Any, njit(cache=True)(_run_kmc_chunk_numba_impl))
    if NUMBA_AVAILABLE
    else _run_kmc_chunk_numba_impl
)


def _seed_and_advance_key(key: jax.Array, steps: int) -> tuple[int, jax.Array]:
    try:
        arr = jax.random.key_data(key)
    except (TypeError, ValueError, AttributeError):
        arr = key
    data = np.asarray(arr, dtype=np.uint32).reshape(-1)
    if data.size >= 2:
        seed = ((int(data[1]) & 0x7FFFFFFF) << 32) | int(data[0])
    elif data.size == 1:
        seed = int(data[0])
    else:
        seed = 0
    seed &= 0x7FFFFFFFFFFFFFFF
    next_key = jax.random.fold_in(key, max(int(steps), 1))
    return seed, next_key


class NumbaSlotKMC:
    """Canonical slot-based Fenwick CPU runner for :class:`EventDrivenKMC`.

    Supports exact classic 1/2-site events, ``MultiSiteLattice`` /
    ``NanoparticleGeometry`` site-type constraints, and nearest-neighbor pair
    interactions via an ``@njit``-compiled Fenwick tree kernel when Numba is
    installed (falling back to the identical pure-NumPy Fenwick loop when
    Numba is absent). Mechanisms with cluster interactions, patterns, or
    activation hooks fall back per step to ``kmc._event_rates``.
    """

    def __init__(self, kmc: EventDrivenKMC) -> None:
        self.kmc = kmc
        self.is_jitted = NUMBA_AVAILABLE
        self.n_events = int(kmc._event_site_a.shape[0])
        self.n_mech = len(kmc.mechanism)
        self.n_sites = int(kmc.lattice.size)
        self.incremental_supported = kmc._supports_incremental_rates()
        self.site_a = np.ascontiguousarray(kmc._event_site_a, dtype=np.int32)
        self.site_b = np.ascontiguousarray(kmc._event_site_b, dtype=np.int32)
        self.arity = np.ascontiguousarray(kmc._event_arity, dtype=np.int32)
        self.reactants = np.ascontiguousarray(kmc._event_reactants, dtype=np.int32)
        self.products = np.ascontiguousarray(kmc._event_products, dtype=np.int32)
        self.base_rates = np.ascontiguousarray(kmc._event_base_rates, dtype=np.float64)
        self.step_indices = np.ascontiguousarray(kmc._event_step_indices, dtype=np.int32)
        self.has_site_types = kmc._lattice_site_type_codes is not None
        self.site_type_codes = (
            np.ascontiguousarray(kmc._lattice_site_type_codes, dtype=np.int32)
            if kmc._lattice_site_type_codes is not None
            else np.zeros((max(self.n_sites, 1),), dtype=np.int32)
        )
        self.req_type_a = np.ascontiguousarray(kmc._event_req_type_a, dtype=np.int32)
        self.req_type_b = np.ascontiguousarray(kmc._event_req_type_b, dtype=np.int32)
        self.has_pair = bool(kmc._has_pair_interactions)
        self.neighbor_matrix = np.ascontiguousarray(kmc.lattice.neighbor_matrix, dtype=np.int32)
        self.pair_energy_matrix = np.ascontiguousarray(kmc._pair_energy_matrix, dtype=np.float64)
        self.inv_kbt = 1.0 / (K_B_EV * float(kmc.temperature))
        if self.incremental_supported and self.n_events > 0:
            touch_tbl, _ = kmc._get_incremental_touch_table()
            self.touch_table = np.ascontiguousarray(touch_tbl, dtype=np.int32)
        else:
            self.touch_table = np.zeros((max(self.n_sites, 1), 1), dtype=np.int32)

    def _init_buffers(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rates = np.zeros((self.n_events,), dtype=np.float64)
        tree = np.zeros((self.n_events + 1,), dtype=np.float64)
        if self.n_events > 0:
            _slot_rebuild_fenwick(
                state,
                rates,
                tree,
                self.n_events,
                self.site_a,
                self.site_b,
                self.arity,
                self.reactants,
                self.products,
                self.base_rates,
                self.has_site_types,
                self.site_type_codes,
                self.req_type_a,
                self.req_type_b,
                self.has_pair,
                self.neighbor_matrix,
                self.pair_energy_matrix,
                self.inv_kbt,
            )
        return rates, tree

    def _run_host_fallback(
        self,
        *,
        state: np.ndarray,
        time_in: float,
        seed: int,
        rng_counter: int,
        steps: int,
        counts: np.ndarray,
    ) -> tuple[np.ndarray, float, int, int]:
        cur_state = jnp.asarray(state, dtype=jnp.int32)
        cur_time = float(time_in)
        executed = 0
        for _ in range(steps):
            rates_np = np.asarray(self.kmc._event_rates(cur_state), dtype=np.float64)
            total = float(np.sum(rates_np))
            if total <= 0.0 or not math.isfinite(total):
                break
            u_choice = _slot_random_float64(seed, 0, rng_counter)
            u_wait = max(_slot_random_float64(seed, 0, rng_counter + 1), _EPS)
            rng_counter += 2
            cumulative = np.cumsum(rates_np)
            ev = int(
                np.clip(
                    np.searchsorted(cumulative, u_choice * total, side="right"),
                    0,
                    rates_np.size - 1,
                )
            )
            if rates_np[ev] <= 0.0:
                pos = np.flatnonzero(rates_np > 0.0)
                if pos.size == 0:
                    break
                ev = int(pos[-1])
            cur_state = self.kmc._apply_event(cur_state, jnp.asarray(ev, dtype=jnp.int32))
            cur_time += -math.log(u_wait) / total
            # ``step_indices`` covers classic slots *and* pattern-event
            # slots (its length is the full slot count), so pattern events
            # (ev >= n_events) are counted too.
            if ev < self.step_indices.size:
                counts[int(self.step_indices[ev])] += 1
            executed += 1
        return np.asarray(cur_state, dtype=np.int32), cur_time, executed, rng_counter

    def _coverage_vector_np(self, state: np.ndarray) -> np.ndarray:
        n_sp = len(self.kmc.surface_species)
        counts = np.bincount(state, minlength=n_sp + 1)
        denom = float(max(self.n_sites, 1))
        occupied = counts[1:] / denom
        empty = counts[0:1] / denom
        return np.concatenate([occupied, empty]).astype(np.float64)

    def _run_chunk_np(
        self,
        *,
        state: np.ndarray,
        initial_time: float,
        key: jax.Array,
        steps: int,
    ) -> tuple[np.ndarray, float, jax.Array, int, np.ndarray]:
        work_state = np.array(state, dtype=np.int32, copy=True)
        counts = np.zeros((max(self.n_mech, 1),), dtype=np.int64)
        seed, next_key = _seed_and_advance_key(key, steps)
        if steps <= 0 or (self.n_events == 0 and not self.kmc._has_pattern_events):
            return work_state, float(initial_time), next_key, 0, counts[: self.n_mech]
        if self.incremental_supported:
            rates, tree = self._init_buffers(work_state)
            time_out, executed, _ = _run_kmc_chunk_numba(
                work_state,
                rates,
                tree,
                self.n_events,
                self.site_a,
                self.site_b,
                self.arity,
                self.reactants,
                self.products,
                self.base_rates,
                self.has_site_types,
                self.site_type_codes,
                self.req_type_a,
                self.req_type_b,
                self.has_pair,
                self.neighbor_matrix,
                self.pair_energy_matrix,
                self.inv_kbt,
                self.touch_table,
                self.step_indices,
                counts,
                int(steps),
                float(initial_time),
                seed,
                0,
            )
            return work_state, float(time_out), next_key, int(executed), counts[: self.n_mech]
        work_state, time_out, executed, _ = self._run_host_fallback(
            state=work_state,
            time_in=float(initial_time),
            seed=seed,
            rng_counter=0,
            steps=int(steps),
            counts=counts,
        )
        return work_state, float(time_out), next_key, int(executed), counts[: self.n_mech]

    def step(self) -> None:
        state_np = np.asarray(self.kmc._state, dtype=np.int32)
        next_state, next_time, next_key, executed, _ = self._run_chunk_np(
            state=state_np,
            initial_time=float(self.kmc.time),
            key=self.kmc._key,
            steps=1,
        )
        if executed == 0:
            raise RuntimeError("No executable KMC events available")
        self.kmc._state = jnp.asarray(next_state, dtype=jnp.int32)
        self.kmc.time = float(next_time)
        self.kmc._key = next_key
        self.kmc.step_number += 1

    def simulate_steps(
        self,
        *,
        initial_state: jax.Array,
        initial_time: float,
        key: jax.Array,
        steps: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        state_np = np.asarray(initial_state, dtype=np.int32)
        next_state, next_time, next_key, executed, _ = self._run_chunk_np(
            state=state_np,
            initial_time=float(initial_time),
            key=key,
            steps=int(steps),
        )
        return (
            jnp.asarray(next_state, dtype=jnp.int32),
            jnp.asarray(next_time, dtype=float),
            next_key,
            jnp.asarray(executed, dtype=jnp.int32),
        )

    def run_with_process_counts(self, *, steps: int) -> tuple[int, np.ndarray]:
        state_np = np.asarray(self.kmc._state, dtype=np.int32)
        next_state, next_time, next_key, executed, counts = self._run_chunk_np(
            state=state_np,
            initial_time=float(self.kmc.time),
            key=self.kmc._key,
            steps=int(steps),
        )
        self.kmc._state = jnp.asarray(next_state, dtype=jnp.int32)
        self.kmc.time = float(next_time)
        self.kmc._key = next_key
        self.kmc.step_number += executed
        return executed, counts

    def simulate_trajectory_at_steps(
        self,
        *,
        key: jax.Array,
        sample_steps: jax.Array,
    ) -> KMCTrajectory:
        steps_list = [int(v) for v in np.asarray(sample_steps, dtype=np.int64).tolist()]
        sample_count = len(steps_list)
        n_cov = len(self.kmc.coverage_species)
        if sample_count == 0:
            return KMCTrajectory(
                times=jnp.zeros((0,), dtype=float),
                coverages=jnp.zeros((0, n_cov), dtype=float),
            )
        work_state = np.array(self.kmc._state, dtype=np.int32, copy=True)
        cur_time = 0.0
        total_steps = steps_list[-1]
        seed, _ = _seed_and_advance_key(key, total_steps)
        rng_counter = 0
        counts = np.zeros((max(self.n_mech, 1),), dtype=np.int64)
        use_inc = self.incremental_supported and self.n_events > 0
        rates, tree = (
            self._init_buffers(work_state)
            if use_inc
            else (
                np.zeros((0,), dtype=np.float64),
                np.zeros((1,), dtype=np.float64),
            )
        )
        times_out = np.zeros((sample_count,), dtype=np.float64)
        covs_out = np.zeros((sample_count, n_cov), dtype=np.float64)
        prev_step = 0
        stalled = False
        for idx, target_step in enumerate(steps_list):
            delta = target_step - prev_step
            if delta > 0 and not stalled:
                if use_inc:
                    cur_time, executed, rng_counter = _run_kmc_chunk_numba(
                        work_state,
                        rates,
                        tree,
                        self.n_events,
                        self.site_a,
                        self.site_b,
                        self.arity,
                        self.reactants,
                        self.products,
                        self.base_rates,
                        self.has_site_types,
                        self.site_type_codes,
                        self.req_type_a,
                        self.req_type_b,
                        self.has_pair,
                        self.neighbor_matrix,
                        self.pair_energy_matrix,
                        self.inv_kbt,
                        self.touch_table,
                        self.step_indices,
                        counts,
                        int(delta),
                        float(cur_time),
                        seed,
                        rng_counter,
                    )
                else:
                    work_state, cur_time, executed, rng_counter = self._run_host_fallback(
                        state=work_state,
                        time_in=cur_time,
                        seed=seed,
                        rng_counter=rng_counter,
                        steps=int(delta),
                        counts=counts,
                    )
                if executed < delta:
                    stalled = True
            prev_step = target_step
            times_out[idx] = cur_time
            covs_out[idx] = self._coverage_vector_np(work_state)

        return KMCTrajectory(
            times=jnp.asarray(times_out, dtype=float),
            coverages=jnp.asarray(covs_out, dtype=float),
        )

    def run_many(self, *, keys: jax.Array, steps: int) -> jax.Array:
        keys_arr = jnp.asarray(keys)
        rows = []
        zero_state = np.zeros((self.n_sites,), dtype=np.int32)
        for key_i in keys_arr:
            final_state, _, _, _, _ = self._run_chunk_np(
                state=zero_state,
                initial_time=0.0,
                key=key_i,
                steps=int(steps),
            )
            rows.append(self._coverage_vector_np(final_state))
        if not rows:
            return jnp.zeros((0, len(self.kmc.coverage_species)), dtype=float)
        return jnp.asarray(np.stack(rows, axis=0), dtype=float)

    def run_with_snapshots(
        self,
        *,
        steps: int,
        snapshot_every: int,
        key: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        cur_key = self.kmc._key if key is None else key
        work_state = np.array(self.kmc._state, dtype=np.int32, copy=True)
        cur_time = float(self.kmc.time)
        seed, next_key = _seed_and_advance_key(cur_key, steps)
        rng_counter = 0
        counts = np.zeros((max(self.n_mech, 1),), dtype=np.int64)
        use_inc = self.incremental_supported and self.n_events > 0
        rates, tree = (
            self._init_buffers(work_state)
            if use_inc
            else (
                np.zeros((0,), dtype=np.float64),
                np.zeros((1,), dtype=np.float64),
            )
        )

        times_py: list[float] = [cur_time]
        frames_py: list[np.ndarray] = [
            self.kmc._state_to_snapshot_frame(jnp.asarray(work_state, dtype=jnp.int32))
        ]
        completed = 0
        while completed < steps:
            chunk = min(int(snapshot_every), int(steps - completed))
            if use_inc:
                cur_time, executed, rng_counter = _run_kmc_chunk_numba(
                    work_state,
                    rates,
                    tree,
                    self.n_events,
                    self.site_a,
                    self.site_b,
                    self.arity,
                    self.reactants,
                    self.products,
                    self.base_rates,
                    self.has_site_types,
                    self.site_type_codes,
                    self.req_type_a,
                    self.req_type_b,
                    self.has_pair,
                    self.neighbor_matrix,
                    self.pair_energy_matrix,
                    self.inv_kbt,
                    self.touch_table,
                    self.step_indices,
                    counts,
                    int(chunk),
                    float(cur_time),
                    seed,
                    rng_counter,
                )
            else:
                work_state, cur_time, executed, rng_counter = self._run_host_fallback(
                    state=work_state,
                    time_in=cur_time,
                    seed=seed,
                    rng_counter=rng_counter,
                    steps=int(chunk),
                    counts=counts,
                )
            completed += executed
            if executed == 0:
                break
            times_py.append(cur_time)
            frames_py.append(
                self.kmc._state_to_snapshot_frame(jnp.asarray(work_state, dtype=jnp.int32))
            )
            if executed < chunk:
                break

        self.kmc._state = jnp.asarray(work_state, dtype=jnp.int32)
        self.kmc.time = float(cur_time)
        self.kmc._key = next_key
        self.kmc.step_number += completed
        return jnp.asarray(times_py, dtype=float), jnp.asarray(
            np.stack(frames_py, axis=0), dtype=np.int32
        )


def get_numba_slot_kmc(kmc: EventDrivenKMC) -> NumbaSlotKMC:
    """Return a cached canonical :class:`NumbaSlotKMC` runner for ``kmc``."""
    hook = kmc._activation_energy_hook
    ce = kmc._general_ce
    cache_key = (
        float(kmc.temperature),
        id(kmc._event_base_rates),
        int(kmc._event_site_a.shape[0]),
        identity_token(hook),
        identity_token(ce),
    )
    cached = getattr(kmc, "_numba_slot_runner_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cast(NumbaSlotKMC, cached[1])
    runner = NumbaSlotKMC(kmc)
    kmc._numba_slot_runner_cache = (cache_key, runner)
    return runner


NumbaCPUKMC = NumbaKMC
NumbaKernel = NumbaKMC

__all__ = [
    "NUMBA_AVAILABLE",
    "NumbaCPUKMC",
    "NumbaKMC",
    "NumbaKernel",
    "NumbaSlotKMC",
    "fenwick_sample_numba",
    "get_numba_slot_kmc",
    "random_float64_numba",
]
