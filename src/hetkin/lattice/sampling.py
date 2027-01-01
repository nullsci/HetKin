#!/usr/bin/env python3
"""Trajectory execution, batched sampling, snapshots, and TPD/TPR integration."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import BoundedIdentityCache, identity_token
from hetkin.core.units import K_B_EV

from .geometry import (
    _EPS,
    KMCTrajectory,
    Lattice,
    LatticeSnapshotGrid,
    MultiSiteLattice,
    _as_float,
    _as_int,
    _finite_rate_exponent,
    _KMCEventRecorderLike,
    _process_label_table,
    _WriteSampleCarry,
)

if TYPE_CHECKING:
    from .engine import EventDrivenKMC
    from .models import TemperatureProgramResult, TemperatureSchedule


def _simulate_steps(
    kmc: EventDrivenKMC,
    *,
    initial_state: jax.Array,
    initial_time: float,
    key: jax.Array,
    steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    steps_int = _as_int(steps)
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        return get_numba_slot_kmc(kmc).simulate_steps(
            initial_state=initial_state,
            initial_time=initial_time,
            key=key,
            steps=steps_int,
        )
    incremental = kmc._supports_incremental_rates() and int(kmc._event_site_a.shape[0]) >= 64
    touch_table, has_pair = (
        kmc._get_incremental_touch_table()
        if incremental
        else (jnp.zeros((0, 0), dtype=jnp.int32), False)
    )
    tree_cap, tree_depth = kmc._segment_tree_params() if incremental else (0, 0)
    hook = kmc._activation_energy_hook
    ce = kmc._general_ce
    cache_key = (
        _as_float(kmc.temperature),
        identity_token(hook),
        identity_token(ce),
        incremental,
        has_pair,
        tree_cap,
    )
    kernel_cache = getattr(kmc, "_simulate_steps_jit_cache", None)
    if not isinstance(kernel_cache, BoundedIdentityCache):
        kernel_cache = BoundedIdentityCache(maxsize=32)
        kmc._simulate_steps_jit_cache = kernel_cache
    loop_kernel = kernel_cache.get(cache_key)
    if loop_kernel is None:

        def _run_steps(
            init_state: jax.Array,
            init_time: jax.Array,
            init_key: jax.Array,
            n_steps: jax.Array,
            touch_tbl: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            if incremental:
                init_rates = kmc._event_rates(init_state)
                init_tree = kmc._build_segment_tree(init_rates, tree_cap=tree_cap, depth=tree_depth)

                def inc_cond_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> jax.Array:
                    iteration, *_other, active = carry
                    return (iteration < n_steps) & active

                def inc_body_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> tuple[
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                ]:
                    iteration, state, time, current_key, executed, tree_cur, _ = carry
                    next_state, next_time, next_key, active, _ev, next_tree = (
                        kmc._kmc_step_incremental(
                            state,
                            time,
                            current_key,
                            tree_cur,
                            touch_tbl,
                            has_pair=has_pair,
                            tree_cap=tree_cap,
                            depth=tree_depth,
                        )
                    )
                    return (
                        iteration + 1,
                        next_state,
                        next_time,
                        next_key,
                        executed + active.astype(jnp.int32),
                        next_tree,
                        active,
                    )

                _, final_state, final_time, final_key, executed, _, _ = jax.lax.while_loop(
                    inc_cond_fn,
                    inc_body_fn,
                    (
                        jnp.array(0, dtype=jnp.int32),
                        init_state,
                        init_time,
                        init_key,
                        jnp.array(0, dtype=jnp.int32),
                        init_tree,
                        jnp.asarray(True, dtype=jnp.bool_),
                    ),
                )
                return final_state, final_time, final_key, executed

            def cond_fn(
                carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                iteration, *_ = carry
                return iteration < n_steps

            def body_fn(
                carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                iteration, state, time, current_key, executed = carry
                next_state, next_time, next_key, active = kmc._kmc_step(state, time, current_key)
                return (
                    iteration + 1,
                    next_state,
                    next_time,
                    next_key,
                    executed + active.astype(jnp.int32),
                )

            _, final_state, final_time, final_key, executed = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (
                    jnp.array(0, dtype=jnp.int32),
                    init_state,
                    init_time,
                    init_key,
                    jnp.array(0, dtype=jnp.int32),
                ),
            )
            return final_state, final_time, final_key, executed

        loop_kernel = jax.jit(_run_steps)
        kernel_cache.set(cache_key, loop_kernel, tracked_objects=(hook, ce))

    return cast(
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        loop_kernel(
            initial_state,
            jnp.asarray(initial_time, dtype=float),
            key,
            jnp.asarray(steps_int, dtype=jnp.int32),
            touch_table,
        ),
    )


def _simulate_trajectory_at_steps(
    kmc: EventDrivenKMC,
    *,
    key: jax.Array,
    sample_steps: jax.Array,
) -> KMCTrajectory:
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        return get_numba_slot_kmc(kmc).simulate_trajectory_at_steps(
            key=key,
            sample_steps=sample_steps,
        )
    sample_count = _as_int(sample_steps.shape[0])
    total_steps = _as_int(sample_steps[-1]) if sample_count else 0
    times = jnp.zeros((sample_count,), dtype=float)
    coverages = jnp.zeros((sample_count, len(kmc.coverage_species)), dtype=float)
    initial_cov = kmc._coverage_vector(kmc._state)
    if sample_count:
        start_index = jnp.where(sample_steps[0] == 0, 1, 0)
        times = jax.lax.cond(
            sample_steps[0] == 0,
            lambda value: value.at[0].set(0.0),
            lambda value: value,
            times,
        )
        coverages = jax.lax.cond(
            sample_steps[0] == 0,
            lambda value: value.at[0].set(initial_cov),
            lambda value: value,
            coverages,
        )
    else:
        start_index = jnp.asarray(0, dtype=jnp.int32)

    incremental = kmc._supports_incremental_rates() and int(kmc._event_site_a.shape[0]) >= 64
    touch_table, has_pair = (
        kmc._get_incremental_touch_table()
        if incremental
        else (jnp.zeros((0, 0), dtype=jnp.int32), False)
    )
    tree_cap, tree_depth = kmc._segment_tree_params() if incremental else (0, 0)
    hook = kmc._activation_energy_hook
    ce = kmc._general_ce
    cache_key = (
        _as_float(kmc.temperature),
        identity_token(hook),
        identity_token(ce),
        incremental,
        has_pair,
        tree_cap,
        sample_count,
    )
    traj_cache = getattr(kmc, "_simulate_traj_jit_cache", None)
    if not isinstance(traj_cache, BoundedIdentityCache):
        traj_cache = BoundedIdentityCache(maxsize=32)
        kmc._simulate_traj_jit_cache = traj_cache
    traj_kernel = traj_cache.get(cache_key)
    if traj_kernel is None:

        def _run_traj(
            init_state: jax.Array,
            init_key: jax.Array,
            steps_arr: jax.Array,
            tot_steps: jax.Array,
            init_times: jax.Array,
            init_coverages: jax.Array,
            start_idx: jax.Array,
            touch_tbl: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            def write_samples(carry: _WriteSampleCarry) -> _WriteSampleCarry:
                sample_index, current_time, current_state, buffers = carry
                time_buffer, coverage_buffer = buffers
                time_buffer = time_buffer.at[sample_index].set(current_time)
                coverage_buffer = coverage_buffer.at[sample_index].set(
                    kmc._coverage_vector(current_state)
                )
                return (
                    sample_index + 1,
                    current_time,
                    current_state,
                    (
                        time_buffer,
                        coverage_buffer,
                    ),
                )

            if incremental:
                init_rates = kmc._event_rates(init_state)
                init_tree = kmc._build_segment_tree(init_rates, tree_cap=tree_cap, depth=tree_depth)

                def inc_cond_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> jax.Array:
                    iteration, *_ = carry
                    return iteration < tot_steps

                def inc_body_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> tuple[
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                ]:
                    (
                        iteration,
                        state,
                        time,
                        current_key,
                        sample_index,
                        time_buffer,
                        coverage_buffer,
                        tree_cur,
                    ) = carry
                    next_state, next_time, next_key, _act, _ev, next_tree = (
                        kmc._kmc_step_incremental(
                            state,
                            time,
                            current_key,
                            tree_cur,
                            touch_tbl,
                            has_pair=has_pair,
                            tree_cap=tree_cap,
                            depth=tree_depth,
                        )
                    )
                    step_index = iteration + 1
                    sample_index, _, _, buffers = cast(
                        _WriteSampleCarry,
                        jax.lax.while_loop(
                            lambda inner: (
                                (inner[0] < sample_count) & (steps_arr[inner[0]] == step_index)
                            ),
                            write_samples,
                            (
                                sample_index,
                                next_time,
                                next_state,
                                (time_buffer, coverage_buffer),
                            ),
                        ),
                    )
                    next_time_buffer, next_coverage_buffer = buffers
                    return (
                        step_index,
                        next_state,
                        next_time,
                        next_key,
                        sample_index,
                        next_time_buffer,
                        next_coverage_buffer,
                        next_tree,
                    )

                _, _, _, _, _, final_times, final_coverages, _ = jax.lax.while_loop(
                    inc_cond_fn,
                    inc_body_fn,
                    (
                        jnp.array(0, dtype=jnp.int32),
                        init_state,
                        jnp.asarray(0.0, dtype=float),
                        init_key,
                        jnp.asarray(start_idx, dtype=jnp.int32),
                        init_times,
                        init_coverages,
                        init_tree,
                    ),
                )
                return final_times, final_coverages

            def cond_fn(
                carry: tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
                ],
            ) -> jax.Array:
                iteration, *_ = carry
                return iteration < tot_steps

            def body_fn(
                carry: tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
                ],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                (
                    iteration,
                    state,
                    time,
                    current_key,
                    sample_index,
                    time_buffer,
                    coverage_buffer,
                ) = carry
                next_state, next_time, next_key, _ = kmc._kmc_step(state, time, current_key)
                step_index = iteration + 1
                sample_index, _, _, buffers = cast(
                    _WriteSampleCarry,
                    jax.lax.while_loop(
                        lambda inner: (
                            (inner[0] < sample_count) & (steps_arr[inner[0]] == step_index)
                        ),
                        write_samples,
                        (
                            sample_index,
                            next_time,
                            next_state,
                            (time_buffer, coverage_buffer),
                        ),
                    ),
                )
                next_time_buffer, next_coverage_buffer = buffers
                return (
                    step_index,
                    next_state,
                    next_time,
                    next_key,
                    sample_index,
                    next_time_buffer,
                    next_coverage_buffer,
                )

            _, _, _, _, _, final_times, final_coverages = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (
                    jnp.array(0, dtype=jnp.int32),
                    init_state,
                    jnp.asarray(0.0, dtype=float),
                    init_key,
                    jnp.asarray(start_idx, dtype=jnp.int32),
                    init_times,
                    init_coverages,
                ),
            )
            return final_times, final_coverages

        traj_kernel = jax.jit(_run_traj, static_argnames=())
        traj_cache.set(cache_key, traj_kernel, tracked_objects=(hook, ce))

    final_times, final_coverages = traj_kernel(
        kmc._state,
        key,
        sample_steps,
        jnp.asarray(total_steps, dtype=jnp.int32),
        times,
        coverages,
        start_index,
        touch_table,
    )
    return KMCTrajectory(times=final_times, coverages=final_coverages)


def snapshot_grid(kmc: EventDrivenKMC) -> LatticeSnapshotGrid:
    if isinstance(kmc.lattice, Lattice):
        return LatticeSnapshotGrid(
            rows=kmc.lattice.size_y,
            cols=kmc.lattice.size_x,
            site_labels=(kmc.site_token,),
        )
    if isinstance(kmc.lattice, MultiSiteLattice):
        extra = 1
        for dim in kmc.lattice._repeat[2:]:
            extra *= dim
        return LatticeSnapshotGrid(
            rows=kmc.lattice._n1 * kmc.lattice.sites_per_cell * extra,
            cols=kmc.lattice._n2,
            site_labels=tuple(site.site_type for site in kmc.lattice._sites_per_cell),
        )
    raise TypeError(f"unsupported lattice type for snapshots: {type(kmc.lattice).__name__}")


def _state_to_snapshot_frame(kmc: EventDrivenKMC, state: jax.Array) -> np.ndarray:
    frame: np.ndarray = np.asarray(state, dtype=np.int32)
    if isinstance(kmc.lattice, Lattice):
        # For 3D+ lattices, flatten to a 2D grid projection
        if kmc.lattice.ndim > 2:
            extra = 1
            for d in kmc.lattice.shape[2:]:
                extra *= d
            rows = kmc.lattice.size_y * extra
            cols = kmc.lattice.size_x
            return cast(np.ndarray, frame.reshape(rows, cols).copy())
        snapshot_grid = kmc.snapshot_grid()
        return cast(np.ndarray, frame.reshape(snapshot_grid.rows, snapshot_grid.cols).copy())
    if isinstance(kmc.lattice, MultiSiteLattice):
        extra_dims = kmc.lattice._repeat[2:]
        extra = 1
        for dim in extra_dims:
            extra *= dim
        reshaped = frame.reshape(
            kmc.lattice._n1,
            kmc.lattice._n2,
            extra,
            kmc.lattice.sites_per_cell,
        )
        grid = np.empty(
            (
                kmc.lattice._n1 * kmc.lattice.sites_per_cell * extra,
                kmc.lattice._n2,
            ),
            dtype=np.int32,
        )
        for row in range(kmc.lattice._n1):
            for col in range(kmc.lattice._n2):
                for layer in range(extra):
                    start = (row * extra + layer) * kmc.lattice.sites_per_cell
                    grid[start : start + kmc.lattice.sites_per_cell, col] = reshaped[
                        row, col, layer, :
                    ]
        return grid
    raise TypeError(f"unsupported lattice type for snapshots: {type(kmc.lattice).__name__}")


def step(kmc: EventDrivenKMC) -> None:
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        get_numba_slot_kmc(kmc).step()
        return
    next_state, next_time, next_key, active = kmc._kmc_step(
        kmc._state, jnp.asarray(kmc.time), kmc._key
    )
    if not bool(active):
        raise RuntimeError("No executable KMC events available")
    kmc._state = next_state
    kmc.time = _as_float(next_time)
    kmc._key = next_key
    kmc.step_number += 1


def run(kmc: EventDrivenKMC, *, steps: int) -> int:
    final_state, final_time, final_key, executed = kmc._simulate_steps(
        initial_state=kmc._state,
        initial_time=kmc.time,
        key=kmc._key,
        steps=_as_int(steps),
    )
    kmc._state = final_state
    kmc.time = _as_float(final_time)
    kmc._key = final_key
    executed_count = _as_int(executed)
    kmc.step_number += executed_count
    return executed_count


def run_with_process_counts(kmc: EventDrivenKMC, *, steps: int) -> tuple[int, np.ndarray]:
    """Run fixed-temperature KMC and return exact counts per mechanism step.

    Executes inside one jitted ``jax.lax.while_loop`` on the active device
    so counting per-mechanism TOFs incurs one launch and one host sync per
    chunk instead of per event.
    """
    steps = _as_int(steps)
    if steps < 0:
        raise ValueError("steps must be >= 0")
    n_mech = len(kmc.mechanism)
    if steps == 0:
        return 0, np.zeros(n_mech, dtype=np.int64)
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        return get_numba_slot_kmc(kmc).run_with_process_counts(steps=steps)

    incremental = kmc._supports_incremental_rates() and int(kmc._event_site_a.shape[0]) >= 64
    touch_table, has_pair = (
        kmc._get_incremental_touch_table()
        if incremental
        else (jnp.zeros((0, 0), dtype=jnp.int32), False)
    )
    tree_cap, tree_depth = kmc._segment_tree_params() if incremental else (0, 0)
    hook = kmc._activation_energy_hook
    ce = kmc._general_ce
    cache_key = (
        _as_float(kmc.temperature),
        identity_token(hook),
        identity_token(ce),
        incremental,
        has_pair,
        tree_cap,
    )
    process_cache = getattr(kmc, "_process_count_loop_cache", None)
    if not isinstance(process_cache, BoundedIdentityCache):
        process_cache = BoundedIdentityCache(maxsize=16)
        kmc._process_count_loop_cache = process_cache
    loop_kernel = process_cache.get(cache_key)
    if loop_kernel is None:

        def _run_loop(
            initial_state: jax.Array,
            initial_time: jax.Array,
            initial_key: jax.Array,
            n_steps: jax.Array,
            touch_tbl: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            if incremental:
                init_rates = kmc._event_rates(initial_state)
                init_tree = kmc._build_segment_tree(init_rates, tree_cap=tree_cap, depth=tree_depth)

                def inc_cond_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> jax.Array:
                    iteration, *_other, active, _counts, _buf = carry
                    return (iteration < n_steps) & active

                def inc_body_fn(
                    carry: tuple[
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                        jax.Array,
                    ],
                ) -> tuple[
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                    jax.Array,
                ]:
                    iteration, state, time, key, executed, _, counts, tree_cur = carry
                    next_state, next_time, next_key, active, event_index, next_tree = (
                        kmc._kmc_step_incremental(
                            state,
                            time,
                            key,
                            tree_cur,
                            touch_tbl,
                            has_pair=has_pair,
                            tree_cap=tree_cap,
                            depth=tree_depth,
                        )
                    )
                    step_index = kmc._event_step_indices[event_index]
                    next_counts = jax.lax.cond(
                        active,
                        lambda c: c.at[step_index].add(jnp.asarray(1, dtype=jnp.int32)),
                        lambda c: c,
                        counts,
                    )
                    return (
                        iteration + 1,
                        next_state,
                        next_time,
                        next_key,
                        executed + active.astype(jnp.int32),
                        active,
                        next_counts,
                        next_tree,
                    )

                _, final_state, final_time, final_key, executed, _, final_counts, _ = (
                    jax.lax.while_loop(
                        inc_cond_fn,
                        inc_body_fn,
                        (
                            jnp.asarray(0, dtype=jnp.int32),
                            initial_state,
                            initial_time,
                            initial_key,
                            jnp.asarray(0, dtype=jnp.int32),
                            jnp.asarray(True, dtype=jnp.bool_),
                            jnp.zeros((n_mech,), dtype=jnp.int32),
                            init_tree,
                        ),
                    )
                )
                return final_state, final_time, final_key, executed, final_counts

            def cond_fn(
                carry: tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
                ],
            ) -> jax.Array:
                iteration, *_other, active, _counts = carry
                return (iteration < n_steps) & active

            def body_fn(
                carry: tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
                ],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                iteration, state, time, key, executed, _, counts = carry
                next_state, next_time, next_key, active, event_index = kmc._kmc_step_with_event(
                    state, time, key
                )
                step_index = kmc._event_step_indices[event_index]
                next_counts = jax.lax.cond(
                    active,
                    lambda c: c.at[step_index].add(jnp.asarray(1, dtype=jnp.int32)),
                    lambda c: c,
                    counts,
                )
                return (
                    iteration + 1,
                    next_state,
                    next_time,
                    next_key,
                    executed + active.astype(jnp.int32),
                    active,
                    next_counts,
                )

            _, final_state, final_time, final_key, executed, _, final_counts = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (
                    jnp.asarray(0, dtype=jnp.int32),
                    initial_state,
                    initial_time,
                    initial_key,
                    jnp.asarray(0, dtype=jnp.int32),
                    jnp.asarray(True, dtype=jnp.bool_),
                    jnp.zeros((n_mech,), dtype=jnp.int32),
                ),
            )
            return final_state, final_time, final_key, executed, final_counts

        loop_kernel = jax.jit(_run_loop)
        process_cache.set(cache_key, loop_kernel, tracked_objects=(hook, ce))

    final_state, final_time, final_key, executed, final_counts = loop_kernel(
        kmc._state,
        jnp.asarray(kmc.time, dtype=float),
        kmc._key,
        jnp.asarray(steps, dtype=jnp.int32),
        touch_table,
    )
    kmc._state = final_state
    kmc.time = _as_float(final_time)
    kmc._key = final_key
    executed_count = _as_int(executed)
    kmc.step_number += executed_count
    return executed_count, np.asarray(final_counts, dtype=np.int64)


def run_many(kmc: EventDrivenKMC, *, keys: jax.Array, steps: int) -> jax.Array:
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        return get_numba_slot_kmc(kmc).run_many(keys=keys, steps=steps)
    keys = jnp.asarray(keys)

    def simulate(key: jax.Array) -> jax.Array:
        final_state, _, _, _ = kmc._simulate_steps(
            initial_state=jnp.zeros_like(kmc._state),
            initial_time=0.0,
            key=key,
            steps=_as_int(steps),
        )
        return kmc._coverage_vector(final_state)

    return jax.vmap(simulate)(keys)


def _step_jit_for_temperature(kmc: EventDrivenKMC) -> Callable[..., Any]:
    """Return a jitted per-event step valid at the current temperature.

    ``_event_rates`` and the activation-energy hook bake ``self.temperature``
    into the traced graph as a static constant, so a compiled step is only
    valid at the temperature it was traced at.  The per-instance cache is
    keyed by ``(temperature, hook identity)``: after a temperature-programmed
    run mutates ``self.temperature`` (see :meth:`run_temperature_program`),
    the next call recompiles once instead of compiling on every
    ``run_with_snapshots`` call.  The cache lives on the instance (a
    self-cycle the GC collects) and is bounded by the number of distinct
    temperatures actually used.
    """
    cache = getattr(kmc, "_kmc_step_jit_cache", None)
    if not isinstance(cache, BoundedIdentityCache):
        cache = kmc._kmc_step_jit_cache = BoundedIdentityCache(maxsize=32)
    hook = kmc._activation_energy_hook
    ce = kmc._general_ce
    key = (_as_float(kmc.temperature), identity_token(hook), identity_token(ce))
    step_jit = cache.get(key)
    if step_jit is None:
        step_jit = jax.jit(kmc._kmc_step)
        cache.set(key, step_jit, tracked_objects=(hook, ce))
    return step_jit


def run_with_snapshots(
    kmc: EventDrivenKMC,
    *,
    steps: int,
    snapshot_every: int = 1,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Non-vmap Python loop that captures (times, 2D-lattice) snapshots.

    Intended for animation; slow relative to :meth:`run`.  Returns a pair
    ``(times[S], snapshots[S, size_y, size_x])`` where ``S = steps // snapshot_every + 1``.
    """

    import numpy as _np

    if snapshot_every <= 0:
        raise ValueError("snapshot_every must be >= 1")
    steps = _as_int(steps)
    if getattr(kmc, "backend", "python_baseline") == "numba":
        from .numba_kernel import get_numba_slot_kmc

        return get_numba_slot_kmc(kmc).run_with_snapshots(
            steps=steps,
            snapshot_every=snapshot_every,
            key=key,
        )
    current_key: jax.Array = kmc._key if key is None else key

    _kmc_step_jit = kmc._step_jit_for_temperature()

    state = kmc._state
    time = jnp.asarray(kmc.time, dtype=float)
    times_py: list[float] = [_as_float(time)]
    frames_py: list[_np.ndarray] = [kmc._state_to_snapshot_frame(state)]
    executed = 0
    for step_idx in range(1, steps + 1):
        next_state, next_time, next_key, active = _kmc_step_jit(state, time, current_key)
        if not bool(active):
            break
        executed += 1
        state = next_state
        time = next_time
        current_key = next_key
        if step_idx % snapshot_every == 0 or step_idx == steps:
            times_py.append(_as_float(time))
            frames_py.append(kmc._state_to_snapshot_frame(state))

    kmc._state = state
    kmc.time = _as_float(time)
    kmc._key = current_key
    kmc.step_number += executed

    times_arr = jnp.asarray(times_py, dtype=float)
    frames_arr = jnp.asarray(_np.stack(frames_py, axis=0), dtype=jnp.int32)
    return times_arr, frames_arr


def run_trajectory(
    kmc: EventDrivenKMC, *, key: jax.Array, steps: int, sample_count: int
) -> KMCTrajectory:
    sample_steps = jnp.linspace(0, steps, sample_count).round().astype(jnp.int32)
    return kmc._simulate_trajectory_at_steps(
        key=key,
        sample_steps=sample_steps,
    )


def run_trajectory_at_steps(
    kmc: EventDrivenKMC, *, key: jax.Array, sample_steps: jax.Array
) -> KMCTrajectory:
    step_array = jnp.asarray(sample_steps, dtype=jnp.int32)
    if step_array.ndim != 1:
        raise ValueError("sample_steps must be a one-dimensional array")
    step_list = [_as_int(value) for value in step_array.tolist()]
    if any(step < 0 for step in step_list):
        raise ValueError("sample_steps must be non-negative")
    if step_list != sorted(step_list):
        raise ValueError("sample_steps must be sorted in nondecreasing order")
    return kmc._simulate_trajectory_at_steps(
        key=key,
        sample_steps=step_array,
    )


def coverages(kmc: EventDrivenKMC) -> dict[str, float]:
    values = kmc._coverage_vector(kmc._state)
    payload = {token: _as_float(values[idx]) for idx, token in enumerate(kmc.surface_species)}
    payload["empty"] = _as_float(values[-1])
    return payload


def get_coverage(kmc: EventDrivenKMC) -> dict[str, float]:
    return kmc.coverages()


def _capture_ramp_rate_profile(kmc: EventDrivenKMC) -> None:
    """Capture the per-slot (prefactor, activation energy) profile once.

    The event-loop core bakes the Arrhenius factor into
    ``_event_base_rates`` / ``_pattern_event_base_rates`` at the
    construction temperature.  This run-control helper exposes the
    temperature-independent per-slot ``(prefactor, barrier)`` parameters
    stored at slot-build time (``_event_prefactors`` /
    ``_event_barriers_ev`` and their pattern-event counterparts), so
    temperature-programmed entries can evaluate propensities at any
    temperature without numerically fragile rate-ratio inversions and
    while agreeing with the core at the construction temperature.
    """
    if kmc._ramp_pref_classic is not None:
        return
    t_ref = _as_float(kmc.temperature)
    if t_ref <= 0.0:
        raise ValueError("rate profile capture requires temperature > 0")
    pref_c = np.asarray(kmc._event_prefactors, dtype=np.float64)
    ea_c = np.asarray(kmc._event_barriers_ev, dtype=np.float64)
    if kmc._has_pattern_events:
        pref_p = np.asarray(kmc._pattern_event_prefactors, dtype=np.float64)
        ea_p = np.asarray(kmc._pattern_event_barriers_ev, dtype=np.float64)
    else:
        pref_p = np.zeros((0,), dtype=np.float64)
        ea_p = np.zeros((0,), dtype=np.float64)
    dtype = kmc._event_base_rates.dtype
    kmc._ramp_pref_classic = jnp.asarray(pref_c, dtype=dtype)
    kmc._ramp_ea_classic = jnp.asarray(ea_c, dtype=dtype)
    kmc._ramp_pref_pattern = jnp.asarray(pref_p, dtype=dtype)
    kmc._ramp_ea_pattern = jnp.asarray(ea_p, dtype=dtype)


def _sum_rates_at_temperature(
    kmc: EventDrivenKMC,
    state: jax.Array,
    temperature: Any,
    modifier: jax.Array | None,
) -> jax.Array:
    """Jit-friendly total propensity at an arbitrary temperature.

    Named instance method (rather than the local closure it replaces) so
    that :meth:`run_temperature_program` compiles one kernel per mechanism
    instead of one per instance.  ``temperature`` arrives as a Python float
    from the call site and becomes a dynamic 0-d argument under jit, so
    the compile fingerprint is shape-only.
    """
    return jnp.sum(kmc._rates_at_temperature(state, temperature, modifier))


def _rates_at_temperature(
    kmc: EventDrivenKMC,
    state: jax.Array,
    temperature: float,
    modifier: jax.Array | None = None,
) -> jax.Array:
    """Full per-slot propensity vector at an arbitrary temperature.

    Run-control helper for temperature-programmed runs (TPD/TPR).
    Mirrors the validity masks, lateral-interaction corrections, and
    optional activation-energy hook of :meth:`_event_rates` but
    evaluates the Arrhenius factors at the supplied ``temperature``
    instead of the construction-time value.  The event-loop core itself
    is never modified.
    """
    kmc._capture_ramp_rate_profile()
    ramp_pref_classic = kmc._ramp_pref_classic
    ramp_ea_classic = kmc._ramp_ea_classic
    ramp_pref_pattern = kmc._ramp_pref_pattern
    ramp_ea_pattern = kmc._ramp_ea_pattern
    if (
        ramp_pref_classic is None
        or ramp_ea_classic is None
        or ramp_pref_pattern is None
        or ramp_ea_pattern is None
    ):
        raise RuntimeError("temperature-dependent rate profile was not initialized")
    inv_kbt = 1.0 / (K_B_EV * temperature)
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
    if kmc._lattice_site_type_codes is not None:
        actual_type_a = kmc._lattice_site_type_codes[kmc._event_site_a]
        actual_type_b = kmc._lattice_site_type_codes[safe_site_b]
        type_ok_a = (kmc._event_req_type_a < 0) | (actual_type_a == kmc._event_req_type_a)
        type_ok_b = (kmc._event_req_type_b < 0) | (actual_type_b == kmc._event_req_type_b)
        valid = valid & type_ok_a & type_ok_b
    corrections = kmc._interaction_corrections(state)
    classic = ramp_pref_classic * jnp.exp(-ramp_ea_classic * inv_kbt)
    classic = classic * jnp.exp(_finite_rate_exponent(-corrections * inv_kbt))
    classic = jnp.where(valid, classic, 0.0)
    if kmc._has_pattern_events:
        sites = kmc._pattern_event_sites
        req_sp = kmc._pattern_event_reactant_sp
        req_types = kmc._pattern_event_req_types
        safe_sites = jnp.maximum(sites, 0)
        site_valid = sites >= 0
        state_at_sites = state[safe_sites]
        species_ok = (req_sp < 0) | (state_at_sites == req_sp)
        species_ok = species_ok | (~site_valid)
        all_species_ok = jnp.all(species_ok, axis=1)
        if kmc._lattice_site_type_codes is not None:
            actual_types = kmc._lattice_site_type_codes[safe_sites]
            type_ok = (req_types < 0) | (actual_types == req_types)
            type_ok = type_ok | (~site_valid)
            all_type_ok = jnp.all(type_ok, axis=1)
        else:
            all_type_ok = jnp.ones(sites.shape[0], dtype=jnp.bool_)
        pattern = ramp_pref_pattern * jnp.exp(-ramp_ea_pattern * inv_kbt)
        pattern = pattern * jnp.exp(
            _finite_rate_exponent(-kmc._pattern_event_corrections(state) * inv_kbt)
        )
        pattern = jnp.where(all_species_ok & all_type_ok, pattern, 0.0)
        combined = jnp.concatenate([classic, pattern])
    else:
        combined = classic
    if modifier is not None:
        combined = combined * jnp.exp(_finite_rate_exponent(-modifier * inv_kbt))
    return combined


def _simpson_step(
    f: Callable[[float], float], a: float, b: float, fa: float, fb: float, fm: float
) -> float:
    return (b - a) / 6.0 * (fa + 4.0 * fm + fb)


def _adaptive_simpson(
    kmc: EventDrivenKMC,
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
    """Adaptive Simpson quadrature with relative tolerance ``tol``."""
    mid = 0.5 * (a + b)
    left_mid = 0.5 * (a + mid)
    right_mid = 0.5 * (mid + b)
    flm = f(left_mid)
    frm = f(right_mid)
    left = kmc._simpson_step(f, a, mid, fa, fm, flm)
    right = kmc._simpson_step(f, mid, b, fm, fb, frm)
    delta = left + right - whole
    if depth <= 0 or abs(delta) <= 15.0 * tol:
        return left + right + delta / 15.0
    return kmc._adaptive_simpson(
        f, a, mid, fa, fm, flm, left, 0.5 * tol, depth - 1
    ) + kmc._adaptive_simpson(f, mid, b, fm, fb, frm, right, 0.5 * tol, depth - 1)


def _solve_event_time(
    kmc: EventDrivenKMC,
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
    """Solve the escape-time integral equation (NR + safeguarded bisection).

    Finds ``tau`` with ``integral_0^tau R(T(t0 + s)) ds = eta`` where
    ``eta = -ln u`` for the drawn uniform deviate.  The integral is
    evaluated with adaptive Simpson quadrature (rates are smooth in
    time even when they span many orders of magnitude), and the root is
    located by a safeguarded Newton iteration on a maintained bracket,
    switching to geometric bisection while the bracket spans many
    decades (the cold-start case where the constant-rate initial guess
    is far from the root).  Returns ``tau >= tau_max`` when the event
    would fall beyond the window.
    """
    max_iter = max(1, _as_int(max_iterations))
    depth = max(8, _as_int(quad_depth))

    def f(s: float) -> float:
        temperature = _as_float(schedule.temperature_at(t0 + s))
        return _as_float(total_rate_fn(state, temperature, modifier))

    def F(tau: float) -> float:
        if tau <= 0.0:
            return -eta
        fa = f(0.0)
        fb = f(tau)
        fm = f(0.5 * tau)
        whole = kmc._simpson_step(f, 0.0, tau, fa, fb, fm)
        tol = 1e-9 * max(abs(whole), 1e-30)
        integral = kmc._adaptive_simpson(f, 0.0, tau, fa, fb, fm, whole, tol, depth)
        return integral - eta

    # Initial bracket: the constant-rate wait; widen geometrically for
    # cooling schedules (rates drop with time, so the root is farther).
    hi = min(eta / r0, tau_max) if math.isfinite(tau_max) else eta / r0
    if hi <= 0.0:
        return tau_max
    lo = 0.0
    F_hi = F(hi)
    while F_hi <= 0.0 and hi < tau_max:
        lo = hi
        hi = min(2.0 * hi, tau_max)
        F_hi = F(hi)
    if F_hi <= 0.0:
        return tau_max  # the event falls beyond the window
    if F(lo) > 0.0:  # pragma: no cover - bracket sanity (F(0) = -eta < 0)
        lo = 0.0

    tolerance = 1e-8 * max(eta, 1e-30)
    tau = hi
    F_val = F_hi
    for _ in range(max_iter):
        if hi - lo <= 1e-10 * max(hi, 1e-300):
            # Deterministic width-based convergence: the bracket is far
            # narrower than the root itself.
            return 0.5 * (lo + hi)
        if abs(F_val) <= tolerance:
            return tau
        if hi / max(lo, 1e-300) > 4.0:
            # Geometric bisection while the bracket spans decades.
            lo_eff = max(lo, hi * 1e-12)
            tau_cand = math.sqrt(lo_eff * hi)
        else:
            dF = f(tau)
            tau_cand = tau - F_val / dF if dF > 0.0 else 0.5 * (lo + hi)
            if not (lo < tau_cand < hi):
                tau_cand = 0.5 * (lo + hi)
        F_cand = F(tau_cand)
        if F_cand > 0.0:
            hi = tau_cand
        else:
            lo = tau_cand
        tau = tau_cand
        F_val = F_cand
    return 0.5 * (lo + hi)


def run_temperature_program(
    kmc: EventDrivenKMC,
    *,
    schedule: TemperatureSchedule,
    t_end: float,
    max_events: int = 2_000_000,
    wall_time_budget_s: float | None = None,
    recorder: object | None = None,
    start_time: float | None = None,
    quadrature_subdivisions: int = 4,
    max_nr_iterations: int = 60,
    wall_clock: Callable[[], float] | None = None,
) -> TemperatureProgramResult:
    """Run a temperature-programmed (TPD/TPR) KMC simulation.

    The temperature follows ``schedule`` (a callable object with
    ``temperature_at(time)``, e.g. :class:`LinearTemperatureRamp`).
    Each event time is obtained by a Newton-Raphson solve of the
    escape-time integral ``integral_0^tau R(T(t0+s)) ds = -ln u`` so the
    time-dependent temperature is folded into the waiting-time
    distribution.  The loop is serial Python (the KMC event loop stays
    serial); the per-evaluation propensity is a JIT-compiled function of
    ``(state, temperature)`` when the mechanism has no numpy-based
    general cluster expansion attached.

    Parameters
    ----------
    schedule:
        Temperature program ``T(t)`` in Kelvin.
    t_end:
        Simulation time at which the program stops (may be
        ``float("inf")`` when only event budgets apply).
    max_events:
        Maximum number of accepted events.
    wall_time_budget_s:
        Wall-clock budget; the run stops at the next event boundary once
        exceeded.
    recorder:
        Optional ``KMCEventRecorder`` from ``hetkin.lattice.output``;
        every event is fed to it.
    start_time:
        Starting simulation time (defaults to the current ``self.time``,
        which makes resuming a checkpointed ramp trivial).
    quadrature_subdivisions:
        Adaptive-Simpson recursion depth cap per escape-integral
        evaluation.
    max_nr_iterations:
        Safeguarded-iteration cap for the escape-time root solve.
    wall_clock:
        Callable returning wall-clock seconds (testability hook).

    Returns
    -------
    :class:`TemperatureProgramResult` with the per-event trajectory.

    Notes
    -----
    ``self.temperature`` is set to the schedule temperature after the
    run (and during it), so downstream coverages and rates reflect the
    final temperature of the program.
    """
    import time as _time

    t_ref = _as_float(kmc.temperature)
    if t_ref <= 0.0:
        raise ValueError("temperature-programmed runs require a positive temperature")
    t0 = _as_float(start_time) if start_time is not None else _as_float(kmc.time)
    t_end_f = _as_float(t_end)
    if not (t_end_f > t0):
        raise ValueError(f"t_end ({t_end_f}) must be greater than start time ({t0})")
    max_events = _as_int(max_events)
    if max_events < 1:
        raise ValueError("max_events must be >= 1")
    t_schedule = _as_float(schedule.temperature_at(t0))
    if not (t_schedule > 0.0) or not math.isfinite(t_schedule):
        raise ValueError("schedule must produce positive finite temperatures")
    clock = wall_clock if wall_clock is not None else _time.perf_counter

    kmc._capture_ramp_rate_profile()
    n_pattern = _as_int(kmc._pattern_event_base_rates.shape[0]) if kmc._has_pattern_events else 0
    n_slots = _as_int(kmc._event_base_rates.shape[0]) + n_pattern

    if getattr(kmc, "_general_ce", None) is None:
        # A named instance method (not a local closure) is jitted so the
        # compile fingerprint depends only on the static model config and
        # shapes -- the JAX persistent cache then serves identical
        # mechanisms across instances, avoiding one compile per instance.
        if kmc._ramp_total_rate_jit is None:
            kmc._ramp_total_rate_jit = jax.jit(kmc._sum_rates_at_temperature)
        total_rate_fn: Callable[[Any, Any, Any], Any] = kmc._ramp_total_rate_jit
    else:  # general-CE corrections are numpy based and cannot be traced
        total_rate_fn = kmc._sum_rates_at_temperature

    labels = None
    if recorder is not None:
        labels = _process_label_table(kmc)

    hook = kmc._activation_energy_hook
    zero_modifier = jnp.zeros((n_slots,), dtype=float)

    def modifier_at(state: jax.Array, temperature: float) -> jax.Array:
        if hook is None:
            return zero_modifier
        modifier = hook.barrier_modifier(state, kmc)
        modifier = jnp.asarray(modifier, dtype=float)
        if modifier.shape[0] != n_slots:
            raise ValueError(
                "activation-energy hook must return one modifier per "
                f"event slot ({n_slots}), got {modifier.shape[0]}"
            )
        return modifier

    state = kmc._state
    time = t0
    key = kmc._key
    wall_start = clock()
    events = 0
    stop_reason = "t_end"
    times_py: list[float] = [time]
    temps_py: list[float] = [t_schedule]
    covs_py: list[np.ndarray] = [np.asarray(kmc._coverage_vector(state), dtype=np.float64)]
    kmc.temperature = t_schedule
    if recorder is not None:
        cast(_KMCEventRecorderLike, recorder).begin(time=time, state=state, temperature=t_schedule)

    while events < max_events:
        if time >= t_end_f - 1e-12:
            stop_reason = "t_end"
            break
        if wall_time_budget_s is not None:
            elapsed = clock() - wall_start
            if elapsed >= _as_float(wall_time_budget_s):
                stop_reason = "wall_time"
                break
        t_cur = _as_float(schedule.temperature_at(time))
        kmc.temperature = t_cur
        modifier = modifier_at(state, t_cur)
        r0 = _as_float(total_rate_fn(state, t_cur, modifier))
        if not (r0 > 0.0):
            stop_reason = "stalled"
            break
        u_key, choice_key, next_key = jax.random.split(key, 3)
        u = _as_float(jax.random.uniform(u_key, dtype=float))
        eta = -math.log(max(u, _EPS))
        tau = kmc._solve_event_time(
            state,
            schedule,
            time,
            r0,
            eta,
            total_rate_fn,
            modifier,
            tau_max=t_end_f - time,
            max_iterations=max_nr_iterations,
            quad_depth=quadrature_subdivisions,
        )
        if time + tau >= t_end_f - 1e-12:
            stop_reason = "t_end"
            break
        time_new = time + tau
        t_new = _as_float(schedule.temperature_at(time_new))
        kmc.temperature = t_new
        modifier_new = modifier_at(state, t_new)
        rates = kmc._rates_at_temperature(state, t_new, modifier_new)
        total_new = _as_float(jnp.sum(rates))
        if not (total_new > 0.0):
            stop_reason = "stalled"
            break
        threshold = _as_float(jax.random.uniform(choice_key, dtype=float)) * total_new
        cumulative = jnp.cumsum(rates)
        event_index = _as_int(
            jnp.clip(
                jnp.searchsorted(cumulative, threshold, side="right"),
                0,
                cumulative.shape[0] - 1,
            )
        )
        state = kmc._apply_event(state, jnp.asarray(event_index))
        time = time_new
        key = next_key
        events += 1
        if recorder is not None:
            cast(_KMCEventRecorderLike, recorder).record_event(
                time=time,
                state=state,
                event_label=cast(list[str], labels)[event_index],
                temperature=t_new,
            )
        times_py.append(time)
        temps_py.append(t_new)
        covs_py.append(np.asarray(kmc._coverage_vector(state), dtype=np.float64))

    if events >= max_events:
        stop_reason = "max_events"
    kmc._state = state
    kmc.time = time
    kmc._key = key
    kmc.step_number += events
    from .models import TemperatureProgramResult

    return TemperatureProgramResult(
        times=jnp.asarray(times_py, dtype=float),
        temperatures=jnp.asarray(temps_py, dtype=float),
        coverages=jnp.asarray(np.stack(covs_py, axis=0), dtype=float),
        stop_reason=stop_reason,
        events_executed=events,
    )


def run_with_reporting(kmc: EventDrivenKMC, *, steps: int, recorder: object | None) -> int:
    """Serial fixed-temperature run feeding every event to a recorder.

    Mirrors the core step semantics (same RNG split and event-selection
    conventions as :meth:`run`) while exposing the executed event index
    to an external report recorder (see
    :class:`~hetkin.lattice.output.KMCEventRecorder`).  The loop stays
    serial; returns the number of executed events.
    """
    steps = _as_int(steps)
    if steps < 0:
        raise ValueError("steps must be >= 0")
    labels = _process_label_table(kmc)
    executed = 0
    if recorder is not None:
        cast(_KMCEventRecorderLike, recorder).begin(
            time=kmc.time, state=kmc._state, temperature=kmc.temperature
        )
    for _ in range(steps):
        rates = kmc._event_rates(kmc._state)
        total_rate = _as_float(jnp.sum(rates))
        if total_rate <= 0.0:
            break
        choice_key, wait_key, next_key = jax.random.split(kmc._key, 3)
        threshold = _as_float(jax.random.uniform(choice_key, dtype=float)) * total_rate
        cumulative = jnp.cumsum(rates)
        event_index = _as_int(
            jnp.clip(
                jnp.searchsorted(cumulative, threshold, side="right"),
                0,
                cumulative.shape[0] - 1,
            )
        )
        next_state = kmc._apply_event(kmc._state, jnp.asarray(event_index))
        wait = (
            -math.log(max(_as_float(jax.random.uniform(wait_key, dtype=float)), _EPS)) / total_rate
        )
        kmc._state = next_state
        kmc.time += wait
        kmc._key = next_key
        kmc.step_number += 1
        executed += 1
        if recorder is not None:
            cast(_KMCEventRecorderLike, recorder).record_event(
                time=kmc.time,
                state=kmc._state,
                event_label=labels[event_index],
                temperature=kmc.temperature,
            )
    return executed
