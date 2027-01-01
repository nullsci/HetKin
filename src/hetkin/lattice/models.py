#!/usr/bin/env python3
"""Temperature schedules, canonical ZGB model, and rate-rescaling KMC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core import ElementaryStep
import hetkin.lattice.acceleration as _accel
from hetkin.lattice.nanoparticle import NanoparticleGeometry

from .engine import EventDrivenKMC
from .geometry import (
    _EPS,
    ClusterExpansion,
    KMCTrajectory,
    Lattice,
    MultiSiteLattice,
    _as_float,
    _as_int,
)

if TYPE_CHECKING:
    from hetkin.schema.lattice import TemperatureRampDef


class TemperatureSchedule(Protocol):
    """Time-dependent temperature program ``T(t)`` in Kelvin.

    Run-control entries such as
    :meth:`EventDrivenKMC.run_temperature_program` accept any object with
    ``temperature_at(time)`` and ``time_at(temperature)``; the schedules in
    this module also implement ``__call__`` so plain callables can be used.
    Implementations must be pure Python (no JAX tracing).
    """

    def temperature_at(self, time: float) -> float:
        """Return the temperature (K) at simulation time ``time``."""
        ...

    def time_at(self, temperature: float) -> float:
        """Return the simulation time at which ``temperature`` is reached."""
        ...

    def __call__(self, time: float) -> float:
        return self.temperature_at(time)


@dataclass(frozen=True, slots=True)
class LinearTemperatureRamp(TemperatureSchedule):
    """Linear temperature program ``T(t) = T0 + beta * (t - t0)``.

    Parameters
    ----------
    start_temperature:
        Initial temperature in Kelvin (must be > 0).
    heating_rate:
        Heating rate in K/s (nonzero; negative rates cool the sample).
    start_time:
        Simulation time at which the ramp begins.
    end_temperature:
        Optional clamp: the temperature never passes this value (the ramp
        holds isothermally once reached).
    """

    start_temperature: float
    heating_rate: float
    start_time: float = 0.0
    end_temperature: float | None = None

    def __post_init__(self) -> None:
        if _as_float(self.start_temperature) <= 0.0:
            raise ValueError("start_temperature must be > 0")
        if _as_float(self.heating_rate) == 0.0:
            raise ValueError("heating_rate must be nonzero")
        if self.end_temperature is not None and _as_float(self.end_temperature) <= 0.0:
            raise ValueError("end_temperature must be > 0")

    def temperature_at(self, time: float) -> float:
        temperature = _as_float(self.start_temperature) + _as_float(self.heating_rate) * (
            _as_float(time) - _as_float(self.start_time)
        )
        if self.end_temperature is not None:
            end = _as_float(self.end_temperature)
            if _as_float(self.heating_rate) > 0.0:
                temperature = min(temperature, end)
            else:
                temperature = max(temperature, end)
        return temperature

    def time_at(self, temperature: float) -> float:
        target = _as_float(temperature)
        if self.end_temperature is not None:
            end = _as_float(self.end_temperature)
            target = min(target, end) if _as_float(self.heating_rate) > 0.0 else max(target, end)
        return _as_float(self.start_time) + (
            target - _as_float(self.start_temperature)
        ) / _as_float(self.heating_rate)

    @property
    def end_time(self) -> float | None:
        """Simulation time at which the clamp temperature is reached."""
        if self.end_temperature is None:
            return None
        return self.time_at(self.end_temperature)


@dataclass(frozen=True, slots=True)
class PiecewiseLinearTemperatureSchedule(TemperatureSchedule):
    """Piecewise-linear temperature program through ``(times, temperatures)``.

    Linear interpolation between breakpoints; outside the breakpoint range
    the schedule holds at the endpoint temperature (isothermal soak), which
    is the natural form for multi-ramp TPR programs.
    """

    times: tuple[float, ...]
    temperatures: tuple[float, ...]

    def __post_init__(self) -> None:
        times = tuple(_as_float(value) for value in self.times)
        temperatures = tuple(_as_float(value) for value in self.temperatures)
        if len(times) < 2 or len(temperatures) != len(times):
            raise ValueError("schedule needs at least two (time, temperature) breakpoints")
        if any(right <= left for left, right in zip(times, times[1:], strict=False)):
            raise ValueError("schedule times must be strictly increasing")
        if any(value <= 0.0 for value in temperatures):
            raise ValueError("schedule temperatures must be > 0")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "temperatures", temperatures)

    def temperature_at(self, time: float) -> float:
        return _as_float(np.interp(_as_float(time), self.times, self.temperatures))

    def time_at(self, temperature: float) -> float:
        target = _as_float(temperature)
        for left, right, t_left, t_right in zip(
            self.times, self.times[1:], self.temperatures, self.temperatures[1:], strict=False
        ):
            if min(t_left, t_right) <= target <= max(t_left, t_right):
                if t_right == t_left:
                    return _as_float(left)
                fraction = (target - t_left) / (t_right - t_left)
                return _as_float(left) + fraction * (_as_float(right) - _as_float(left))
        raise ValueError(f"temperature target {target} K is never reached by the schedule")


def schedule_from_schema(ramp: TemperatureRampDef) -> TemperatureSchedule:
    """Lower a canonical ``TemperatureRampDef`` into a runtime schedule."""
    from hetkin.schema.lattice import TemperatureRampDef

    if not isinstance(ramp, TemperatureRampDef):
        raise TypeError(f"expected TemperatureRampDef, got {type(ramp).__name__}")
    if ramp.times is not None:
        return PiecewiseLinearTemperatureSchedule(
            times=ramp.times,
            temperatures=cast(tuple[float, ...], ramp.temperatures),
        )
    return LinearTemperatureRamp(
        start_temperature=cast(float, ramp.start_temperature),
        heating_rate=cast(float, ramp.heating_rate),
        start_time=ramp.start_time,
        end_temperature=ramp.end_temperature,
    )


@dataclass(frozen=True, slots=True)
class TemperatureProgramResult:
    """Outcome of a temperature-programmed (TPD/TPR) KMC run.

    ``times`` / ``temperatures`` / ``coverages`` are the per-event sampled
    trajectory (columns of ``coverages`` follow the KMC coverage-species
    convention: surface species then ``"empty"``).  ``stop_reason`` is one
    of ``"t_end"``, ``"max_events"``, ``"wall_time"``, or ``"stalled"``.
    """

    times: jax.Array
    temperatures: jax.Array
    coverages: jax.Array
    stop_reason: str
    events_executed: int

    @property
    def trajectory(self) -> KMCTrajectory:
        return KMCTrajectory(times=self.times, coverages=self.coverages)


class CanonicalZGBModel:
    """Canonical ZGB adsorption-attempt model with optional phase-aware seeding."""

    EMPTY_CODE = 0
    CO_CODE = 1
    O_CODE = 2

    def __init__(
        self,
        *,
        size_x: int,
        size_y: int,
        y_co: float | jax.Array,
        lattice_type: str = "rectangular",
        initialization: str = "phase_aware",
        step_counting: str = "attempts",
    ) -> None:
        self.lattice = Lattice(size_x=size_x, size_y=size_y, lattice_type=lattice_type)
        self.y_co = jnp.asarray(y_co, dtype=float)
        self.initialization = str(initialization).strip().lower()
        if self.initialization not in {"empty", "phase_aware"}:
            raise ValueError("initialization must be either 'empty' or 'phase_aware'")
        self.step_counting = str(step_counting).strip().lower()
        if self.step_counting not in {"attempts", "accepted_events"}:
            raise ValueError("step_counting must be either 'attempts' or 'accepted_events'")
        self.coverage_species = ("CO*", "O*", "empty")
        self._state = jnp.zeros((self.lattice.size,), dtype=jnp.int32)
        self._seed_code = jnp.where(
            self.y_co <= 0.30,
            self.O_CODE,
            jnp.where(self.y_co >= 0.55, self.CO_CODE, self.EMPTY_CODE),
        ).astype(jnp.int32)
        self._seed_occupancy = jnp.where(
            self.y_co <= 0.30,
            0.80,
            jnp.where(self.y_co >= 0.55, 0.60, 0.0),
        )

    def _initial_state(self, key: jax.Array) -> jax.Array:
        if self.initialization == "empty":
            return self._state

        def phase_seed(_: None) -> jax.Array:
            mask = (
                jax.random.uniform(key, shape=(self.lattice.size,), dtype=float)
                < self._seed_occupancy
            )
            seeded = jnp.where(mask, self._seed_code, self.EMPTY_CODE)
            return seeded.astype(jnp.int32)

        return cast(
            jax.Array,
            jax.lax.cond(
                jnp.any(self._state != self.EMPTY_CODE),
                lambda _: self._state,
                phase_seed,
                operand=None,
            ),
        )

    @staticmethod
    def _masked_choice(
        candidates: jax.Array,
        mask: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        scores = jax.random.uniform(key, shape=mask.shape, dtype=float)
        scores = jnp.where(mask, scores, -jnp.inf)
        index = jnp.argmax(scores)
        return candidates[index], jnp.any(mask)

    def _quench_o_with_adjacent_co(
        self,
        state: jax.Array,
        site: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        def quench(current: jax.Array) -> jax.Array:
            neighbors = self.lattice.neighbor_matrix[site]
            partner, has_partner = self._masked_choice(
                neighbors,
                current[neighbors] == self.CO_CODE,
                key,
            )

            def react(updated: jax.Array) -> jax.Array:
                updated = updated.at[site].set(self.EMPTY_CODE)
                return updated.at[partner].set(self.EMPTY_CODE)

            return cast(
                jax.Array, jax.lax.cond(has_partner, react, lambda updated: updated, current)
            )

        return cast(
            jax.Array,
            jax.lax.cond(state[site] == self.O_CODE, quench, lambda current: current, state),
        )

    def _attempt_co_adsorption(
        self,
        state: jax.Array,
        site: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def adsorb(current: jax.Array) -> tuple[jax.Array, jax.Array]:
            neighbors = self.lattice.neighbor_matrix[site]
            partner, has_partner = self._masked_choice(
                neighbors,
                current[neighbors] == self.O_CODE,
                key,
            )

            def react(updated: jax.Array) -> tuple[jax.Array, jax.Array]:
                return updated.at[partner].set(self.EMPTY_CODE), jnp.asarray(True)

            def persist(updated: jax.Array) -> tuple[jax.Array, jax.Array]:
                return updated.at[site].set(self.CO_CODE), jnp.asarray(True)

            return cast(
                tuple[jax.Array, jax.Array], jax.lax.cond(has_partner, react, persist, current)
            )

        return cast(
            tuple[jax.Array, jax.Array],
            jax.lax.cond(
                state[site] == self.EMPTY_CODE,
                adsorb,
                lambda current: (current, jnp.asarray(False)),
                state,
            ),
        )

    def _attempt_o2_adsorption(
        self,
        state: jax.Array,
        site_a: jax.Array,
        site_b: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def adsorb(current: jax.Array) -> tuple[jax.Array, jax.Array]:
            placed = current.at[jnp.asarray([site_a, site_b], dtype=jnp.int32)].set(
                jnp.asarray([self.O_CODE, self.O_CODE], dtype=jnp.int32)
            )
            first_key, second_key = jax.random.split(key)
            after_first = self._quench_o_with_adjacent_co(placed, site_a, first_key)
            return self._quench_o_with_adjacent_co(after_first, site_b, second_key), jnp.asarray(
                True
            )

        empty_pair = (state[site_a] == self.EMPTY_CODE) & (state[site_b] == self.EMPTY_CODE)
        return cast(
            tuple[jax.Array, jax.Array],
            jax.lax.cond(
                empty_pair,
                adsorb,
                lambda current: (current, jnp.asarray(False)),
                state,
            ),
        )

    def _step(self, state: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        site_key, branch_key, neighbor_key, action_key = jax.random.split(key, 4)
        site = jax.random.randint(site_key, (), 0, self.lattice.size, dtype=jnp.int32)
        neighbor_slot = jax.random.randint(
            neighbor_key,
            (),
            0,
            self.lattice.coordination_number,
            dtype=jnp.int32,
        )
        site_b = self.lattice.neighbor_matrix[site, neighbor_slot]

        def co_branch(current: jax.Array) -> tuple[jax.Array, jax.Array]:
            return self._attempt_co_adsorption(current, site, action_key)

        def o2_branch(current: jax.Array) -> tuple[jax.Array, jax.Array]:
            return self._attempt_o2_adsorption(current, site, site_b, action_key)

        return cast(
            tuple[jax.Array, jax.Array],
            jax.lax.cond(
                jax.random.uniform(branch_key, dtype=float) < self.y_co,
                co_branch,
                o2_branch,
                state,
            ),
        )

    def _coverage_vector(self, state: jax.Array) -> jax.Array:
        counts = jnp.bincount(state, length=3)
        return (
            jnp.asarray(
                [
                    counts[self.CO_CODE],
                    counts[self.O_CODE],
                    counts[self.EMPTY_CODE],
                ],
                dtype=float,
            )
            / self.lattice.size
        )

    def _simulate_to_count(
        self,
        *,
        initial_state: jax.Array,
        key: jax.Array,
        target_count: int,
    ) -> tuple[jax.Array, jax.Array]:
        target = jnp.asarray(target_count, dtype=jnp.int32)

        if self.step_counting == "accepted_events":

            def cond_fn(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                accepted, _, _ = carry
                return accepted < target

            def body_fn(
                carry: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                accepted, current_state, current_key = carry
                step_key, next_key = jax.random.split(current_key)
                next_state, accepted_flag = self._step(current_state, step_key)
                return accepted + accepted_flag.astype(jnp.int32), next_state, next_key

            _, final_state, final_key = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (jnp.asarray(0, dtype=jnp.int32), initial_state, key),
            )
            return final_state, final_key

        def attempt_cond_fn(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            iteration, _, _ = carry
            return iteration < target

        def attempt_body_fn(
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            iteration, current_state, current_key = carry
            step_key, next_key = jax.random.split(current_key)
            next_state, _ = self._step(current_state, step_key)
            return iteration + 1, next_state, next_key

        _, final_state, final_key = jax.lax.while_loop(
            attempt_cond_fn,
            attempt_body_fn,
            (jnp.asarray(0, dtype=jnp.int32), initial_state, key),
        )
        return final_state, final_key

    def _simulate_trajectory_at_steps(
        self, *, key: jax.Array, sample_steps: jax.Array
    ) -> KMCTrajectory:
        step_array = jnp.asarray(sample_steps, dtype=jnp.int32)
        step_list = [_as_int(value) for value in step_array.tolist()]
        init_key, run_key = jax.random.split(key)
        state = self._initial_state(init_key)
        current_key = run_key
        sampled_coverages: list[jax.Array] = []
        sampled_times: list[float] = []

        prev_events = 0
        for target_events in step_list:
            delta_events = target_events - prev_events
            state, current_key = self._simulate_to_count(
                initial_state=state,
                key=current_key,
                target_count=delta_events,
            )
            prev_events = target_events
            sampled_coverages.append(self._coverage_vector(state))
            sampled_times.append(_as_float(target_events))

        self._state = state
        return KMCTrajectory(
            times=jnp.asarray(sampled_times, dtype=float),
            coverages=jnp.stack(sampled_coverages, axis=0),
        )

    def _simulate(self, *, initial_state: jax.Array, key: jax.Array, steps: int) -> jax.Array:
        final_state, _ = self._simulate_to_count(
            initial_state=initial_state,
            key=key,
            target_count=steps,
        )
        return final_state

    def run_many(self, *, keys: jax.Array, steps: int) -> jax.Array:
        keys = jnp.asarray(keys)

        def simulate(key: jax.Array) -> jax.Array:
            init_key, run_key = jax.random.split(key)
            return self._coverage_vector(
                self._simulate(
                    initial_state=self._initial_state(init_key),
                    key=run_key,
                    steps=_as_int(steps),
                )
            )

        return jax.vmap(simulate)(keys)

    def run_trajectory(self, *, key: jax.Array, steps: int, sample_count: int) -> KMCTrajectory:
        sample_steps = jnp.linspace(0, steps, sample_count).round().astype(jnp.int32)
        return self.run_trajectory_at_steps(key=key, sample_steps=sample_steps)

    def run_trajectory_at_steps(self, *, key: jax.Array, sample_steps: jax.Array) -> KMCTrajectory:
        step_array = jnp.asarray(sample_steps, dtype=jnp.int32)
        if step_array.ndim != 1:
            raise ValueError("sample_steps must be a one-dimensional array")
        step_list = [_as_int(value) for value in step_array.tolist()]
        if any(step < 0 for step in step_list):
            raise ValueError("sample_steps must be non-negative")
        if step_list != sorted(step_list):
            raise ValueError("sample_steps must be sorted in nondecreasing order")
        return self._simulate_trajectory_at_steps(key=key, sample_steps=step_array)


@dataclass(frozen=True, slots=True)
class TemporalAccelerationConfig:
    """Legacy superbasin configuration, retained for import compatibility.

    Superbasin temporal acceleration is not implemented: an earlier prototype
    advanced the simulation clock without executing escape events, which
    produced biased times and TOFs, and the code was removed.  No implemented
    strategy consumes this configuration; selecting ``"superbasin"`` on
    :class:`AcceleratedKMC` fails closed with a ``ValueError``.

    Parameters
    ----------
    execution_steps:
        Number of KMC steps between superbasin-detection windows (unused).
    buffer_parameter:
        Unused legacy field.
    threshold_parameter:
        Unused legacy field.
    min_forward_events:
        Unused legacy field.
    """

    execution_steps: int = 500
    buffer_parameter: float = 1.0
    threshold_parameter: float = 0.1
    min_forward_events: int = 20


class AcceleratedKMC(EventDrivenKMC):
    """EventDrivenKMC with pluggable temporal-acceleration strategies.

    Uses Python-level outer loop (for acceleration dispatch and equilibration
    detection) wrapping the JAX-JIT inner loop (for fast KMC stepping).  This
    avoids the JAX static-graph constraint while still benefiting from JAX JIT
    for the inner hot loop.

    Implemented strategies:

    - ``"none"`` (default): exact rejection-free KMC with event counting,
      identical to plain ``EventDrivenKMC.run``.
    - ``"rate_rescaling"``: Zacros-style quasi-equilibrium rate-constant
      rescaling that preserves ``K_eq`` exactly.

    The ``"superbasin"`` and ``"tau_leaping"`` strategies are *not
    implemented* and their prototype code has been removed: the earlier loops
    advanced the clock and event counters without executing physically valid
    events (tau-leaping re-applied events to the same site without legality
    checks and executed one critical event per leap unconditionally; the
    superbasin path inflated the clock without executing an escape event).
    Selecting either spelling raises :class:`ValueError` immediately at
    :meth:`set_acceleration_strategy` instead of returning silently wrong
    trajectories.

    The remaining keyword arguments (``lattice``, ``mechanism``,
    ``cluster_expansion``, ``temperature``, the feed and seed options, and
    ``backend``) are those of ``EventDrivenKMC`` and are passed on to it.

    Parameters
    ----------
    acceleration:
        Legacy superbasin configuration, accepted for import compatibility;
        no implemented strategy consumes it.  Pass ``None`` (default) for the
        exact KMC path.
    """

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
        acceleration: TemporalAccelerationConfig | None = None,
    ) -> None:
        super().__init__(
            lattice=lattice,
            mechanism=mechanism,
            cluster_expansion=cluster_expansion,
            temperature=temperature,
            pressure_bar=pressure_bar,
            gas_composition=gas_composition,
            random_seed=random_seed,
            pressure=pressure,
            molar_fractions=molar_fractions,
            backend=backend,
        )
        self.acceleration = acceleration or TemporalAccelerationConfig()
        self._step_fwd_counts: dict[int, int] = {}
        self._step_rev_counts: dict[int, int] = {}
        self._original_base_rates: jax.Array = self._event_base_rates
        self._equilibrated_steps: frozenset[int] = frozenset()
        self._kmc_step_jit = jax.jit(self._kmc_step)
        # Acceleration strategy dispatch.  Default "none": a freshly built
        # AcceleratedKMC runs the exact KMC kernel until a strategy is
        # explicitly selected (the previously implicit "superbasin" default
        # was an unimplemented prototype that produced wrong physics).
        self._acceleration_strategy: str = "none"
        self._rate_rescaling_config: _accel.RateRescalingConfig | None = None
        self._canonical_acceleration_diagnostics: dict[str, object] = {}
        # Build slot ranges eagerly so counter tracking works immediately
        self._build_step_slot_ranges()

    def set_acceleration_strategy(
        self,
        strategy: str | _accel.AccelerationStrategy,
        config: TemporalAccelerationConfig | _accel.RateRescalingConfig | None = None,
    ) -> None:
        """Switch the active acceleration strategy.

        Parameters
        ----------
        strategy:
            One of ``"none"`` or ``"rate_rescaling"`` (or the corresponding
            enum value).  The reserved spellings ``"superbasin"`` and
            ``"tau_leaping"`` have no implementation and raise
            :class:`ValueError` here rather than being deferred to run time.
        config:
            Strategy-specific configuration object.  When ``None`` the
            existing/default config is retained.

        Raises
        ------
        ValueError
            For unknown strategies and for the unimplemented reserved
            spellings ``"superbasin"`` / ``"tau_leaping"``.
        """
        if isinstance(strategy, _accel.AccelerationStrategy):
            strategy_str = strategy.value
        else:
            strategy_str = str(strategy).strip().lower()
        if strategy_str in _accel.RESERVED_STRATEGIES:
            raise ValueError(
                f"acceleration strategy {strategy_str!r} is not implemented: the prototype "
                "produced statistically wrong trajectories and was removed. Use strategy "
                "'none' (exact KMC) or 'rate_rescaling' (K_eq-preserving rescaling)."
            )
        valid = {s.value for s in _accel.AccelerationStrategy}
        if strategy_str not in valid:
            raise ValueError(
                f"unknown acceleration strategy {strategy_str!r}; choose from {sorted(valid)}"
            )
        self._acceleration_strategy = strategy_str
        if config is not None:
            if isinstance(config, TemporalAccelerationConfig):
                self.acceleration = config
            elif isinstance(config, _accel.RateRescalingConfig):
                self._rate_rescaling_config = config

    def _reset_counters(self) -> None:
        n_steps = len(self.mechanism)
        self._step_fwd_counts = {i: 0 for i in range(n_steps)}
        self._step_rev_counts = {i: 0 for i in range(n_steps)}

    def _build_step_slot_ranges(self) -> None:
        """Pre-compute [start, end) slot index ranges per mechanism step."""
        ranges: list[tuple[int, int]] = []
        slot = 0
        for step in self.mechanism:
            surface_reactants = tuple(step.surface_reactants)
            order = len(surface_reactants)
            if order == 1:
                n_fwd = self.lattice.size
            else:
                n_fwd = sum(len(self.lattice.get_neighbors(s)) for s in range(self.lattice.size))
            fwd_start, fwd_end = slot, slot + n_fwd
            slot += n_fwd
            ranges.append((fwd_start, fwd_end))
        self._step_slot_ranges: list[tuple[int, int]] = ranges

    def _event_index_to_step(self, event_index: int) -> int:
        """Map an event-slot index to its mechanism-step index."""
        for step_idx, (start, end) in enumerate(self._step_slot_ranges):
            if start <= event_index < end:
                return step_idx
        return -1

    def _update_counters_from_event(self, event_index: int) -> None:
        """Increment forward/reverse counters for the executed event."""
        step_idx = self._event_index_to_step(event_index)
        if step_idx < 0:
            return
        # Every mechanism step generates only forward-direction slots.
        # Reverse events are the forward slots of the *reverse* step
        # (if present).
        self._step_fwd_counts[step_idx] = self._step_fwd_counts.get(step_idx, 0) + 1
        # Also count as reverse for the paired step
        rev_idx = self._find_reverse_step(step_idx)
        if rev_idx is not None and rev_idx != step_idx:
            self._step_rev_counts[rev_idx] = self._step_rev_counts.get(rev_idx, 0) + 1

    def _find_reverse_step(self, step_idx: int) -> int | None:
        """Find the mechanism step that is the microscopic reverse of step_idx.

        Returns the index of the reverse step, or ``None`` if no reverse
        step exists.  The result is cached after first computation.
        """
        if self._reverse_step_map is None:
            self._reverse_step_map = {}
            for i, si in enumerate(self.mechanism):
                for j, sj in enumerate(self.mechanism):
                    if i == j:
                        continue
                    ri = tuple(sorted(si.surface_reactants))
                    pi = tuple(sorted(si.surface_products))
                    rj = tuple(sorted(sj.surface_reactants))
                    pj = tuple(sorted(sj.surface_products))
                    if ri == pj and pi == rj:
                        self._reverse_step_map[i] = j
                        break
                if i not in self._reverse_step_map:
                    self._reverse_step_map[i] = None
        return self._reverse_step_map.get(step_idx)

    def _run_with_counting(self, steps: int) -> int:
        """Run KMC steps one at a time in Python, tracking event counters.

        Returns the number of executed events.
        """
        executed = 0
        for _ in range(steps):
            rates = self._event_rates(self._state)
            total_rate = _as_float(jnp.sum(rates))
            if total_rate <= 0.0:
                break
            choice_key, wait_key, next_key = jax.random.split(self._key, 3)
            threshold = _as_float(jax.random.uniform(choice_key, dtype=float)) * total_rate
            cumulative = jnp.cumsum(rates)
            event_index = _as_int(
                jnp.clip(
                    jnp.searchsorted(cumulative, threshold, side="right"),
                    0,
                    cumulative.shape[0] - 1,
                )
            )
            self._state = self._apply_event(self._state, jnp.asarray(event_index))
            wait = (
                -_as_float(jnp.log(jnp.maximum(jax.random.uniform(wait_key, dtype=float), _EPS)))
                / total_rate
            )
            self.time += wait
            self._key = next_key
            self.step_number += 1
            executed += 1
            self._update_counters_from_event(event_index)
        return executed

    def run_accelerated(self, *, steps: int) -> KMCTrajectory:
        """Run KMC with the active acceleration strategy.

        Only ``"none"`` (exact KMC) and ``"rate_rescaling"`` (K_eq-preserving
        quasi-equilibrium rescaling) are implemented; the ``"superbasin"``
        and ``"tau_leaping"`` spellings cannot be selected at all (they are
        rejected by :meth:`set_acceleration_strategy` with a ``ValueError``
        because no statistically correct implementation exists).

        Parameters
        ----------
        steps:
            Total number of KMC steps to execute.

        Returns
        -------
        :class:`KMCTrajectory` sampled once per execution window.
        """
        strategy = self._acceleration_strategy
        if strategy == "none":
            return self._run_accelerated_none(steps=steps)
        if strategy == "rate_rescaling":
            return self._run_accelerated_rate_rescaling(steps=steps)
        raise ValueError(f"unknown strategy {strategy!r}")

    def run_canonical_trajectory_at_steps(
        self,
        *,
        key: jax.Array,
        sample_steps: jax.Array,
    ) -> KMCTrajectory:
        """Run the fail-closed canonical trajectory acceleration contract.

        Explicit ``none`` delegates to the inherited exact trajectory kernel so
        seed-for-seed behavior is unchanged. ``rate_rescaling`` uses event-count
        detection windows while preserving the requested canonical sample grid.
        Other helper strategies are intentionally unavailable through this entry.
        """

        strategy = self._acceleration_strategy
        if strategy == "none":
            step_array = jnp.asarray(sample_steps, dtype=jnp.int32)
            requested_events = _as_int(step_array[-1]) if step_array.size else 0
            self._canonical_acceleration_diagnostics = {
                "strategy": "none",
                "support_level": "exact",
                "implementation": "AcceleratedKMC",
                "requested_events": requested_events,
                "detection_windows": 0,
                "rescaling_updates": 0,
                "max_applied_rescale_factor": 1.0,
            }
            return super().run_trajectory_at_steps(key=key, sample_steps=step_array)
        if strategy == "rate_rescaling":
            return self._run_canonical_rate_rescaling_at_steps(
                key=key,
                sample_steps=sample_steps,
            )
        raise ValueError(
            "canonical trajectory execution supports acceleration strategy 'none' or "
            f"'rate_rescaling'; got {strategy!r}"
        )

    def canonical_acceleration_diagnostics(self) -> dict[str, object]:
        """Return diagnostics from the most recent canonical accelerated run."""

        return dict(self._canonical_acceleration_diagnostics)

    def _run_canonical_rate_rescaling_at_steps(
        self,
        *,
        key: jax.Array,
        sample_steps: jax.Array,
    ) -> KMCTrajectory:
        step_array = jnp.asarray(sample_steps, dtype=jnp.int32)
        if step_array.ndim != 1:
            raise ValueError("sample_steps must be a one-dimensional array")
        step_list = [_as_int(value) for value in step_array.tolist()]
        if any(step < 0 for step in step_list):
            raise ValueError("sample_steps must be non-negative")
        if step_list != sorted(step_list):
            raise ValueError("sample_steps must be sorted in nondecreasing order")
        if not step_list:
            self._canonical_acceleration_diagnostics = {
                "strategy": "rate_rescaling",
                "support_level": "bounded",
                "implementation": "AcceleratedKMC",
                "requested_events": 0,
                "executed_events": 0,
                "detection_windows": 0,
                "rescaling_updates": 0,
                "max_applied_rescale_factor": 1.0,
                "equilibrated_steps": [],
                "stalled": False,
            }
            return KMCTrajectory(
                times=jnp.zeros((0,), dtype=float),
                coverages=jnp.zeros((0, len(self.coverage_species)), dtype=float),
            )

        cfg = self._rate_rescaling_config or _accel.RateRescalingConfig()
        window = _as_int(cfg.detection_window)
        requested_events = step_list[-1]
        sampled_times: list[float] = []
        sampled_coverages: list[jax.Array] = []
        detection_windows = 0
        rescaling_updates = 0
        max_applied_factor = 1.0
        equilibrated_labels: set[str] = set()
        executed_events = 0
        next_detection = window
        stalled = False

        self._event_base_rates = self._original_base_rates
        self._key = jnp.asarray(key)
        self.time = 0.0
        self.step_number = 0
        self._reset_counters()
        try:
            for target_events in step_list:
                while executed_events < target_events and not stalled:
                    boundary = min(target_events, next_detection)
                    requested_batch = boundary - executed_events
                    executed_batch = self._run_with_counting(requested_batch)
                    executed_events += executed_batch
                    if executed_batch < requested_batch:
                        stalled = True
                        break
                    if executed_events == next_detection:
                        detection_windows += 1
                        equilibrated = _accel.detect_quasi_equilibrated_pairs(
                            self._step_fwd_counts,
                            self._step_rev_counts,
                            n_steps=len(self.mechanism),
                            min_events=cfg.min_events_per_step,
                            threshold=cfg.equilibration_threshold,
                        )
                        if equilibrated:
                            factors = _accel.compute_rescale_factors(
                                self._step_fwd_counts,
                                self._step_rev_counts,
                                equilibrated,
                                max_factor=cfg.max_rescale_factor,
                            )
                            full_factors = dict(factors)
                            for step_idx, factor in tuple(factors.items()):
                                reverse_idx = self._find_reverse_step(step_idx)
                                if reverse_idx is not None:
                                    full_factors[reverse_idx] = factor
                            self._event_base_rates = _accel.apply_rate_rescaling(
                                self._original_base_rates,
                                self._step_slot_ranges,
                                full_factors,
                            )
                            if full_factors:
                                rescaling_updates += 1
                                max_applied_factor = max(
                                    max_applied_factor,
                                    max(full_factors.values()),
                                )
                                equilibrated_labels.update(
                                    self.mechanism[index].label for index in full_factors
                                )
                        else:
                            self._event_base_rates = self._original_base_rates
                        self._reset_counters()
                        next_detection += window
                sampled_times.append(self.time)
                sampled_coverages.append(self._coverage_vector(self._state))
        finally:
            self._event_base_rates = self._original_base_rates

        self._canonical_acceleration_diagnostics = {
            "strategy": "rate_rescaling",
            "support_level": "bounded",
            "implementation": "AcceleratedKMC",
            "requested_events": requested_events,
            "executed_events": executed_events,
            "detection_window": window,
            "min_events_per_step": cfg.min_events_per_step,
            "equilibration_threshold": cfg.equilibration_threshold,
            "max_rescale_factor": cfg.max_rescale_factor,
            "detection_windows": detection_windows,
            "rescaling_updates": rescaling_updates,
            "max_applied_rescale_factor": max_applied_factor,
            "equilibrated_steps": sorted(equilibrated_labels),
            "stalled": stalled,
        }
        return KMCTrajectory(
            times=jnp.asarray(sampled_times, dtype=float),
            coverages=jnp.stack(sampled_coverages, axis=0),
        )

    # ------------------------------------------------------------------
    # Strategy: none
    # ------------------------------------------------------------------

    def _run_accelerated_none(self, *, steps: int) -> KMCTrajectory:
        """Run plain KMC with event counting but no acceleration."""
        time_points: list[float] = [self.time]
        coverage_points: list[list[float]] = [list(self._coverage_vector(self._state).tolist())]
        self._reset_counters()
        self._run_with_counting(steps)
        time_points.append(self.time)
        coverage_points.append(list(self._coverage_vector(self._state).tolist()))
        return KMCTrajectory(
            times=jnp.asarray(time_points, dtype=float),
            coverages=jnp.asarray(coverage_points, dtype=float),
        )

    # ------------------------------------------------------------------
    # Strategy: rate_rescaling (Zacros-style)
    # ------------------------------------------------------------------

    def _run_accelerated_rate_rescaling(self, *, steps: int) -> KMCTrajectory:
        """Run KMC with Zacros-style rate constant rescaling.

        After each detection window the forward/reverse counts are tested.
        Quasi-equilibrated pairs have their forward and reverse rates divided
        by the same factor (preserving K_eq).
        """
        cfg = self._rate_rescaling_config or _accel.RateRescalingConfig()
        window = _as_int(cfg.detection_window)
        time_points: list[float] = [self.time]
        coverage_points: list[list[float]] = [list(self._coverage_vector(self._state).tolist())]
        self._reset_counters()
        # Restore original rates at the start
        self._event_base_rates = self._original_base_rates

        remaining = _as_int(steps)
        while remaining > 0:
            batch = min(window, remaining)
            self._run_with_counting(batch)
            remaining -= batch

            # Detect and rescale
            equilibrated = _accel.detect_quasi_equilibrated_pairs(
                self._step_fwd_counts,
                self._step_rev_counts,
                n_steps=len(self.mechanism),
                min_events=cfg.min_events_per_step,
                threshold=cfg.equilibration_threshold,
            )
            if equilibrated:
                factors = _accel.compute_rescale_factors(
                    self._step_fwd_counts,
                    self._step_rev_counts,
                    equilibrated,
                    max_factor=cfg.max_rescale_factor,
                )
                # Also rescale reverse steps by the same factor
                full_factors: dict[int, float] = dict(factors)
                for step_idx, factor in list(factors.items()):
                    rev = self._find_reverse_step(step_idx)
                    if rev is not None and rev not in full_factors:
                        full_factors[rev] = factor
                self._event_base_rates = _accel.apply_rate_rescaling(
                    self._original_base_rates,
                    self._step_slot_ranges,
                    full_factors,
                )

            time_points.append(self.time)
            coverage_points.append(list(self._coverage_vector(self._state).tolist()))
            self._reset_counters()

        # Restore original rates
        self._event_base_rates = self._original_base_rates

        return KMCTrajectory(
            times=jnp.asarray(time_points, dtype=float),
            coverages=jnp.asarray(coverage_points, dtype=float),
        )
