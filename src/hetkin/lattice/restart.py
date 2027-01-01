#!/usr/bin/env python3
"""
Restart chains for lattice KMC: checkpoints, run budgets, wall-time stops.

Long KMC workloads (equilibration runs, temperature-programmed sweeps) can
exceed wall-clock limits.  This module persists the full KMC pytree state
(lattice occupation, RNG key, simulation time, temperature, step counter)
to a checkpoint file and resumes from it, so a run can be split across
process invocations with exact seed recovery: the RNG key chain continues
deterministically from the checkpoint.

Budget limits (accepted events, simulated time, wall-clock time, schedule
temperature) are checked between driver chunks so a ``wall_time`` stop is
honored within one chunk of the budget.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
import time as _time
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from hetkin.schema.lattice import KMCRestartBudgetDef

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC
    from hetkin.lattice.models import TemperatureSchedule

_CHECKPOINT_SCHEMA_VERSION = 1

_STOP_REASONS = frozenset({"events", "time", "temperature", "wall_time", "stalled"})


@dataclass(frozen=True, slots=True)
class KMCCheckpoint:
    """Persisted KMC pytree state for a restart chain.

    ``state`` is the int32 lattice occupation vector, ``key`` the exact RNG
    key (a uint32 pair) so resuming reproduces the remainder of the event
    sequence bit for bit, ``time`` / ``step_number`` / ``temperature`` the
    simulation progress, and ``seed`` the original construction seed.
    """

    schema_version: int
    lattice_size: int
    species_tokens: tuple[str, ...]
    state: np.ndarray
    key: np.ndarray
    time: float
    step_number: int
    temperature: float
    seed: int


def _checkpoint_from_kmc(kmc: EventDrivenKMC) -> KMCCheckpoint:
    return KMCCheckpoint(
        schema_version=_CHECKPOINT_SCHEMA_VERSION,
        lattice_size=kmc.lattice.size,
        species_tokens=tuple(kmc.surface_species),
        state=np.asarray(kmc._state, dtype=np.int32),
        key=np.asarray(kmc._key, dtype=np.uint32),
        time=float(kmc.time),
        step_number=int(kmc.step_number),
        temperature=float(kmc.temperature),
        seed=int(kmc.random_seed),
    )


def save_checkpoint(kmc: EventDrivenKMC, path: str) -> None:
    """Persist the KMC state to ``path`` (a NumPy ``.npz`` archive)."""
    checkpoint = _checkpoint_from_kmc(kmc)
    # The archive is written through a file object: given a file name,
    # ``np.savez`` appends ``.npz`` unless the name already ends with it,
    # while :func:`load_checkpoint` reads the path exactly as given.
    with open(path, "wb") as handle:
        np.savez(
            handle,
            schema_version=np.asarray(checkpoint.schema_version, dtype=np.int32),
            lattice_size=np.asarray(checkpoint.lattice_size, dtype=np.int32),
            species_tokens=np.asarray(list(checkpoint.species_tokens), dtype=str),
            state=checkpoint.state,
            key=checkpoint.key,
            time=np.asarray(checkpoint.time, dtype=np.float64),
            step_number=np.asarray(checkpoint.step_number, dtype=np.int64),
            temperature=np.asarray(checkpoint.temperature, dtype=np.float64),
            seed=np.asarray(checkpoint.seed, dtype=np.int64),
        )


def load_checkpoint(path: str) -> KMCCheckpoint:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    with np.load(str(path)) as data:
        schema_version = int(data["schema_version"])
        if schema_version != _CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported checkpoint schema version {schema_version} "
                f"(expected {_CHECKPOINT_SCHEMA_VERSION})"
            )
        tokens = [str(token) for token in data["species_tokens"]]
        return KMCCheckpoint(
            schema_version=schema_version,
            lattice_size=int(data["lattice_size"]),
            species_tokens=tuple(tokens),
            state=np.asarray(data["state"], dtype=np.int32),
            key=np.asarray(data["key"], dtype=np.uint32),
            time=float(data["time"]),
            step_number=int(data["step_number"]),
            temperature=float(data["temperature"]),
            seed=int(data["seed"]),
        )


def resume_from_checkpoint(kmc: EventDrivenKMC, checkpoint: KMCCheckpoint) -> None:
    """Restore ``kmc`` from a checkpoint, validating compatibility.

    Raises ``ValueError`` when the KMC instance is not compatible with the
    checkpoint (schema version, lattice size, or surface-species codebook).
    """
    if checkpoint.schema_version != _CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema version {checkpoint.schema_version} does not "
            f"match the runtime version {_CHECKPOINT_SCHEMA_VERSION}"
        )
    if checkpoint.lattice_size != kmc.lattice.size:
        raise ValueError(
            f"checkpoint lattice size {checkpoint.lattice_size} does not "
            f"match the KMC instance size {kmc.lattice.size}"
        )
    if tuple(checkpoint.species_tokens) != tuple(kmc.surface_species):
        raise ValueError(
            f"checkpoint surface-species codebook {checkpoint.species_tokens} "
            f"does not match the KMC instance {tuple(kmc.surface_species)}"
        )
    old_temperature = float(kmc.temperature)
    kmc._state = jnp.asarray(checkpoint.state, dtype=jnp.int32)
    kmc._key = jnp.asarray(checkpoint.key, dtype=jnp.uint32)
    kmc.time = float(checkpoint.time)
    kmc.step_number = int(checkpoint.step_number)
    kmc.temperature = float(checkpoint.temperature)
    if float(checkpoint.temperature) != old_temperature:
        kmc._ramp_pref_classic = None
        kmc._ramp_ea_classic = None
        kmc._ramp_pref_pattern = None
        kmc._ramp_ea_pattern = None
        kmc._ramp_total_rate_jit = None
        kmc._process_count_step_kernel = None
        kmc._kmc_step_jit_cache = None
        kmc._traces_jit_cache = None
        kmc._build_event_slots()


def resume_from_path(kmc: EventDrivenKMC, path: str) -> None:
    """Load ``path`` and restore ``kmc`` from it."""
    resume_from_checkpoint(kmc, load_checkpoint(path))


@dataclass(frozen=True, slots=True)
class KMCRunBudget:
    """Run-control budget for a KMC driver loop (all fields optional).

    ``max_events`` bounds accepted events, ``max_time`` bounds simulated
    time, ``max_wall_time_s`` bounds wall-clock time (checked between
    chunks), and ``max_temperature`` stops a temperature-programmed run
    once the schedule temperature reaches the target.
    """

    max_events: int | None = None
    max_time: float | None = None
    max_wall_time_s: float | None = None
    max_temperature: float | None = None

    def __post_init__(self) -> None:
        if self.max_events is not None:
            if int(self.max_events) < 1:
                raise ValueError("max_events must be >= 1")
            object.__setattr__(self, "max_events", int(self.max_events))
        for name in ("max_time", "max_wall_time_s", "max_temperature"):
            value = getattr(self, name)
            if value is not None and float(value) <= 0.0:
                raise ValueError(f"{name} must be > 0")

    @classmethod
    def from_schema(cls, budget_def: KMCRestartBudgetDef) -> KMCRunBudget:
        """Build a runtime budget from its canonical schema definition."""
        return cls(
            max_events=budget_def.max_events,
            max_time=budget_def.max_time,
            max_wall_time_s=budget_def.max_wall_time_s,
            max_temperature=budget_def.max_temperature,
        )


@dataclass(frozen=True, slots=True)
class BudgetRunResult:
    """Outcome of a budget-driven KMC run.

    ``stop_reason`` is one of ``"events"`` (event budget exhausted),
    ``"time"`` (simulated-time budget exhausted), ``"temperature"``
    (schedule reached the temperature target), ``"wall_time"`` (wall-clock
    budget exhausted; a restart chain resumes from the last checkpoint), or
    ``"stalled"`` (no executable events).
    """

    stop_reason: str
    events_executed: int
    time: float
    temperature: float
    wall_time_s: float


def run_with_budget(
    kmc: EventDrivenKMC,
    *,
    budget: KMCRunBudget | KMCRestartBudgetDef | None = None,
    schedule: TemperatureSchedule | None = None,
    recorder: object | None = None,
    chunk_events: int = 1000,
    wall_clock: Callable[[], float] | None = None,
) -> BudgetRunResult:
    """Run KMC in chunks until a budget limit is hit.

    With ``schedule`` given, each chunk is a temperature-programmed segment
    (``EventDrivenKMC.run_temperature_program``) bounded by the remaining
    simulated-time and temperature targets; otherwise plain fixed-temperature
    chunks are used.  Budget limits are checked between chunks, so the
    wall-time budget is honored within one chunk of the limit.

    Parameters
    ----------
    kmc:
        The KMC instance to advance (its state, time, key, and temperature
        are updated in place).
    budget:
        Optional run budget (``None`` means unlimited).
    schedule:
        Optional temperature program; the ramp mode requires a
        ``max_time`` and/or ``max_temperature`` bound in ``budget``.
    recorder:
        Optional report recorder fed to the driver chunks.
    chunk_events:
        Events per chunk (budget checks happen between chunks).
    wall_clock:
        Callable returning wall-clock seconds (testability hook; defaults
        to ``time.perf_counter``).
    """
    b = (
        KMCRunBudget.from_schema(budget)
        if isinstance(budget, KMCRestartBudgetDef)
        else (budget or KMCRunBudget())
    )
    chunk = max(1, int(chunk_events))
    clock = wall_clock if wall_clock is not None else _time.perf_counter
    wall_start = clock()
    total = 0
    if schedule is not None and b.max_time is None and b.max_temperature is None:
        raise ValueError(
            "temperature-programmed budget runs require max_time and/or "
            "max_temperature to bound the ramp"
        )

    def remaining_wall() -> float | None:
        if b.max_wall_time_s is None:
            return None
        return max(0.0, float(b.max_wall_time_s) - (clock() - wall_start))

    while True:
        elapsed = clock() - wall_start
        if b.max_wall_time_s is not None and elapsed >= float(b.max_wall_time_s):
            return BudgetRunResult("wall_time", total, kmc.time, kmc.temperature, elapsed)
        if b.max_events is not None and int(kmc.step_number) >= int(b.max_events):
            # Absolute (chain-wide) event total: a chain resumed from a
            # checkpoint honors the budget across invocations.
            return BudgetRunResult("events", total, kmc.time, kmc.temperature, elapsed)
        if b.max_time is not None and kmc.time >= float(b.max_time) - 1e-12:
            return BudgetRunResult("time", total, kmc.time, kmc.temperature, elapsed)
        if (
            schedule is not None
            and b.max_temperature is not None
            and schedule.temperature_at(kmc.time) >= float(b.max_temperature) - 1e-9
        ):
            return BudgetRunResult("temperature", total, kmc.time, kmc.temperature, elapsed)

        if schedule is not None:
            remaining_t: float | None = None
            if b.max_time is not None:
                remaining_t = float(b.max_time) - kmc.time
            if b.max_temperature is not None:
                try:
                    target_t = float(schedule.time_at(b.max_temperature)) - kmc.time
                except ValueError:
                    target_t = None
                if target_t is not None:
                    remaining_t = target_t if remaining_t is None else min(remaining_t, target_t)
            if remaining_t is not None and remaining_t <= 0.0:
                # The governing limit was already reached; report it.
                if (
                    b.max_temperature is not None
                    and schedule.temperature_at(kmc.time) >= float(b.max_temperature) - 1e-9
                ):
                    return BudgetRunResult("temperature", total, kmc.time, kmc.temperature, elapsed)
                return BudgetRunResult("time", total, kmc.time, kmc.temperature, elapsed)
            t_end = kmc.time + remaining_t if remaining_t is not None else float("inf")
            chunk_events_limit = chunk
            if b.max_events is not None:
                chunk_events_limit = min(
                    chunk_events_limit, int(b.max_events) - int(kmc.step_number)
                )
            chunk_result = kmc.run_temperature_program(
                schedule=schedule,
                t_end=t_end,
                max_events=chunk_events_limit,
                wall_time_budget_s=remaining_wall(),
                recorder=recorder,
                wall_clock=clock,
            )
            total += chunk_result.events_executed
            if chunk_result.stop_reason == "stalled":
                return BudgetRunResult("stalled", total, kmc.time, kmc.temperature, elapsed)
            if chunk_result.stop_reason == "wall_time":
                return BudgetRunResult("wall_time", total, kmc.time, kmc.temperature, elapsed)
            if chunk_result.stop_reason == "t_end" and chunk_result.events_executed == 0:
                # No event fits inside the remaining window: the time /
                # temperature target is effectively reached (the state cannot
                # change before it).  Report the governing limit.
                if (
                    b.max_temperature is not None
                    and schedule.temperature_at(kmc.time) >= float(b.max_temperature) - 1e-9
                ):
                    return BudgetRunResult("temperature", total, kmc.time, kmc.temperature, elapsed)
                return BudgetRunResult("time", total, kmc.time, kmc.temperature, elapsed)
            # "max_events" and "t_end": loop around; the top-of-loop budget
            # checks report the governing limit (events / time / temperature /
            # wall_time).
            continue

        chunk_events_limit = chunk
        if b.max_events is not None:
            chunk_events_limit = min(chunk_events_limit, int(b.max_events) - int(kmc.step_number))
        if recorder is not None:
            executed = kmc.run_with_reporting(steps=chunk_events_limit, recorder=recorder)
        else:
            executed = kmc.run(steps=chunk_events_limit)
        total += executed
        if executed == 0:
            return BudgetRunResult("stalled", total, kmc.time, kmc.temperature, elapsed)


def run_restartable(
    kmc: EventDrivenKMC,
    *,
    budget: KMCRunBudget | KMCRestartBudgetDef | None,
    checkpoint_path: str,
    schedule: TemperatureSchedule | None = None,
    recorder: object | None = None,
    chunk_events: int = 1000,
    wall_clock: Callable[[], float] | None = None,
) -> BudgetRunResult:
    """Restart-chain driver: resume, run under budget, persist a checkpoint.

    On entry, if ``checkpoint_path`` exists the KMC state is restored from
    it (continuing a previously paused chain with exact seed recovery).
    The run proceeds under ``budget`` and a fresh checkpoint is persisted
    afterwards.  A ``"wall_time"`` stop means the chain is paused: calling
    :func:`run_restartable` again with the same ``checkpoint_path``
    continues from the persisted state until a real budget limit ends the
    chain.

    Parameters
    ----------
    kmc:
        The KMC instance to advance (restored from the checkpoint when one
        exists).
    budget:
        Run budget; at least one limit must be set for the chain to end.
    checkpoint_path:
        Path of the checkpoint file (created/overwritten by this driver).
    schedule:
        Optional temperature program passed to
        :func:`run_with_budget`.
    recorder:
        Optional report recorder passed to :func:`run_with_budget`.
    chunk_events:
        Events per chunk.
    wall_clock:
        Wall-clock callable (testability hook).
    """
    path = str(checkpoint_path)
    if os.path.exists(path):
        resume_from_path(kmc, path)
    result = run_with_budget(
        kmc,
        budget=budget,
        schedule=schedule,
        recorder=recorder,
        chunk_events=chunk_events,
        wall_clock=wall_clock,
    )
    save_checkpoint(kmc, path)
    return result


__all__ = [
    "BudgetRunResult",
    "KMCCheckpoint",
    "KMCRunBudget",
    "load_checkpoint",
    "resume_from_checkpoint",
    "resume_from_path",
    "run_restartable",
    "run_with_budget",
    "save_checkpoint",
]
