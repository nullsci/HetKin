#!/usr/bin/env python3
"""Site-resolved traces and HDF5/JSONL event history for lattice KMC.

**Experimental** measurement support (Zacros/MonteCoffee-style event logs).
This module records KMC event histories *without* modifying the event loop and
routes fallible scalar, JSON, and file operations through explicit checked helpers:
the recording loop is a serial Python loop (KMC event loops stay serial by
design) whose per-event step is ``jax.jit``-ed as a pure function.

Main entry points:

- :func:`run_with_history` — run a KMC instance event-by-event and return an
  :class:`EventHistory` (also advances the KMC object).
- :func:`record_site_trace` — occupancy trace per lattice site.
- :func:`write_event_history` / :func:`read_event_history` — HDF5
  persistence with an automatic JSONL fallback when ``h5py`` is unavailable.
- :func:`build_step_slot_ranges` — maps event-slot indices back to mechanism
  steps (used by per-process statistics).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from hetkin.core._cache import BoundedIdentityCache, identity_token

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC

_EPS = 1.0e-12


def _load_h5py() -> Any:
    try:  # pragma: no cover - exercised implicitly through the public API
        return import_module("h5py")
    except ImportError:  # pragma: no cover - environment fallback
        return None


h5py: Any = _load_h5py()

_H5PY_AVAILABLE = h5py is not None

_FORMAT_NAME = "hetkin-event-history"
_FORMAT_VERSION = 1


def _to_int(value: Any) -> int:
    """Apply Python's integer conversion while making failure propagation explicit."""
    try:
        return cast(int, int(value))
    except (TypeError, ValueError, OverflowError):
        raise


def _to_float(value: Any) -> float:
    """Apply Python's float conversion while making failure propagation explicit."""
    try:
        return cast(float, float(value))
    except (TypeError, ValueError, OverflowError):
        raise


def _open_text(path: str, mode: str = "r") -> TextIO:
    """Open a UTF-8 text file while preserving the built-in I/O exceptions."""
    try:
        return cast(TextIO, open(path, mode, encoding="utf-8"))
    except OSError:
        raise


def _load_json_object(line: str) -> Any:
    """Decode one JSON value while preserving ``json.loads`` exceptions."""
    try:
        return json.loads(line)
    except (json.JSONDecodeError, TypeError, RecursionError):
        raise


__all__ = [
    "EventHistory",
    "SiteResolvedTrace",
    "build_step_slot_ranges",
    "read_event_history",
    "record_step_function",
    "record_site_trace",
    "run_with_history",
    "slot_to_step_indices",
    "write_event_history",
    "write_event_history_hdf5",
    "write_event_history_jsonl",
]


@dataclass(frozen=True, slots=True)
class SiteResolvedTrace:
    """Per-site occupancy trace of a KMC run.

    Attributes
    ----------
    times:
        1-D array of snapshot times (s), starting with the pre-run time.
    site_codes:
        2-D int32 array of shape ``(n_snapshots, n_sites)``; each entry is a
        species code (``0`` = empty site token, ``>= 1`` = surface species).
    species_labels:
        Code-to-label mapping in code order, i.e.
        ``(site_token, *surface_species)``.
    """

    times: np.ndarray
    site_codes: np.ndarray
    species_labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EventHistory:
    """Event-by-event record of a KMC run.

    Attributes
    ----------
    times:
        1-D float64 array of absolute simulation times of each event.
    step_indices:
        1-D int32 array indexing into ``kmc.mechanism`` for each event.
    step_labels:
        Tuple of mechanism step labels in mechanism order.
    sites:
        2-D int32 array of shape ``(n_events, max_arity)`` with the sites
        touched by each event, padded with ``-1``.
    event_indices:
        1-D int32 array of the raw event-slot index of each event.
    step_rates:
        Optional 2-D float64 array ``(n_events, n_steps)``: the total rate of
        each mechanism step at the *post-event* state (piecewise-constant
        segments, used by :func:`~hetkin.lattice.steady_state.dual_tof_estimate`).
    start_time:
        Simulation time at the beginning of the recording window.
    """

    times: np.ndarray
    step_indices: np.ndarray
    step_labels: tuple[str, ...]
    sites: np.ndarray
    event_indices: np.ndarray
    step_rates: np.ndarray | None = None
    start_time: float = 0.0

    @property
    def n_events(self) -> int:
        return _to_int(self.times.shape[0])

    @property
    def end_time(self) -> float:
        """Time of the last recorded event (``start_time`` if no events)."""
        return _to_float(self.times[-1]) if self.n_events else _to_float(self.start_time)

    @property
    def duration(self) -> float:
        """Span of the recorded window (first to last event time)."""
        if self.n_events < 2:
            return 0.0
        return _to_float(self.times[-1] - self.times[0])


def build_step_slot_ranges(kmc: EventDrivenKMC) -> tuple[dict[int, tuple[int, int]], int]:
    """Return the exact mechanism-step ranges in the runtime event-slot table.

    ``EventDrivenKMC`` stores classic slots first and 3+ site pattern slots
    second.  The ranges are captured while that table is built, avoiding a
    second graph enumeration and preserving zero-instance pattern steps.
    Dictionary insertion order follows physical slot order; callers that
    produce per-mechanism vectors must index the mapping by step number.
    """
    ranges = dict(kmc._runtime_step_slot_ranges)
    total_slots = _to_int(kmc._event_step_indices.shape[0])
    return ranges, total_slots


def slot_to_step_indices(kmc: EventDrivenKMC, event_indices: Any) -> np.ndarray:
    """Translate raw event-slot indices to mechanism step indices."""
    idx_arr = np.asarray(event_indices, dtype=np.int64)
    if idx_arr.size == 0:
        return np.zeros(0, dtype=np.int32)
    slot_steps = np.asarray(kmc._event_step_indices, dtype=np.int32)
    if slot_steps.size == 0:
        return np.zeros(idx_arr.shape, dtype=np.int32)
    # Retain the historical clipping behavior for out-of-range diagnostic
    # indices while making the in-range mapping a direct lookup from the
    # authoritative runtime slot table.
    return slot_steps[np.clip(idx_arr, 0, slot_steps.size - 1)]


def _kmc_jit_cache(kmc: EventDrivenKMC, slot: str, factory: Callable[[], Any]) -> Any:
    """Per-instance cache of jitted callables whose graph bakes in the current
    ``kmc.temperature`` (``_event_rates`` reads it as a Python float).

    Keyed by ``(slot, temperature, hook id)`` so a temperature change triggers
    exactly one recompile.  Attached to the instance (a self-cycle the GC
    collects); a module-level weak-key cache would leak because the jitted
    closure holds a strong reference back to the KMC.
    """
    cache = getattr(kmc, "_traces_jit_cache", None)
    if not isinstance(cache, BoundedIdentityCache):
        cache = kmc._traces_jit_cache = BoundedIdentityCache(maxsize=32)
    hook = kmc._activation_energy_hook
    key = (slot, _to_float(kmc.temperature), identity_token(hook))
    fn = cache.get(key)
    if fn is None:
        fn = factory()
        cache.set(key, fn, tracked_objects=(hook,))
    return fn


def record_step_function(kmc: EventDrivenKMC) -> Any:
    """Build the jitted per-event sampling function for the recording loop.

    Mirrors ``EventDrivenKMC._kmc_step`` (identical RNG split order and
    waiting-time formula) but additionally returns the selected event-slot
    index.  The KMC event loop remains serial: only this pure per-step
    function is jitted.
    """

    def record_step(state: jax.Array, time: jax.Array, key: jax.Array) -> Any:
        rates = kmc._event_rates(state)
        total_rate = jnp.sum(rates)
        choice_key, wait_key, next_key = jax.random.split(key, 3)

        def advance(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            threshold = jax.random.uniform(choice_key, dtype=float) * total_rate
            cumulative = jnp.cumsum(rates)
            event_index = jnp.clip(
                jnp.searchsorted(cumulative, threshold, side="right"),
                0,
                cumulative.shape[0] - 1,
            ).astype(jnp.int32)
            next_state = kmc._apply_event(state, event_index)
            wait = (
                -jnp.log(jnp.maximum(jax.random.uniform(wait_key, dtype=float), _EPS)) / total_rate
            )
            return next_state, time + wait, next_key, event_index, jnp.asarray(True)

        def stalled(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            return state, time, next_key, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False)

        return jax.lax.cond(total_rate > 0.0, advance, stalled, operand=None)

    return _kmc_jit_cache(kmc, "record_step", lambda: jax.jit(record_step))


def run_with_history(
    kmc: EventDrivenKMC,
    *,
    steps: int,
    key: Any = None,
    record_step_rates: bool = True,
    start_time: float | None = None,
) -> EventHistory:
    """Run the KMC event-by-event and record an :class:`EventHistory`.

    The KMC object is advanced in place (state, time, key and step number).
    The recording loop is a serial Python loop; each individual event is a
    jitted pure function.  ``record_step_rates`` doubles the per-event cost
    but stores the per-step total rates at each post-event state, which are
    needed for the integrated-rate TOF estimator
    (:func:`~hetkin.lattice.steady_state.dual_tof_estimate`).

    Parameters
    ----------
    kmc:
        An :class:`~hetkin.lattice.engine.EventDrivenKMC` instance.
    steps:
        Maximum number of events to execute (fewer if the system stalls).
    key:
        Optional RNG key overriding ``kmc._key``.
    record_step_rates:
        Record the per-step total rate vector after every event.
    start_time:
        Time at the beginning of the recording window (default: current
        ``kmc.time``).
    """
    steps = _to_int(steps)
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")

    record_step = record_step_function(kmc)
    rates_fn = _kmc_jit_cache(kmc, "rates", lambda: jax.jit(lambda state: kmc._event_rates(state)))
    slot_ranges, _total = build_step_slot_ranges(kmc)

    window_start = kmc.time if start_time is None else _to_float(start_time)
    state = kmc._state
    time = jnp.asarray(window_start, dtype=float)
    current_key = kmc._key if key is None else key

    times_py: list[float] = []
    event_idx_py: list[int] = []
    step_rates_py: list[np.ndarray] = []

    for _ in range(steps):
        state, time, current_key, event_index, active = record_step(state, time, current_key)
        if not bool(active):
            break
        times_py.append(_to_float(time))
        event_idx_py.append(_to_int(event_index))
        if record_step_rates:
            rates_np = np.asarray(rates_fn(state), dtype=np.float64)
            step_rates_py.append(
                np.asarray(
                    [
                        _to_float(
                            rates_np[slot_ranges[step_index][0] : slot_ranges[step_index][1]].sum()
                        )
                        for step_index in range(len(kmc.mechanism))
                    ],
                    dtype=np.float64,
                )
            )

    n_events = len(event_idx_py)
    kmc._state = state
    kmc.time = _to_float(time)
    kmc._key = current_key
    kmc.step_number += n_events

    times_arr = np.asarray(times_py, dtype=np.float64)
    event_idx_arr = np.asarray(event_idx_py, dtype=np.int32)
    step_indices = slot_to_step_indices(kmc, event_idx_arr)
    step_labels = tuple(step.label for step in kmc.mechanism)

    sites = _sites_for_events(kmc, event_idx_py)

    step_rates_arr: np.ndarray | None = None
    if record_step_rates and step_rates_py:
        step_rates_arr = np.stack(step_rates_py, axis=0)

    return EventHistory(
        times=times_arr,
        step_indices=step_indices,
        step_labels=step_labels,
        sites=sites,
        event_indices=event_idx_arr,
        step_rates=step_rates_arr,
        start_time=window_start,
    )


def _sites_for_events(kmc: EventDrivenKMC, event_idx_py: list[int]) -> np.ndarray:
    """Build the per-event site rows (classic rows then pattern rows)."""
    n_events = len(event_idx_py)
    if n_events == 0:
        return np.zeros((0, max(2, _to_int(kmc._max_pattern_size))), dtype=np.int32)
    n_classic = _to_int(kmc._event_site_a.shape[0])
    site_a_np = np.asarray(kmc._event_site_a, dtype=np.int32)
    site_b_np = np.asarray(kmc._event_site_b, dtype=np.int32)
    pattern_sites = (
        np.asarray(kmc._pattern_event_sites, dtype=np.int32) if kmc._has_pattern_events else None
    )
    max_arity = max(2, _to_int(pattern_sites.shape[1])) if pattern_sites is not None else 2
    rows = np.full((n_events, max_arity), -1, dtype=np.int32)
    for k, idx in enumerate(event_idx_py):
        if idx < n_classic:
            rows[k, 0] = site_a_np[idx]
            rows[k, 1] = site_b_np[idx]
        elif pattern_sites is not None:
            row = pattern_sites[idx - n_classic]
            rows[k, : len(row)] = row
    return rows


def record_site_trace(
    kmc: EventDrivenKMC,
    *,
    steps: int,
    sample_every: int = 1,
    key: Any = None,
) -> SiteResolvedTrace:
    """Record a per-site occupancy trace during a KMC run.

    Executes ``steps`` events in chunks of ``sample_every`` and snapshots the
    lattice state after each chunk (plus the pre-run state).  The KMC object
    is advanced in place.  When ``key`` is given it seeds the run (replacing
    ``kmc._key``), mirroring :func:`run_with_snapshots` and
    :func:`run_with_history`.

    Returns
    -------
    SiteResolvedTrace with ``site_codes`` of shape ``(n_snapshots, n_sites)``.
    """
    steps = _to_int(steps)
    sample_every = _to_int(sample_every)
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if sample_every < 1:
        raise ValueError(f"sample_every must be >= 1, got {sample_every}")
    if key is not None:
        kmc._key = jnp.asarray(key)

    labels = (kmc.site_token, *kmc.surface_species)
    times_py = [kmc.time]
    codes_py = [np.asarray(kmc._state, dtype=np.int32).copy()]

    remaining = steps
    while remaining > 0:
        chunk = min(sample_every, remaining)
        executed = kmc.run(steps=chunk)
        if executed == 0:
            break
        remaining -= executed
        times_py.append(kmc.time)
        codes_py.append(np.asarray(kmc._state, dtype=np.int32).copy())

    return SiteResolvedTrace(
        times=np.asarray(times_py, dtype=np.float64),
        site_codes=np.stack(codes_py, axis=0),
        species_labels=labels,
    )


# ---------------------------------------------------------------------------
# Persistence: HDF5 (preferred) with JSONL fallback
# ---------------------------------------------------------------------------


def write_event_history(path: str | Path, history: EventHistory) -> str:
    """Write an event history to ``path`` (HDF5, or JSONL when unavailable).

    If the path ends with ``.jsonl`` the JSONL format is written regardless
    of ``h5py`` availability; otherwise HDF5 is used when ``h5py`` is
    importable and JSONL otherwise.  Returns the path actually written.
    """
    path_str = str(path)
    if path_str.endswith(".jsonl"):
        return write_event_history_jsonl(path_str, history)
    if _H5PY_AVAILABLE:
        return write_event_history_hdf5(path_str, history)
    warnings.warn(
        "h5py not available; falling back to JSONL event history format",
        RuntimeWarning,
        stacklevel=2,
    )
    return write_event_history_jsonl(path_str + ".jsonl", history)


def read_event_history(path: str | Path) -> EventHistory:
    """Read an event history written by :func:`write_event_history`.

    Format is auto-detected: ``.jsonl`` suffix forces JSONL; otherwise HDF5
    is attempted (when ``h5py`` is importable) and JSONL is used as fallback.
    """
    path_str = str(path)
    if path_str.endswith(".jsonl"):
        return read_event_history_jsonl(path_str)
    if _H5PY_AVAILABLE:
        try:
            return read_event_history_hdf5(path_str)
        except (OSError, ValueError, KeyError, TypeError):
            return read_event_history_jsonl(path_str)
    return read_event_history_jsonl(path_str)


def write_event_history_hdf5(path: str | Path, history: EventHistory) -> str:
    """Write the history to an HDF5 file (requires ``h5py``)."""
    if not _H5PY_AVAILABLE:  # pragma: no cover - guarded by import
        raise ImportError("h5py is required for HDF5 event history output")
    path_str = str(path)
    h5py_module = cast(Any, h5py)
    with h5py_module.File(path_str, "w") as handle:
        handle.attrs["format"] = _FORMAT_NAME
        handle.attrs["version"] = _FORMAT_VERSION
        handle.attrs["producer"] = "hetkin.lattice.traces"
        handle.attrs["start_time"] = _to_float(history.start_time)
        handle.create_dataset("times", data=history.times)
        handle.create_dataset("step_indices", data=history.step_indices)
        handle.create_dataset("event_indices", data=history.event_indices)
        handle.create_dataset("sites", data=history.sites)
        handle.create_dataset(
            "step_labels",
            data=np.asarray(history.step_labels, dtype=h5py_module.string_dtype()),
        )
        if history.step_rates is not None:
            handle.create_dataset("step_rates", data=history.step_rates)
    return path_str


def read_event_history_hdf5(path: str | Path) -> EventHistory:
    """Read an event history from an HDF5 file written by
    :func:`write_event_history_hdf5`."""
    if not _H5PY_AVAILABLE:  # pragma: no cover - guarded by import
        raise ImportError("h5py is required for HDF5 event history input")
    path_str = str(path)
    h5py_module = cast(Any, h5py)
    with h5py_module.File(path_str, "r") as handle:
        if handle.attrs.get("format", "") != _FORMAT_NAME:
            raise ValueError(f"{path_str!r} is not a hetkin event-history file")
        labels = [
            label.decode("utf-8") if isinstance(label, bytes) else str(label)
            for label in handle["step_labels"][:]
        ]
        step_rates: np.ndarray | None = None
        if "step_rates" in handle:
            step_rates = np.asarray(handle["step_rates"][:], dtype=np.float64)
        return EventHistory(
            times=np.asarray(handle["times"][:], dtype=np.float64),
            step_indices=np.asarray(handle["step_indices"][:], dtype=np.int32),
            step_labels=tuple(labels),
            sites=np.asarray(handle["sites"][:], dtype=np.int32),
            event_indices=np.asarray(handle["event_indices"][:], dtype=np.int32),
            step_rates=step_rates,
            start_time=_to_float(handle.attrs.get("start_time", 0.0)),
        )


def write_event_history_jsonl(path: str | Path, history: EventHistory) -> str:
    """Write the history as JSONL (one JSON object per event).

    The first line is a header object with the format marker, step labels
    and start time; every following line is one event.  No third-party
    dependencies are required.
    """
    path_str = str(path)
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    with _open_text(path_str, "w") as handle:
        header = {
            "format": _FORMAT_NAME,
            "version": _FORMAT_VERSION,
            "producer": "hetkin.lattice.traces",
            "start_time": _to_float(history.start_time),
            "step_labels": list(history.step_labels),
        }
        handle.write(json.dumps(header) + "\n")
        has_rates = history.step_rates is not None
        for k in range(history.n_events):
            record: dict[str, Any] = {
                "t": _to_float(history.times[k]),
                "step": _to_int(history.step_indices[k]),
                "event": _to_int(history.event_indices[k]),
                "sites": [_to_int(s) for s in history.sites[k]],
            }
            if has_rates and history.step_rates is not None:
                record["rates"] = [_to_float(v) for v in history.step_rates[k]]
            handle.write(json.dumps(record) + "\n")
    return path_str


def read_event_history_jsonl(path: str | Path) -> EventHistory:
    """Read an event history from a JSONL file written by
    :func:`write_event_history_jsonl`."""
    path_str = str(path)
    times: list[float] = []
    step_indices: list[int] = []
    event_indices: list[int] = []
    sites_rows: list[list[int]] = []
    rate_rows: list[list[float]] = []
    start_time = 0.0
    step_labels: tuple[str, ...] = ()
    with _open_text(path_str) as handle:
        first = True
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = _load_json_object(line)
            if first:
                if record.get("format") != _FORMAT_NAME:
                    raise ValueError(f"{path_str!r} is not a hetkin event-history file")
                start_time = _to_float(record.get("start_time", 0.0))
                step_labels = tuple(str(label) for label in record.get("step_labels", []))
                first = False
                continue
            times.append(_to_float(record["t"]))
            step_indices.append(_to_int(record["step"]))
            event_indices.append(_to_int(record["event"]))
            sites_rows.append([_to_int(s) for s in record["sites"]])
            if "rates" in record:
                rate_rows.append([_to_float(v) for v in record["rates"]])
    if first:
        raise ValueError(f"{path_str!r} contains no event-history header")
    max_arity = max((len(row) for row in sites_rows), default=2)
    sites = np.full((len(sites_rows), max_arity), -1, dtype=np.int32)
    for k, row in enumerate(sites_rows):
        sites[k, : len(row)] = row
    step_rates: np.ndarray | None = None
    if rate_rows:
        step_rates = np.asarray(rate_rows, dtype=np.float64)
    return EventHistory(
        times=np.asarray(times, dtype=np.float64),
        step_indices=np.asarray(step_indices, dtype=np.int32),
        step_labels=step_labels,
        sites=sites,
        event_indices=np.asarray(event_indices, dtype=np.int32),
        step_rates=step_rates,
        start_time=start_time,
    )
