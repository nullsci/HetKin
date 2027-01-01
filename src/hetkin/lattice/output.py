#!/usr/bin/env python3
"""
Multi-scheme report scheduling for lattice KMC (Zacros/kmos-style output).

Provides the ``event`` / ``elemevent`` / ``logtime`` recording schemes with
process and species filtering.  The :class:`KMCEventRecorder` is a
Python-side object driven by a serial KMC run-control loop (for example
``EventDrivenKMC.run_with_reporting`` or
``EventDrivenKMC.run_temperature_program``); it keeps no JAX state and
never participates in a JIT-traced event loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from hetkin.schema.lattice import KMCReportSchemeDef

if TYPE_CHECKING:
    from hetkin.lattice.engine import EventDrivenKMC

_SCHEMES = frozenset({"event", "elemevent", "logtime"})


class _ReportBuffer(TypedDict):
    """Per-scheme accumulation state inside :class:`KMCEventRecorder`."""

    times: list[float]
    coverages: list[np.ndarray]
    events: int
    elem_events: int
    gap: float
    next_sample_time: float


@dataclass(frozen=True, slots=True)
class ReportSpec:
    """One report scheme for a KMC run.

    Parameters
    ----------
    scheme:
        One of ``"event"``, ``"elemevent"``, ``"logtime"``.
    interval:
        Sampling cadence.  For ``"event"`` / ``"elemevent"``: one report
        point every ``interval`` events; for ``"logtime"``: the initial
        inter-sample time gap, which grows geometrically by the same factor
        after every sample (must be > 1).
    process_filter:
        Optional mechanism-step labels whose event counts are reported (and,
        for ``"elemevent"``, whose events advance the elementary-event
        counter).  ``None`` means all processes.
    species_filter:
        Optional coverage species (surface species plus ``"empty"``) to
        report per sample.  ``None`` means all.
    """

    scheme: str = "event"
    interval: float = 1.0
    process_filter: tuple[str, ...] | None = None
    species_filter: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        scheme = str(self.scheme).strip().lower()
        if scheme not in _SCHEMES:
            raise ValueError(
                f"unsupported report scheme {self.scheme!r}; "
                "expected event, elemevent, or logtime"
            )
        interval = float(self.interval)
        if interval <= 0.0:
            raise ValueError("report interval must be > 0")
        if scheme == "logtime" and interval <= 1.0:
            raise ValueError("logtime report interval must be > 1")
        object.__setattr__(self, "scheme", scheme)
        object.__setattr__(self, "interval", interval)
        if self.process_filter is not None:
            object.__setattr__(self, "process_filter", tuple(self.process_filter))
        if self.species_filter is not None:
            object.__setattr__(self, "species_filter", tuple(self.species_filter))

    @classmethod
    def from_schema(cls, scheme_def: KMCReportSchemeDef) -> ReportSpec:
        """Build a runtime spec from its canonical schema definition."""
        return cls(
            scheme=scheme_def.scheme,
            interval=scheme_def.interval,
            process_filter=scheme_def.process_filter,
            species_filter=scheme_def.species_filter,
        )


@dataclass(frozen=True, slots=True)
class ReportedTrajectory:
    """Report output for one scheme of a KMC run."""

    times: np.ndarray
    coverages: np.ndarray
    species: tuple[str, ...]
    event_counts: dict[str, int]
    total_events: int


def process_label_table(kmc: EventDrivenKMC) -> list[str]:
    """Map every event-slot index to its mechanism-step label.

    Mirrors the slot enumeration of ``EventDrivenKMC._build_event_slots``:
    classic (1-site and 2-site) slots first in mechanism order, then
    pattern-event (3+ site) slots in mechanism order.  The length equals the
    total number of event slots of the KMC instance.
    """
    from hetkin.lattice.pattern_matching import enumerate_pattern_instances

    classic: list[str] = []
    pattern: list[str] = []
    for step in kmc.mechanism:
        pattern_obj = getattr(step, "reaction_pattern", None)
        if pattern_obj is not None and getattr(pattern_obj, "arity", 0) > 2:
            instances = enumerate_pattern_instances(kmc.lattice, pattern_obj)
            pattern.extend([step.label] * len(list(instances)))
            continue
        order = len(step.surface_reactants)
        if order == 1:
            count = kmc.lattice.size
        elif order == 2:
            count = sum(len(kmc.lattice.get_neighbors(site)) for site in range(kmc.lattice.size))
        else:  # pragma: no cover - rejected at slot build time
            count = 0
        classic.extend([step.label] * count)
    return classic + pattern


class KMCEventRecorder:
    """Python-side report recorder driven by a serial KMC run-control loop.

    Records report points according to one or more :class:`ReportSpec`
    schemes.  The driver loop must call :meth:`begin` once before the first
    event and :meth:`record_event` after every executed event.  :meth:`begin`
    is idempotent so a run split across several driver chunks (for example a
    restart chain) records a single initial point.

    Scheme semantics (as implemented here):

    - ``"event"``: a report point is appended every ``interval`` KMC events
      (all accepted steps count toward the interval, including events of
      processes outside ``process_filter``);
    - ``"elemevent"``: a report point is appended every ``interval``
      elementary events of the filtered processes (when ``process_filter``
      is ``None`` every event is an elementary event, so the scheme
      coincides with ``"event"``);
    - ``"logtime"``: report points at times whose inter-sample gaps grow
      geometrically: the first gap is ``interval`` simulation-time units and
      every subsequent gap is the previous one multiplied by ``interval``.
    """

    def __init__(
        self,
        specs: Sequence[ReportSpec | KMCReportSchemeDef],
        *,
        surface_species: Sequence[str],
        lattice_size: int,
    ) -> None:
        if not specs:
            raise ValueError("at least one report spec is required")
        self._specs: tuple[ReportSpec, ...] = tuple(
            spec if isinstance(spec, ReportSpec) else ReportSpec.from_schema(spec) for spec in specs
        )
        self._surface_species = tuple(surface_species)
        self._lattice_size = int(lattice_size)
        self._species_columns: tuple[str, ...] = self._surface_species + ("empty",)
        self._has_begun = False
        self._total_events = 0
        self._event_counts: dict[str, int] = {}
        self._buffers: list[_ReportBuffer] = []
        for spec in self._specs:
            self._buffers.append(
                {
                    "times": [],
                    "coverages": [],
                    "events": 0,
                    "elem_events": 0,
                    "gap": float(spec.interval),
                    "next_sample_time": float("inf"),
                }
            )

    @classmethod
    def from_schema(
        cls,
        kmc: EventDrivenKMC,
        schemes: Sequence[KMCReportSchemeDef],
    ) -> KMCEventRecorder:
        """Build a recorder for a KMC instance from canonical scheme defs."""
        return cls(
            schemes,
            surface_species=kmc.surface_species,
            lattice_size=kmc.lattice.size,
        )

    # ------------------------------------------------------------------
    # Driver-facing API
    # ------------------------------------------------------------------

    @property
    def has_begun(self) -> bool:
        return self._has_begun

    @property
    def total_events(self) -> int:
        return self._total_events

    def begin(
        self,
        *,
        time: float,
        state: Any,
        temperature: float | None = None,
    ) -> None:
        """Record the initial report point (idempotent)."""
        del temperature  # reserved for future report columns
        if self._has_begun:
            return
        self._has_begun = True
        coverage = self._coverage_vector(state)
        for buffer in self._buffers:
            buffer["times"].append(float(time))
            buffer["coverages"].append(coverage)
            if buffer["next_sample_time"] == float("inf"):
                buffer["next_sample_time"] = float(time) + float(buffer["gap"])

    def record_event(
        self,
        *,
        time: float,
        state: Any,
        event_label: str,
        temperature: float | None = None,
    ) -> None:
        """Record one executed KMC event; appends report points as needed."""
        del temperature
        if not self._has_begun:
            self.begin(time=time, state=state)
        self._total_events += 1
        self._event_counts[event_label] = self._event_counts.get(event_label, 0) + 1
        coverage = self._coverage_vector(state)
        for spec, buffer in zip(self._specs, self._buffers, strict=True):
            if spec.scheme == "logtime":
                if float(time) >= float(buffer["next_sample_time"]):
                    buffer["times"].append(float(time))
                    buffer["coverages"].append(coverage)
                    buffer["gap"] = float(buffer["gap"]) * spec.interval
                    buffer["next_sample_time"] = float(time) + float(buffer["gap"])
                continue
            if spec.scheme == "event":
                buffer["events"] = int(buffer["events"]) + 1
                if int(buffer["events"]) % int(spec.interval) != 0:
                    continue
            else:  # "elemevent"
                if spec.process_filter is not None and event_label not in spec.process_filter:
                    continue
                buffer["elem_events"] = int(buffer["elem_events"]) + 1
                if int(buffer["elem_events"]) % int(spec.interval) != 0:
                    continue
            buffer["times"].append(float(time))
            buffer["coverages"].append(coverage)

    def result(self) -> list[ReportedTrajectory]:
        """Return one :class:`ReportedTrajectory` per report spec."""
        results: list[ReportedTrajectory] = []
        for spec, buffer in zip(self._specs, self._buffers, strict=True):
            times = np.asarray(buffer["times"], dtype=np.float64)
            coverages = np.stack(buffer["coverages"], axis=0)
            columns = self._species_columns
            if spec.species_filter is not None:
                unknown = set(spec.species_filter) - set(self._species_columns)
                if unknown:
                    raise ValueError(
                        f"unknown report species {sorted(unknown)}; "
                        f"known: {list(self._species_columns)}"
                    )
                indices = [self._species_columns.index(name) for name in spec.species_filter]
                coverages = coverages[:, indices]
                columns = tuple(spec.species_filter)
            if spec.process_filter is None:
                counts = dict(self._event_counts)
            else:
                counts = {
                    label: count
                    for label, count in self._event_counts.items()
                    if label in spec.process_filter
                }
            results.append(
                ReportedTrajectory(
                    times=times,
                    coverages=coverages,
                    species=columns,
                    event_counts=counts,
                    total_events=self._total_events,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _coverage_vector(self, state: Any) -> np.ndarray:
        counts = np.bincount(
            np.asarray(state, dtype=np.int64),
            minlength=len(self._species_columns),
        )
        # Species codes are 0 = site token (vacant) followed by 1..n = the
        # surface species in mechanism order, while the report columns are the
        # surface species followed by "empty"; rotate the vacant count to the
        # last column so the coverage rows align with the column labels.
        rotated = np.concatenate([counts[1:], counts[:1]])
        return rotated.astype(np.float64) / self._lattice_size


__all__ = [
    "KMCEventRecorder",
    "ReportSpec",
    "ReportedTrajectory",
    "process_label_table",
]
