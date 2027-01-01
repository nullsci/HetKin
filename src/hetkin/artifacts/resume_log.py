#!/usr/bin/env python3
"""
Standard ASCII sampling-line log artifact with reentrant execution support.

KMC and transient runs produce long sampling sequences; this module defines
one *standard ASCII sampling line format* and a log artifact that can be

- written incrementally (reentrant: lines are appended, never rewritten),
- parsed back deterministically into structured samples,
- lowered back into a canonical :class:`hetkin.schema.InitialState` so a
  run can be resumed from the logged state (executable resume).

Line format
-----------

Header lines start with ``#``::

    # hetkin_resume_log version=1 seed=42

Each sampling line is space-separated ``key=value`` tokens::

    step=1000 time=1.25e-04 CO*=0.25 O*=0.10

``step`` (int) and ``time`` (float, seconds) are required exactly once per
line; every other token is a surface coverage ``species=value``.  Parsing is
strict: malformed lines raise :class:`ResumeLogFormatError` -- this is a
first-party artifact, not a third-party import, so there is no loss-report
taxonomy here.

Execution boundary
------------------

:func:`resume_log_to_initial_state` maps the log state into the canonical
``InitialState`` (mean-field surface coverages), which is the only state
shape the canonical pipeline can resume from; per-site lattice occupancy is
outside this artifact's boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from hetkin.schema import InitialState, MeanfieldStateInit

FORMAT_NAME = "hetkin_resume_log"
FORMAT_VERSION = "1"
_HEADER_PREFIX = "# "
_TOKEN = re.compile(r"^([^=\s]+)=(\S+)$")


class ResumeLogFormatError(ValueError):
    """A resume log line or header violates the standard ASCII format."""


@dataclass(frozen=True, slots=True)
class ResumeLogSample:
    """One parsed sampling line."""

    step: int
    time_s: float
    coverages: dict[str, float]


@dataclass(frozen=True, slots=True)
class ResumeLogEntry:
    """One parsed resume log artifact."""

    step: int
    time_s: float
    random_seed: int
    coverages: dict[str, float]
    samples: tuple[ResumeLogSample, ...] = ()
    format_version: str = FORMAT_VERSION
    metadata: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Line construction / parsing
# ---------------------------------------------------------------------------


def sampling_line(step: int, time_s: float, coverages: dict[str, float]) -> str:
    """Build one standard sampling line from a step/time/coverages triple."""

    tokens = [f"step={int(step)}", f"time={float(time_s):.12g}"]
    for name in sorted(coverages):
        tokens.append(f"{name}={float(coverages[name]):.12g}")
    return " ".join(tokens)


def parse_sampling_line(line: str) -> ResumeLogSample:
    """Parse one sampling line strictly.

    Raises
    ------
    ResumeLogFormatError
        The line is not a valid sampling line (missing step/time, duplicate
        tokens, or non-numeric values).
    """

    text = line.strip()
    if not text or text.startswith("#"):
        raise ResumeLogFormatError(f"not a sampling line: {line!r}")

    step: int | None = None
    time_s: float | None = None
    coverages: dict[str, float] = {}
    for token in text.split():
        match = _TOKEN.match(token)
        if match is None:
            raise ResumeLogFormatError(f"malformed token {token!r} in sampling line {line!r}")
        key, raw_value = match.group(1), match.group(2)
        try:
            if key == "step":
                if step is not None:
                    raise ResumeLogFormatError(f"duplicate step token in {line!r}")
                step = int(raw_value)
                continue
            if key == "time":
                if time_s is not None:
                    raise ResumeLogFormatError(f"duplicate time token in {line!r}")
                time_s = float(raw_value)
                continue
        except ValueError as exc:
            raise ResumeLogFormatError(f"token {token!r} is not numeric: {exc}") from exc
        if key in coverages:
            raise ResumeLogFormatError(f"duplicate coverage token {key!r} in {line!r}")
        try:
            coverages[key] = float(raw_value)
        except ValueError as exc:
            raise ResumeLogFormatError(f"coverage token {token!r} is not numeric: {exc}") from exc

    if step is None:
        raise ResumeLogFormatError(f"sampling line has no step token: {line!r}")
    if time_s is None:
        raise ResumeLogFormatError(f"sampling line has no time token: {line!r}")
    return ResumeLogSample(step=step, time_s=time_s, coverages=coverages)


def header_line(*, random_seed: int) -> str:
    """Build the artifact header line (one per log)."""

    return f"# {FORMAT_NAME} version={FORMAT_VERSION} seed={random_seed}"


# ---------------------------------------------------------------------------
# File-level artifact
# ---------------------------------------------------------------------------


def write_resume_log(
    path: str | Path,
    *,
    step: int,
    time_s: float,
    random_seed: int,
    coverages: dict[str, float],
    append: bool = False,
) -> Path:
    """Write (or append to) one resume log artifact.

    The header is emitted only when the file is created; appending is
    reentrant -- each call adds exactly one sampling line and never rewrites
    existing lines.
    """

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    exists = target.is_file()
    with target.open("a", encoding="utf-8") as fh:
        if not exists or not append:
            fh.write(header_line(random_seed=random_seed) + "\n")
        fh.write(sampling_line(step, time_s, coverages) + "\n")
    return target


def append_sampling_line(
    path: str | Path, *, step: int, time_s: float, coverages: dict[str, float]
) -> Path:
    """Append one sampling line to an existing resume log artifact."""

    return write_resume_log(
        path, step=step, time_s=time_s, random_seed=0, coverages=coverages, append=True
    )


def read_resume_log(path: str | Path) -> ResumeLogEntry:
    """Parse one resume log artifact strictly.

    The last sampling line defines the resume state (``step``, ``time_s``,
    ``coverages``); all lines are retained as ``samples``.
    """

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"resume log not found: {source}")

    random_seed: int | None = None
    version: str = FORMAT_VERSION
    samples: list[ResumeLogSample] = []
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped.lstrip("#").strip()
            if header.startswith(FORMAT_NAME):
                for token in header.split()[1:]:
                    match = _TOKEN.match(token)
                    if match is None:
                        continue
                    if match.group(1) == "seed":
                        try:
                            random_seed = int(match.group(2))
                        except ValueError as exc:
                            raise ResumeLogFormatError(
                                f"invalid seed token {token!r}: {exc}"
                            ) from exc
                    if match.group(1) == "version":
                        version = match.group(2)
            continue
        samples.append(parse_sampling_line(stripped))

    if not samples:
        raise ResumeLogFormatError(f"resume log has no sampling lines: {source}")

    latest = samples[-1]
    return ResumeLogEntry(
        step=latest.step,
        time_s=latest.time_s,
        random_seed=0 if random_seed is None else random_seed,
        coverages=dict(latest.coverages),
        samples=tuple(samples),
        format_version=version,
        metadata={"source_path": str(source)},
    )


# ---------------------------------------------------------------------------
# Executable resume
# ---------------------------------------------------------------------------


def resume_log_to_initial_state(entry: ResumeLogEntry) -> InitialState:
    """Lower one resume log entry into a canonical executable initial state.

    Only the mean-field surface-coverage shape is representable in the
    canonical pipeline; the sampled coverages become the mean-field initial
    state.
    """

    return InitialState(meanfield=MeanfieldStateInit(surface_coverages=dict(entry.coverages)))


__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "ResumeLogEntry",
    "ResumeLogFormatError",
    "ResumeLogSample",
    "append_sampling_line",
    "header_line",
    "parse_sampling_line",
    "read_resume_log",
    "resume_log_to_initial_state",
    "sampling_line",
    "write_resume_log",
]
