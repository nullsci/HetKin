#!/usr/bin/env python3
"""Sweep job materialization into canonical batch-map payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

SweepKind = Literal["descriptor", "parameter", "polarization", "sensitivity", "replica"]

_KIND_TO_MAP: dict[SweepKind, str] = {
    "descriptor": "meanfield_descriptor_batch",
    "parameter": "parameter_sweep_batch",
    "polarization": "electrochem_polarization_batch",
    "sensitivity": "sensitivity_batch",
    "replica": "explicit_case_batch",
}


@dataclass(frozen=True, slots=True)
class SweepJob:
    """High-level sweep description lowered into a batch map."""

    kind: SweepKind
    cases: tuple[dict[str, Any], ...]
    map_version: int = 1


def materialize_batch_map(job: SweepJob) -> dict[str, Any]:
    """Return a normalized batch-map dict for `hetkin batch run` / `hetkin sweep run`."""

    if not job.cases:
        raise ValueError("SweepJob requires at least one case")
    return {
        "map_kind": _KIND_TO_MAP[job.kind],
        "map_version": int(job.map_version),
        "cases": [dict(case) for case in job.cases],
    }


__all__ = ["SweepJob", "SweepKind", "materialize_batch_map"]
