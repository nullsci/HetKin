#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Reference-manifest contracts for bounded upstream generation artifacts.

These helpers record bounded provenance for external reference generation runs.
They do not promise upstream parity, hidden solver execution, or numeric
equivalence. The manifest exists to make the presence or absence of upstream
artifacts explicit and machine-readable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

REFERENCE_MANIFEST_NAME = "manifest.json"
REFERENCE_MANIFEST_VERSION = 1
BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING = "upstream_numeric_reference_missing"
BLOCKED_UPSTREAM_BUILD_FAILED = "upstream_build_failed"
BLOCKED_NUMERIC_VALIDATION_FAILED = "numeric_validation_failed"
ALLOWED_STATUSES = frozenset({"succeeded", "failed", "blocked"})
ALLOWED_BLOCKERS = frozenset(
    {
        BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING,
        BLOCKED_UPSTREAM_BUILD_FAILED,
        BLOCKED_NUMERIC_VALIDATION_FAILED,
    }
)
# Blockers that may accompany status="failed": the upstream build failed, or the
# reference ran but its registered numeric gates failed.
_FAILED_BLOCKERS = frozenset({BLOCKED_UPSTREAM_BUILD_FAILED, BLOCKED_NUMERIC_VALIDATION_FAILED})


@dataclass(frozen=True, slots=True)
class ReferenceManifestEntry:
    """One bounded reference-generation record for an upstream case."""

    case_name: str
    source_xml: str
    upstream_command: tuple[str, ...] = ()
    status: str = "blocked"
    blocker: str | None = None
    runtime_output_paths: tuple[str, ...] = ()
    artifact_uri: str | None = None
    status_reason: str = ""
    metric: str | None = None
    threshold: str | None = None
    observed: str | None = None
    seed: int | None = None
    max_events: int | None = None
    sampling_interval: int | None = None
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        case_name = str(self.case_name).strip()
        if not case_name:
            raise ValueError("ReferenceManifestEntry.case_name must be non-empty")
        source_xml = str(self.source_xml).strip()
        if not source_xml:
            raise ValueError("ReferenceManifestEntry.source_xml must be non-empty")
        if self.status not in ALLOWED_STATUSES:
            raise ValueError(
                f"ReferenceManifestEntry.status must be one of {sorted(ALLOWED_STATUSES)}"
            )
        if self.blocker is not None and self.blocker not in ALLOWED_BLOCKERS:
            raise ValueError(
                f"ReferenceManifestEntry.blocker must be one of {sorted(ALLOWED_BLOCKERS)}"
            )
        if self.status == "blocked" and self.blocker is None:
            raise ValueError("ReferenceManifestEntry.blocker is required when status='blocked'")
        if self.status == "failed" and self.blocker not in _FAILED_BLOCKERS:
            raise ValueError(
                "ReferenceManifestEntry.status='failed' requires "
                "blocker='upstream_build_failed' or 'numeric_validation_failed'"
            )
        if self.status == "succeeded" and self.blocker is not None:
            raise ValueError("ReferenceManifestEntry.blocker must be None when status='succeeded'")
        object.__setattr__(self, "case_name", case_name)
        object.__setattr__(self, "source_xml", source_xml)
        object.__setattr__(
            self,
            "upstream_command",
            tuple(str(part) for part in self.upstream_command if str(part).strip()),
        )
        object.__setattr__(
            self,
            "runtime_output_paths",
            tuple(str(path) for path in self.runtime_output_paths if str(path).strip()),
        )
        artifact_uri = None if self.artifact_uri is None else str(self.artifact_uri).strip()
        if not artifact_uri and self.runtime_output_paths:
            artifact_uri = self.runtime_output_paths[0]
        object.__setattr__(self, "artifact_uri", artifact_uri or None)
        metric = None if self.metric is None else str(self.metric).strip()
        threshold = None if self.threshold is None else str(self.threshold).strip()
        observed = None if self.observed is None else str(self.observed).strip()
        if any(value for value in (metric, threshold, observed)) and not all(
            value for value in (metric, threshold, observed)
        ):
            raise ValueError(
                "ReferenceManifestEntry metric, threshold, and observed must be provided together"
            )
        object.__setattr__(self, "metric", metric or None)
        object.__setattr__(self, "threshold", threshold or None)
        object.__setattr__(self, "observed", observed or None)
        status_reason = str(self.status_reason).strip()
        if not status_reason:
            status_reason = _default_status_reason(
                status=self.status,
                blocker=self.blocker,
                artifact_uri=self.artifact_uri,
            )
        object.__setattr__(self, "status_reason", status_reason)
        object.__setattr__(
            self,
            "environment",
            {str(key): str(value) for key, value in self.environment.items()},
        )
        for field_name in ("seed", "max_events", "sampling_interval"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, int(value))

    def to_payload(self) -> dict[str, Any]:
        """Return a stable JSON-serializable payload."""

        payload = asdict(self)
        payload["upstream_command"] = list(self.upstream_command)
        payload["runtime_output_paths"] = list(self.runtime_output_paths)
        return payload


def infer_reference_status(
    *,
    runtime_output_paths: tuple[str, ...] | list[str] = (),
    build_failed: bool = False,
) -> tuple[str, str | None]:
    """Infer bounded manifest status from artifact presence/build state."""

    normalized_paths = tuple(
        str(path).strip() for path in runtime_output_paths if str(path).strip()
    )
    if build_failed:
        return "blocked", BLOCKED_UPSTREAM_BUILD_FAILED
    if normalized_paths:
        return "succeeded", None
    return "blocked", BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING


def write_reference_manifest(
    entries: list[ReferenceManifestEntry] | tuple[ReferenceManifestEntry, ...],
    output_dir: str | Path,
) -> Path:
    """Write one bounded manifest.json file for upstream reference generation."""

    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    output_path = resolved_dir / REFERENCE_MANIFEST_NAME
    ordered_entries = sorted(tuple(entries), key=lambda entry: entry.case_name)
    payload = {
        "manifest_version": REFERENCE_MANIFEST_VERSION,
        "entries": [entry.to_payload() for entry in ordered_entries],
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def _default_status_reason(
    *,
    status: str,
    blocker: str | None,
    artifact_uri: str | None,
) -> str:
    if status == "succeeded":
        if artifact_uri:
            return f"Reference artifact is recorded at {artifact_uri}."
        return "Reference generation succeeded and recorded runtime output paths."
    if status == "failed":
        if blocker == BLOCKED_NUMERIC_VALIDATION_FAILED:
            return "Reference run completed but failed its registered numeric validation gates."
        return "Upstream reference generation failed before producing a usable artifact."
    if blocker == BLOCKED_UPSTREAM_BUILD_FAILED:
        return "Upstream reference generation is blocked by a build failure."
    if blocker == BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING:
        return "No verified upstream numeric reference artifact is recorded."
    return "Reference artifact evidence is incomplete for this entry."


__all__ = [
    "ALLOWED_BLOCKERS",
    "ALLOWED_STATUSES",
    "BLOCKED_NUMERIC_VALIDATION_FAILED",
    "BLOCKED_UPSTREAM_BUILD_FAILED",
    "BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING",
    "REFERENCE_MANIFEST_NAME",
    "REFERENCE_MANIFEST_VERSION",
    "ReferenceManifestEntry",
    "infer_reference_status",
    "write_reference_manifest",
]
