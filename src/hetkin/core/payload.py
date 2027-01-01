#!/usr/bin/env python3
"""Generic structured-payload helpers shared across layers.

These helpers handle file-format selection, mapping validation, and summary
extraction for shared execution and CLI consumers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast


def resolve_source_path(path: str | Path) -> Path:
    """Resolve one importer input path without touching any external toolchain."""

    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved


def infer_mapping_format(path: str | Path, *, explicit_format: str | None = None) -> str:
    """Infer ``json`` or ``yaml`` for shared mapping-based source loaders."""

    if explicit_format is not None and explicit_format != "auto":
        normalized = explicit_format.strip().lower()
        if normalized == "yml":
            return "yaml"
        if normalized in {"json", "yaml"}:
            return normalized
        raise ValueError(f"unsupported explicit format: {explicit_format!r}")

    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    raise ValueError(f"cannot infer mapping format from path {path!s}")


def read_source_text(path: str | Path, *, encoding: str = "utf-8") -> str:
    """Read one source file as text for parser-specific follow-up work."""

    return resolve_source_path(path).read_text(encoding=encoding)


def load_mapping_payload(
    path: str | Path,
    *,
    fmt: str | None = "auto",
    encoding: str = "utf-8",
) -> dict[str, object]:
    """Load one JSON/YAML mapping file used by import-side adapters."""

    payload_path = resolve_source_path(path)
    resolved_format = infer_mapping_format(payload_path, explicit_format=fmt)
    text = payload_path.read_text(encoding=encoding)
    if resolved_format == "json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON mapping payload at {payload_path}: {exc}") from exc
    elif resolved_format == "yaml":
        import yaml  # type: ignore[import-untyped]

        payload = yaml.safe_load(text)
    else:  # pragma: no cover - guarded by infer_mapping_format().
        raise ValueError(f"unsupported mapping format: {resolved_format!r}")
    if not isinstance(payload, dict):
        raise TypeError(f"mapping payload at {payload_path} must be a mapping")
    return cast(dict[str, object], payload)


def summarize_import_losses(payload: Mapping[str, object]) -> dict[str, object]:
    """Summarize structured import-loss payloads without requiring importer classes."""

    loss_report = payload.get("loss_report")
    if not isinstance(loss_report, Mapping):
        return _empty_import_loss_summary()

    entries = loss_report.get("entries")
    if isinstance(entries, list):
        return _summarize_import_loss_entries(entries)

    return _empty_import_loss_summary()


def _empty_import_loss_summary() -> dict[str, object]:
    return {
        "entry_count": 0,
        "blocking_count": 0,
        "warning_count": 0,
        "loss_class_counts": {},
        "fallback_counts": {},
        "executable_equivalence_counts": {},
    }


def _summarize_import_loss_entries(entries: list[object]) -> dict[str, object]:
    blocking_count = 0
    warning_count = 0
    loss_class_counts: Counter[str] = Counter()
    fallback_counts: Counter[str] = Counter()
    executable_equivalence_counts: Counter[str] = Counter()
    entry_count = 0

    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        entry_count += 1
        severity = str(entry.get("severity", "")).strip().lower()
        if severity == "blocking":
            blocking_count += 1
        elif severity == "warning":
            warning_count += 1
        loss_class = entry.get("loss_class")
        if isinstance(loss_class, str) and loss_class:
            loss_class_counts[loss_class] += 1
        fallback = entry.get("fallback")
        if isinstance(fallback, str) and fallback:
            fallback_counts[fallback] += 1
        executable_equivalence = entry.get("executable_equivalence")
        if isinstance(executable_equivalence, str) and executable_equivalence:
            executable_equivalence_counts[executable_equivalence] += 1

    return {
        "entry_count": entry_count,
        "blocking_count": blocking_count,
        "warning_count": warning_count,
        "loss_class_counts": dict(sorted(loss_class_counts.items())),
        "fallback_counts": dict(sorted(fallback_counts.items())),
        "executable_equivalence_counts": dict(sorted(executable_equivalence_counts.items())),
    }


__all__ = [
    "infer_mapping_format",
    "load_mapping_payload",
    "read_source_text",
    "resolve_source_path",
    "summarize_import_losses",
]
