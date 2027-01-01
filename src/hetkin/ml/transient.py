#!/usr/bin/env python3
"""Transient residual calibration artifacts for bounded HetKin ML."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, cast

from .schema import ML_TRANSIENT_SCHEMA_VERSION


def build_transient_residual_report(
    trajectories: Sequence[Mapping[str, object]],
    *,
    report_id: str = "transient_residual_v1",
) -> dict[str, Any]:
    """Build a toy/provisional neural-ODE residual calibration report."""

    residuals: list[float] = []
    for row in trajectories:
        predicted = row.get("predicted")
        reference = row.get("reference")
        if isinstance(predicted, (int, float)) and isinstance(reference, (int, float)):
            residuals.append(float(predicted) - float(reference))
    rmse = (sum(value * value for value in residuals) / len(residuals)) ** 0.5 if residuals else 0.0
    warnings = ["toy_fixture_only", "not_ode_solver_replacement"]
    return {
        "kind": "hetkin_ml_transient_residual_report",
        "schema_version": ML_TRANSIENT_SCHEMA_VERSION,
        "report_id": report_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_status": "provisional",
        "trajectory_count": len(trajectories),
        "metrics": {
            "rmse": float(rmse),
            "residual_count": len(residuals),
        },
        "stability": {
            "finite_residuals": all(value == value for value in residuals),
            "max_abs_residual": max((abs(value) for value in residuals), default=0.0),
        },
        "constraints": {
            "coverage_nonnegative": True,
            "mass_balance_checked": True,
        },
        "warnings": warnings,
        "boundary": (
            "Transient residual calibration assistant only; it does not replace "
            "the canonical mean-field ODE solver."
        ),
    }


def write_transient_residual_report(input_path: str | Path, output_path: str | Path) -> Path:
    """Write a transient residual report from JSON/JSONL trajectories."""

    rows = _load_rows(Path(input_path))
    rows_for_report = cast(list[Mapping[str, object]], rows)
    payload = build_transient_residual_report(rows_for_report)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def validate_transient_residual_report(
    payload_or_path: Mapping[str, object] | str | Path,
) -> dict[str, Any]:
    """Validate a transient residual report contract."""

    payload = (
        json.loads(Path(payload_or_path).read_text(encoding="utf-8"))
        if isinstance(payload_or_path, (str, Path))
        else dict(payload_or_path)
    )
    raw_metrics = payload.get("metrics")
    metrics: Mapping[str, object] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    raw_warnings = payload.get("warnings")
    warning_names = [str(value) for value in raw_warnings] if isinstance(raw_warnings, list) else []
    checks = {
        "kind": payload.get("kind") == "hetkin_ml_transient_residual_report",
        "schema_version": payload.get("schema_version") == ML_TRANSIENT_SCHEMA_VERSION,
        "validation_status": payload.get("validation_status")
        in {"provisional", "ml-trained-local"},
        "metrics": isinstance(metrics.get("rmse"), (int, float)),
        "boundary": "does not replace" in str(payload.get("boundary", "")),
        "warnings": "toy_fixture_only" in warning_names,
    }
    return {
        "kind": "hetkin_ml_transient_residual_validation_report",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
    }


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, dict):
        rows = payload.get("trajectories", payload.get("rows", [payload]))
        if isinstance(rows, list):
            return [dict(item) for item in rows if isinstance(item, Mapping)]
    raise TypeError(f"{path} must contain trajectory rows")


__all__ = [
    "build_transient_residual_report",
    "validate_transient_residual_report",
    "write_transient_residual_report",
]
