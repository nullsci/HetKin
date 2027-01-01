#!/usr/bin/env python3
"""Bounded active-learning planning helpers for HetKin ML."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from .inference import predict_with_model
from .models import load_linear_surrogate
from .schema import ML_ACTIVE_LEARNING_SCHEMA_VERSION


def select_active_learning_candidates(
    candidates_path: str | Path,
    model_path: str | Path,
    *,
    strategy: str = "uncertainty",
    n_cases: int = 32,
) -> dict[str, Any]:
    """Select candidate cases from JSON/JSONL payloads without executing a solver.

    The helper intentionally writes a planning artifact rather than a HetKin result.
    Candidate records may be a JSON list, JSONL rows, ``{"candidates": [...]}``, or a
    canonical batch map with ``cases``. Each candidate can carry a ``features`` mapping;
    if absent, finite numeric top-level fields are used as features.
    """

    if n_cases <= 0:
        raise ValueError("n_cases must be positive")
    if strategy not in {"uncertainty", "domain", "expected-improvement", "hybrid"}:
        raise ValueError(
            "strategy must be one of: uncertainty, domain, expected-improvement, hybrid"
        )

    model = load_linear_surrogate(model_path)
    candidate_source_path = _candidate_source_path(Path(candidates_path))
    model_artifact_path = _model_artifact_path(Path(model_path))
    candidates = _load_candidate_records(candidate_source_path)
    candidate_pool_hash = _sha256_payload(candidates)
    candidate_source_hash = _sha256_path(candidate_source_path)
    model_hash = _sha256_path(model_artifact_path)
    scored: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        features = _candidate_features(candidate)
        prediction_payload = predict_with_model(model, features)
        uncertainty = prediction_payload.get("uncertainty", {})
        if isinstance(uncertainty, dict) and uncertainty:
            uncertainty_score = max(abs(float(value)) for value in uncertainty.values())
        else:
            uncertainty_score = 0.0
        domain_score = float(prediction_payload.get("domain_score", 0.0))
        predicted_values = [
            abs(float(value))
            for value in prediction_payload.get("prediction", {}).values()
            if isinstance(value, (int, float))
        ]
        exploitation_score = max(predicted_values) if predicted_values else 0.0
        domain_distance = 1.0 - domain_score
        if strategy == "uncertainty":
            score = uncertainty_score
        elif strategy == "domain":
            score = domain_distance
        elif strategy == "expected-improvement":
            score = exploitation_score + uncertainty_score
        else:
            score = 0.5 * uncertainty_score + 0.3 * domain_distance + 0.2 * exploitation_score
        score_components = {
            "uncertainty_score": float(uncertainty_score),
            "domain_score": float(domain_score),
            "domain_distance": float(domain_distance),
            "exploitation_score": float(exploitation_score),
            "warning_count": (
                len(prediction_payload.get("warnings", []))
                if isinstance(prediction_payload.get("warnings"), list)
                else 0
            ),
        }
        scored.append(
            {
                "case_id": str(candidate.get("case_id", f"candidate_{index:04d}")),
                "score": float(score),
                "score_components": score_components,
                "uncertainty_score": score_components["uncertainty_score"],
                "domain_score": score_components["domain_score"],
                "domain_distance": score_components["domain_distance"],
                "exploitation_score": score_components["exploitation_score"],
                "warning_count": score_components["warning_count"],
                "features": features,
                "prediction": prediction_payload.get("prediction", {}),
                "uncertainty": prediction_payload.get("uncertainty", {}),
                "warnings": prediction_payload.get("warnings", []),
                "candidate": candidate,
            }
        )

    ranked = sorted(scored, key=lambda row: (-float(row["score"]), str(row["case_id"])))
    selected = [
        {
            "rank": rank,
            **row,
        }
        for rank, row in enumerate(ranked[:n_cases], start=1)
    ]
    selected_case_ids = [str(row["case_id"]) for row in selected]
    rerun_manifest = _build_rerun_manifest(
        selected,
        candidate_pool_hash=candidate_pool_hash,
        model_hash=model_hash,
    )
    return {
        "kind": "hetkin_ml_active_learning_plan",
        "schema_version": ML_ACTIVE_LEARNING_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "model_id": model.model_id,
        "model_type": model.model_type,
        "model_artifact_path": str(model_artifact_path),
        "model_hash": model_hash,
        "training_data_hash": model.training_data_hash,
        "candidate_source_path": str(candidate_source_path),
        "candidate_source_hash": candidate_source_hash,
        "candidate_pool_hash": candidate_pool_hash,
        "candidate_count": len(scored),
        "candidate_case_ids": [str(row["case_id"]) for row in ranked],
        "selected_case_count": len(selected),
        "selected_case_ids": selected_case_ids,
        "selected_cases": selected,
        "rerun_manifest": rerun_manifest,
        "closed_loop": {
            "status": "pending_physics_rerun",
            "candidate_pool_hash": candidate_pool_hash,
            "model_hash": model_hash,
            "next_artifact": "rerun_manifest",
            "post_rerun_dataset_append": (
                "Use HetKin physical run outputs as append-from-runs records; do not append "
                "unverified ML-only predictions as supervised targets."
            ),
        },
        "boundary": (
            "Planning artifact only: candidates are prioritized by ML uncertainty/domain "
            "diagnostics, this helper does not execute a solver, and the ranking is not "
            "a catalyst-ranking claim until selected cases are validated by HetKin physics runs."
        ),
    }


def explain_model_prediction(
    model_path: str | Path,
    features: dict[str, float],
) -> dict[str, Any]:
    """Return deterministic linear feature contributions for one prediction payload."""

    model = load_linear_surrogate(model_path)
    prediction, uncertainty = model.predict(features)
    contributions: dict[str, dict[str, float]] = {}
    for target_index, target_name in enumerate(model.target_names):
        target_contributions: dict[str, float] = {}
        for feature_index, feature_name in enumerate(model.feature_names):
            value = float(features.get(feature_name, 0.0))
            normalized = (value - model.feature_means[feature_index]) / model.feature_scales[
                feature_index
            ]
            target_contributions[feature_name] = (
                normalized * model.coefficients[feature_index][target_index]
            )
        contributions[target_name] = target_contributions
    return {
        "kind": "hetkin_ml_prediction_explanation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model.model_id,
        "model_type": model.model_type,
        "training_data_hash": model.training_data_hash,
        "prediction": prediction,
        "uncertainty": uncertainty,
        "feature_names": list(model.feature_names),
        "target_names": list(model.target_names),
        "intercepts": {
            target_name: model.intercepts[index]
            for index, target_name in enumerate(model.target_names)
        },
        "contributions": contributions,
        "boundary": (
            "Linear surrogate explanation only; it is not a sensitivity analysis, DRC, "
            "or physical mechanism proof."
        ),
    }


def active_learning_status() -> dict[str, str]:
    """Return the current public status for active-learning integration."""

    return {
        "status": "ml-planning-artifact",
        "boundary": (
            "Active learning is a dataset/model planning lane only; it is not a hidden "
            "runtime solver and does not imply catalyst ranking without uncertainty validation."
        ),
    }


def _candidate_source_path(path: Path) -> Path:
    if path.is_dir():
        dataset_path = path / "dataset.jsonl"
        if dataset_path.is_file():
            return dataset_path
    return path


def _model_artifact_path(path: Path) -> Path:
    if path.is_dir():
        return path / "model.json"
    return path


def _load_candidate_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise TypeError(f"candidate row in {path} must be a mapping")
                records.append(payload)
        return records

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return _ensure_mapping_list(payload, path)
    if isinstance(payload, dict):
        for key in ("candidates", "cases", "rows"):
            value = payload.get(key)
            if isinstance(value, list):
                return _ensure_mapping_list(value, path)
        return [payload]
    raise TypeError(f"candidate payload at {path} must be a mapping, list, or JSONL")


def _ensure_mapping_list(values: list[object], path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            raise TypeError(f"candidate entries in {path} must be mappings")
        records.append(value)
    return records


def _candidate_features(candidate: dict[str, Any]) -> dict[str, float]:
    explicit = candidate.get("features")
    if isinstance(explicit, dict):
        return {
            str(key): float(value)
            for key, value in explicit.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    return {
        str(key): float(value)
        for key, value in candidate.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _build_rerun_manifest(
    selected_cases: list[dict[str, Any]],
    *,
    candidate_pool_hash: str,
    model_hash: str,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for selected in selected_cases:
        cases.append(
            {
                "case_id": str(selected["case_id"]),
                "rank": int(selected["rank"]),
                "score": float(selected["score"]),
                "features": dict(selected["features"]),
                "source_candidate": selected.get("candidate", {}),
                "status": "pending_physics_rerun",
                "required_action": (
                    "Run this candidate through the canonical HetKin physical workflow before "
                    "using it as a supervised dataset row."
                ),
            }
        )
    return {
        "kind": "hetkin_ml_active_learning_rerun_manifest",
        "status": "pending_physics_rerun",
        "candidate_pool_hash": candidate_pool_hash,
        "model_hash": model_hash,
        "selected_case_count": len(cases),
        "selected_case_ids": [str(case["case_id"]) for case in cases],
        "cases": cases,
        "boundary": (
            "Rerun manifest only: no physical result is created here, and every selected "
            "case remains unverified until a HetKin physics run succeeds."
        ),
    }


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def _sha256_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


__all__ = [
    "active_learning_status",
    "explain_model_prediction",
    "select_active_learning_candidates",
]
