#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: ML inference helpers that keep predictions separate from result.json.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from hetkin.schema.serde import load_problem_definition_path

from .features import extract_problem_features
from .models import LinearSteadyStateSurrogate, load_linear_surrogate
from .schema import ML_PREDICTION_SCHEMA_VERSION, PredictionWithUncertainty
from .uncertainty import domain_score_and_warnings


def load_feature_payload(path: str | Path) -> dict[str, float]:
    """Load features from either ``{"features": ...}`` JSON or canonical problem files."""

    input_path = Path(path)
    if input_path.is_dir():
        for name in ("problem.yaml", "problem.yml", "problem.json"):
            candidate = input_path / name
            if candidate.is_file():
                input_path = candidate
                break
    if input_path.suffix.lower() == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("features"), dict):
            return {
                str(key): float(value)
                for key, value in payload["features"].items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    problem = load_problem_definition_path(input_path)
    return extract_problem_features(problem)


def predict_with_model(
    model_or_path: LinearSteadyStateSurrogate | str | Path,
    features: dict[str, float],
) -> dict[str, Any]:
    """Run ML prediction and return a machine-readable payload."""

    model = (
        load_linear_surrogate(model_or_path)
        if not isinstance(model_or_path, LinearSteadyStateSurrogate)
        else model_or_path
    )
    prediction, uncertainty = model.predict(features)
    domain_score, warnings = domain_score_and_warnings(features, model.feature_ranges)
    prediction_payload = PredictionWithUncertainty(
        prediction=prediction,
        uncertainty=uncertainty,
        domain_score=domain_score,
        warnings=tuple(warnings),
        source="ml_prediction",
    )
    return {
        "kind": "hetkin_ml_prediction",
        "schema_version": ML_PREDICTION_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model.model_id,
        "model_type": model.model_type,
        "training_data_hash": model.training_data_hash,
        "features": dict(features),
        **asdict(prediction_payload),
    }


__all__ = ["load_feature_payload", "predict_with_model"]
