#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Training orchestration for bounded HetKin ML baselines.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from hetkin.ml.datasets import load_dataset, summarize_dataset
from hetkin.ml.models import (
    LinearSteadyStateSurrogate,
    MLPSteadyStateSurrogate,
    train_linear_surrogate,
    train_mlp_surrogate,
    write_linear_surrogate,
    write_mlp_surrogate,
)


def train_steady_surrogate(
    dataset_dir_or_file: str | Path,
    output_dir: str | Path,
    *,
    model_id: str = "steady_surrogate_linear",
    model_family: str = "linear",
    ridge_alpha: float = 1.0e-8,
    hidden_dim: int = 16,
    epochs: int = 500,
    learning_rate: float = 1.0e-2,
    seed: int = 0,
) -> dict[str, Any]:
    """Train the first bounded steady-state surrogate and write release artifacts."""

    dataset_path = Path(dataset_dir_or_file)
    output = Path(output_dir)
    rows = _training_rows(load_dataset(dataset_path))
    summary = summarize_dataset(dataset_path)
    feature_names = tuple(str(name) for name in summary.get("feature_names", []))
    target_names = tuple(str(name) for name in summary.get("target_names", []))
    if model_family not in {"linear", "mlp"}:
        raise ValueError("model_family must be one of: linear, mlp")
    training_data_hash = str(summary.get("dataset_hash", _dataset_hash(dataset_path)))
    model: LinearSteadyStateSurrogate | MLPSteadyStateSurrogate
    if model_family == "mlp":
        mlp_model = train_mlp_surrogate(
            rows,
            feature_names=feature_names,
            target_names=target_names,
            training_data_hash=training_data_hash,
            hidden_dim=hidden_dim,
            epochs=epochs,
            learning_rate=learning_rate,
            seed=seed,
            model_id=model_id,
        )
        model = mlp_model
        model_path = write_mlp_surrogate(mlp_model, output)
    else:
        linear_model = train_linear_surrogate(
            rows,
            feature_names=feature_names,
            target_names=target_names,
            training_data_hash=training_data_hash,
            ridge_alpha=ridge_alpha,
            model_id=model_id,
        )
        model = linear_model
        model_path = write_linear_surrogate(linear_model, output)
    model_checksum = _sha256_path(model_path)
    training_config = {
        "kind": "hetkin_ml_training_config",
        "task": "steady_surrogate",
        "model": model_family,
        "backend": "numpy",
        "ridge_alpha": float(ridge_alpha),
        "hidden_dim": int(hidden_dim) if model_family == "mlp" else None,
        "epochs": int(epochs) if model_family == "mlp" else None,
        "learning_rate": float(learning_rate) if model_family == "mlp" else None,
        "seed": int(seed) if model_family == "mlp" else None,
        "dataset": str(dataset_path),
        "dataset_hash": model.training_data_hash,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    training_config_path = output / "training_config.json"
    training_config_path.write_text(
        json.dumps(training_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    model_card_path = output / "model_card.md"
    model_card_path.write_text(
        _render_model_card(
            model_id=model.model_id,
            model_type=model.model_type,
            dataset_hash=model.training_data_hash,
            model_checksum=model_checksum,
            feature_names=model.feature_names,
            target_names=model.target_names,
        ),
        encoding="utf-8",
    )
    checksum_path = output / "checksum.sha256"
    checksum_path.write_text(f"{model_checksum}  model.json\n", encoding="utf-8")
    response = {
        "kind": "hetkin_ml_training_result",
        "task": "steady_surrogate",
        "model_id": model.model_id,
        "model_type": model.model_type,
        "model_path": str(model_path),
        "model_checksum": model_checksum,
        "model_card_path": str(model_card_path),
        "training_config_path": str(training_config_path),
        "checksum_path": str(checksum_path),
        "training_data_hash": model.training_data_hash,
        "validation_status": "ml-trained-local",
        "row_count": len(rows),
    }
    (output / "training_summary.json").write_text(
        json.dumps(response, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return response


def _training_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("source_status") in {"passed", "succeeded"}
        and isinstance(row.get("features"), dict)
        and isinstance(row.get("targets"), dict)
        and row["targets"]
    ]


def _render_model_card(
    *,
    model_id: str,
    model_type: str,
    dataset_hash: str,
    model_checksum: str,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
) -> str:
    features = "\n".join(f"- `{name}`" for name in feature_names) or "- none"
    targets = "\n".join(f"- `{name}`" for name in target_names) or "- none"
    return (
        "# HetKin ML Model Card\n\n"
        f"- Model id: `{model_id}`\n"
        f"- Model type: `{model_type}`\n"
        "- Role: `steady_surrogate`\n"
        "- Backend: `numpy`\n"
        f"- Training data hash: `{dataset_hash}`\n"
        f"- Model checksum: `{model_checksum}`\n"
        "- Validation status: `ml-trained-local`\n\n"
        "This model is a bounded surrogate baseline. It does not replace `hetkin run`, "
        "does not create `result.json`, and must be validated before catalyst ranking.\n\n"
        "## Features\n\n"
        f"{features}\n\n"
        "## Targets\n\n"
        f"{targets}\n"
    )


def _dataset_hash(path: Path) -> str:
    dataset_path = path / "dataset.jsonl" if path.is_dir() else path
    return _sha256_path(dataset_path)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


__all__ = ["train_steady_surrogate"]
