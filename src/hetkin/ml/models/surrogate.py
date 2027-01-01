#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Lightweight NumPy surrogate models for bounded HetKin ML workflows.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from hetkin.ml.schema import ML_MODEL_SCHEMA_VERSION
from hetkin.ml.uncertainty import ensemble_mean_and_std

TargetTransformName = Literal["identity", "signed_log1p", "log_rate"]
CoverageTransformName = Literal["none", "site_sum"]
ActivationName = Literal["tanh", "relu"]


@dataclass(frozen=True, slots=True)
class FeatureNormalizer:
    """Mean/std normalizer fitted on model features."""

    names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    ranges: dict[str, tuple[float, float]]

    @classmethod
    def fit(cls, matrix: np.ndarray, names: tuple[str, ...]) -> FeatureNormalizer:
        """Fit a stable normalizer from a two-dimensional feature matrix."""

        if matrix.ndim != 2:
            raise ValueError("feature matrix must be two-dimensional")
        if matrix.shape[1] != len(names):
            raise ValueError("feature matrix width must match feature names")
        means = matrix.mean(axis=0)
        scales = matrix.std(axis=0)
        scales[~np.isfinite(scales)] = 1.0
        scales[scales == 0.0] = 1.0
        ranges = {
            name: (float(np.min(matrix[:, index])), float(np.max(matrix[:, index])))
            for index, name in enumerate(names)
        }
        return cls(
            names=names,
            means=tuple(float(value) for value in means.tolist()),
            scales=tuple(float(value) for value in scales.tolist()),
            ranges=ranges,
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Normalize a one- or two-dimensional feature array."""

        matrix = _as_2d(values, expected_width=len(self.names), name="features")
        means = np.asarray(self.means, dtype=float)
        scales = np.asarray(self.scales, dtype=float)
        return np.asarray((matrix - means) / scales, dtype=float)

    def transform_mapping(self, features: Mapping[str, float]) -> np.ndarray:
        """Normalize one feature mapping into a single-row array."""

        values = np.asarray([float(features.get(name, 0.0)) for name in self.names], dtype=float)
        return self.transform(values.reshape(1, -1))

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable normalizer payload."""

        return {
            "names": list(self.names),
            "means": list(self.means),
            "scales": list(self.scales),
            "ranges": {name: [bounds[0], bounds[1]] for name, bounds in self.ranges.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FeatureNormalizer:
        """Load a normalizer from a JSON payload."""

        return cls(
            names=tuple(str(name) for name in payload["names"]),
            means=tuple(float(value) for value in payload["means"]),
            scales=tuple(float(value) for value in payload["scales"]),
            ranges={
                str(name): (float(bounds[0]), float(bounds[1]))
                for name, bounds in dict(payload["ranges"]).items()
            },
        )


@dataclass(frozen=True, slots=True)
class TargetTransform:
    """Target transform with explicit inverse used by NumPy surrogates."""

    names: tuple[str, ...]
    modes: tuple[TargetTransformName, ...]
    eps: float = 1.0e-12

    @classmethod
    def from_names(
        cls,
        names: tuple[str, ...],
        *,
        values: np.ndarray | None = None,
        default: TargetTransformName = "identity",
        rate_mode: TargetTransformName = "log_rate",
        signed_rate_mode: TargetTransformName = "signed_log1p",
    ) -> TargetTransform:
        """Choose safe default transforms from target names and training values."""

        matrix = (
            None if values is None else _as_2d(values, expected_width=len(names), name="targets")
        )
        modes: list[TargetTransformName] = []
        for index, name in enumerate(names):
            if _is_log_rate_target(name):
                if matrix is not None and np.any(matrix[:, index] <= 0.0):
                    modes.append(signed_rate_mode)
                else:
                    modes.append(rate_mode)
            else:
                modes.append(default)
        return cls(names=names, modes=tuple(modes))

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Transform physical target values into training space."""

        matrix = _as_2d(values, expected_width=len(self.names), name="targets").copy()
        for index, mode in enumerate(self.modes):
            matrix[:, index] = _transform_target_column(matrix[:, index], mode, self.eps)
        return np.asarray(matrix, dtype=float)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        """Map transformed predictions back into physical target space."""

        matrix = _as_2d(values, expected_width=len(self.names), name="transformed targets").copy()
        for index, mode in enumerate(self.modes):
            matrix[:, index] = _inverse_target_column(matrix[:, index], mode, self.eps)
        return np.asarray(matrix, dtype=float)

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable transform payload."""

        return {"names": list(self.names), "modes": list(self.modes), "eps": float(self.eps)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TargetTransform:
        """Load a target transform from a JSON payload."""

        return cls(
            names=tuple(str(name) for name in payload["names"]),
            modes=tuple(_coerce_target_transform(value) for value in payload["modes"]),
            eps=float(payload.get("eps", 1.0e-12)),
        )


@dataclass(frozen=True, slots=True)
class CoverageGroupTransform:
    """Optional coverage post-transform that keeps named site groups normalized."""

    groups: dict[str, tuple[str, ...]]
    mode: CoverageTransformName = "site_sum"
    eps: float = 1.0e-12

    @classmethod
    def infer(cls, target_names: Iterable[str]) -> CoverageGroupTransform:
        """Infer simple coverage site groups from ``surface_coverages.<species>`` targets."""

        grouped: dict[str, list[str]] = {}
        for name in target_names:
            site = _coverage_site_name(name)
            if site is not None:
                grouped.setdefault(site, []).append(str(name))
        groups = {site: tuple(sorted(names)) for site, names in grouped.items() if len(names) > 1}
        return cls(groups=groups)

    def apply(
        self,
        predictions: Mapping[str, float],
        *,
        clip: bool = True,
    ) -> dict[str, float]:
        """Return predictions with grouped coverages clipped and sum-normalized."""

        values = {str(name): float(value) for name, value in predictions.items()}
        if self.mode == "none":
            return values
        for names in self.groups.values():
            group_values = np.asarray([values.get(name, 0.0) for name in names], dtype=float)
            if clip:
                group_values = np.clip(group_values, 0.0, None)
            total = float(np.sum(group_values))
            if total > self.eps:
                group_values = group_values / total
            for name, value in zip(names, group_values.tolist(), strict=True):
                values[name] = float(value)
        return values

    def apply_matrix(
        self,
        values: np.ndarray,
        target_names: tuple[str, ...],
        *,
        clip: bool = True,
    ) -> np.ndarray:
        """Apply coverage constraints to a dense prediction matrix."""

        matrix = _as_2d(values, expected_width=len(target_names), name="predictions").copy()
        if self.mode == "none":
            return np.asarray(matrix, dtype=float)
        name_to_index = {name: index for index, name in enumerate(target_names)}
        for names in self.groups.values():
            indices = [name_to_index[name] for name in names if name in name_to_index]
            if len(indices) < 2:
                continue
            group_values = matrix[:, indices]
            if clip:
                group_values = np.clip(group_values, 0.0, None)
            totals = np.sum(group_values, axis=1, keepdims=True)
            safe_totals = np.where(totals > self.eps, totals, 1.0)
            matrix[:, indices] = np.where(
                totals > self.eps, group_values / safe_totals, group_values
            )
        return np.asarray(matrix, dtype=float)

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable coverage transform payload."""

        return {
            "mode": self.mode,
            "eps": float(self.eps),
            "groups": {name: list(values) for name, values in self.groups.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> CoverageGroupTransform:
        """Load coverage transform metadata from a JSON payload."""

        if not payload:
            return cls(groups={}, mode="none")
        return cls(
            groups={
                str(name): tuple(str(value) for value in values)
                for name, values in dict(payload.get("groups", {})).items()
            },
            mode=_coerce_coverage_transform(payload.get("mode", "site_sum")),
            eps=float(payload.get("eps", 1.0e-12)),
        )


@dataclass(frozen=True, slots=True)
class LinearSteadyStateSurrogate:
    """Deterministic linear baseline for steady-state coverage/rate targets."""

    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    coefficients: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    target_residual_std: tuple[float, ...]
    feature_ranges: dict[str, tuple[float, float]]
    training_data_hash: str
    model_id: str = "steady_surrogate_linear"
    model_type: str = "linear_steady_state_surrogate"
    target_transform: TargetTransform | None = None
    coverage_transform: CoverageGroupTransform | None = None

    def predict(self, features: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        """Predict targets and simple residual uncertainty from scalar features."""

        x = np.asarray([float(features.get(name, 0.0)) for name in self.feature_names], dtype=float)
        means = np.asarray(self.feature_means, dtype=float)
        scales = np.asarray(self.feature_scales, dtype=float)
        normalized = (x - means) / scales
        coef = np.asarray(self.coefficients, dtype=float)
        intercept = np.asarray(self.intercepts, dtype=float)
        values = (normalized @ coef + intercept).reshape(1, -1)
        if self.target_transform is not None:
            values = self.target_transform.inverse(values)
        prediction = _mapping_from_row(self.target_names, values[0])
        if self.coverage_transform is not None:
            prediction = self.coverage_transform.apply(prediction)
        uncertainty = {
            name: float(value)
            for name, value in zip(
                self.target_names,
                self.target_residual_std,
                strict=True,
            )
        }
        return prediction, uncertainty

    @property
    def feature_normalizer(self) -> FeatureNormalizer:
        """Return the fitted feature normalizer."""

        return FeatureNormalizer(
            names=self.feature_names,
            means=self.feature_means,
            scales=self.feature_scales,
            ranges=self.feature_ranges,
        )


@dataclass(frozen=True, slots=True)
class MLPSteadyStateSurrogate:
    """Small single-hidden-layer NumPy MLP surrogate for bounded ML workflows."""

    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    hidden_weights: tuple[tuple[float, ...], ...]
    hidden_biases: tuple[float, ...]
    output_weights: tuple[tuple[float, ...], ...]
    output_biases: tuple[float, ...]
    feature_normalizer: FeatureNormalizer
    target_transform: TargetTransform
    target_residual_std: tuple[float, ...]
    feature_ranges: dict[str, tuple[float, float]]
    training_data_hash: str
    model_id: str = "steady_surrogate_mlp"
    model_type: str = "mlp_steady_state_surrogate"
    activation: ActivationName = "tanh"
    coverage_transform: CoverageGroupTransform | None = None
    training_loss: tuple[float, ...] = ()

    def predict(self, features: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        """Predict physical target values from scalar features."""

        values = self.predict_matrix(
            np.asarray(
                [[float(features.get(name, 0.0)) for name in self.feature_names]], dtype=float
            )
        )
        prediction = _mapping_from_row(self.target_names, values[0])
        uncertainty = {
            name: float(value)
            for name, value in zip(self.target_names, self.target_residual_std, strict=True)
        }
        return prediction, uncertainty

    def predict_matrix(self, features: np.ndarray, *, physical: bool = True) -> np.ndarray:
        """Predict a dense matrix of target values."""

        x_norm = self.feature_normalizer.transform(features)
        hidden = _apply_activation(
            x_norm @ np.asarray(self.hidden_weights, dtype=float)
            + np.asarray(self.hidden_biases, dtype=float),
            self.activation,
        )
        values = hidden @ np.asarray(self.output_weights, dtype=float) + np.asarray(
            self.output_biases,
            dtype=float,
        )
        if physical:
            values = self.target_transform.inverse(values)
            if self.coverage_transform is not None:
                values = self.coverage_transform.apply_matrix(values, self.target_names)
        return np.asarray(values, dtype=float)

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable model payload."""

        return {
            "kind": "hetkin_ml_model",
            "schema_version": ML_MODEL_SCHEMA_VERSION,
            "model_id": self.model_id,
            "model_type": self.model_type,
            "backend": "numpy",
            "feature_names": list(self.feature_names),
            "target_names": list(self.target_names),
            "hidden_weights": [list(row) for row in self.hidden_weights],
            "hidden_biases": list(self.hidden_biases),
            "output_weights": [list(row) for row in self.output_weights],
            "output_biases": list(self.output_biases),
            "feature_normalizer": self.feature_normalizer.to_payload(),
            "target_transform": self.target_transform.to_payload(),
            "target_residual_std": list(self.target_residual_std),
            "feature_ranges": {
                name: [bounds[0], bounds[1]] for name, bounds in self.feature_ranges.items()
            },
            "coverage_transform": (
                self.coverage_transform.to_payload()
                if self.coverage_transform is not None
                else None
            ),
            "training_data_hash": self.training_data_hash,
            "activation": self.activation,
            "training_loss": list(self.training_loss),
            "validation_status": "ml-trained-local",
        }


@dataclass(frozen=True, slots=True)
class EnsembleSteadyStateSurrogate:
    """Prediction ensemble wrapper exposing mean and member-spread uncertainty."""

    members: tuple[LinearSteadyStateSurrogate | MLPSteadyStateSurrogate, ...]
    model_id: str = "steady_surrogate_ensemble"
    model_type: str = "ensemble_steady_state_surrogate"

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("ensemble surrogate requires at least one member")

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.members[0].feature_names

    @property
    def target_names(self) -> tuple[str, ...]:
        return self.members[0].target_names

    @property
    def training_data_hash(self) -> str:
        return self.members[0].training_data_hash

    @property
    def feature_ranges(self) -> dict[str, tuple[float, float]]:
        return dict(self.members[0].feature_ranges)

    def predict(self, features: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        """Predict ensemble mean plus member-spread uncertainty."""

        member_predictions = [member.predict(features)[0] for member in self.members]
        mean, std = ensemble_mean_and_std(member_predictions, target_names=self.target_names)
        return mean, std


def train_linear_surrogate(
    rows: list[dict[str, Any]],
    *,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    training_data_hash: str,
    ridge_alpha: float = 1.0e-8,
    model_id: str = "steady_surrogate_linear",
    target_transform: TargetTransform | None = None,
    coverage_transform: CoverageGroupTransform | None = None,
) -> LinearSteadyStateSurrogate:
    """Fit a deterministic ridge-regression surrogate from HetKin dataset rows."""

    x, y = rows_to_matrices(rows, feature_names=feature_names, target_names=target_names)
    normalizer = FeatureNormalizer.fit(x, feature_names)
    transform = target_transform or TargetTransform.from_names(target_names, values=y)
    y_train = transform.transform(y)
    x_norm = normalizer.transform(x)
    design = np.column_stack([np.ones(x_norm.shape[0]), x_norm])
    penalty = np.eye(design.shape[1]) * float(ridge_alpha)
    penalty[0, 0] = 0.0
    weights = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y_train
    intercepts = weights[0, :]
    coefficients = weights[1:, :]
    residual_std = _physical_residual_std(y, design @ weights, transform, coverage_transform)
    return LinearSteadyStateSurrogate(
        feature_names=feature_names,
        target_names=target_names,
        coefficients=tuple(tuple(float(value) for value in row) for row in coefficients.tolist()),
        intercepts=tuple(float(value) for value in intercepts.tolist()),
        feature_means=normalizer.means,
        feature_scales=normalizer.scales,
        target_residual_std=tuple(float(value) for value in residual_std.tolist()),
        feature_ranges=normalizer.ranges,
        training_data_hash=training_data_hash,
        model_id=model_id,
        target_transform=transform,
        coverage_transform=coverage_transform,
    )


def train_mlp_surrogate(
    rows: list[dict[str, Any]],
    *,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    training_data_hash: str,
    hidden_dim: int = 16,
    epochs: int = 500,
    learning_rate: float = 1.0e-2,
    l2_alpha: float = 1.0e-6,
    seed: int = 0,
    model_id: str = "steady_surrogate_mlp",
    activation: ActivationName = "tanh",
    target_transform: TargetTransform | None = None,
    coverage_transform: CoverageGroupTransform | None = None,
) -> MLPSteadyStateSurrogate:
    """Train a small fully-connected NumPy MLP with deterministic gradient descent."""

    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    x, y = rows_to_matrices(rows, feature_names=feature_names, target_names=target_names)
    normalizer = FeatureNormalizer.fit(x, feature_names)
    transform = target_transform or TargetTransform.from_names(target_names, values=y)
    coverage = coverage_transform or CoverageGroupTransform.infer(target_names)
    x_norm = normalizer.transform(x)
    y_train = transform.transform(y)
    rng = np.random.default_rng(int(seed))
    input_dim = x_norm.shape[1]
    output_dim = y_train.shape[1]
    hidden_weights = rng.normal(0.0, 1.0 / math.sqrt(max(input_dim, 1)), (input_dim, hidden_dim))
    hidden_biases = np.zeros(hidden_dim, dtype=float)
    output_weights = rng.normal(0.0, 1.0 / math.sqrt(hidden_dim), (hidden_dim, output_dim))
    output_biases = np.zeros(output_dim, dtype=float)
    losses: list[float] = []

    for _epoch in range(int(epochs)):
        hidden_linear = x_norm @ hidden_weights + hidden_biases
        hidden = _apply_activation(hidden_linear, activation)
        prediction = hidden @ output_weights + output_biases
        error = prediction - y_train
        mse = float(np.mean(error * error))
        regularization = float(l2_alpha) * (
            float(np.sum(hidden_weights * hidden_weights))
            + float(np.sum(output_weights * output_weights))
        )
        losses.append(mse + regularization)
        scale = 2.0 / max(float(x_norm.shape[0] * output_dim), 1.0)
        grad_prediction = error * scale
        grad_output_weights = hidden.T @ grad_prediction + 2.0 * float(l2_alpha) * output_weights
        grad_output_biases = np.sum(grad_prediction, axis=0)
        grad_hidden = grad_prediction @ output_weights.T
        grad_hidden_linear = grad_hidden * _activation_derivative(hidden_linear, hidden, activation)
        grad_hidden_weights = x_norm.T @ grad_hidden_linear + 2.0 * float(l2_alpha) * hidden_weights
        grad_hidden_biases = np.sum(grad_hidden_linear, axis=0)
        hidden_weights -= float(learning_rate) * grad_hidden_weights
        hidden_biases -= float(learning_rate) * grad_hidden_biases
        output_weights -= float(learning_rate) * grad_output_weights
        output_biases -= float(learning_rate) * grad_output_biases

    raw_model = MLPSteadyStateSurrogate(
        feature_names=feature_names,
        target_names=target_names,
        hidden_weights=tuple(
            tuple(float(value) for value in row) for row in hidden_weights.tolist()
        ),
        hidden_biases=tuple(float(value) for value in hidden_biases.tolist()),
        output_weights=tuple(
            tuple(float(value) for value in row) for row in output_weights.tolist()
        ),
        output_biases=tuple(float(value) for value in output_biases.tolist()),
        feature_normalizer=normalizer,
        target_transform=transform,
        target_residual_std=tuple(0.0 for _name in target_names),
        feature_ranges=normalizer.ranges,
        training_data_hash=training_data_hash,
        model_id=model_id,
        activation=activation,
        coverage_transform=coverage,
        training_loss=tuple(float(value) for value in losses),
    )
    residuals = y - raw_model.predict_matrix(x)
    residual_std = residuals.std(axis=0)
    return MLPSteadyStateSurrogate(
        feature_names=raw_model.feature_names,
        target_names=raw_model.target_names,
        hidden_weights=raw_model.hidden_weights,
        hidden_biases=raw_model.hidden_biases,
        output_weights=raw_model.output_weights,
        output_biases=raw_model.output_biases,
        feature_normalizer=raw_model.feature_normalizer,
        target_transform=raw_model.target_transform,
        target_residual_std=tuple(float(value) for value in residual_std.tolist()),
        feature_ranges=raw_model.feature_ranges,
        training_data_hash=raw_model.training_data_hash,
        model_id=raw_model.model_id,
        activation=raw_model.activation,
        coverage_transform=raw_model.coverage_transform,
        training_loss=raw_model.training_loss,
    )


def train_mlp_ensemble(
    rows: list[dict[str, Any]],
    *,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    training_data_hash: str,
    member_count: int = 5,
    seed: int = 0,
    **kwargs: Any,
) -> EnsembleSteadyStateSurrogate:
    """Train a deterministic small ensemble by changing only the member seed."""

    if member_count <= 0:
        raise ValueError("member_count must be positive")
    members = tuple(
        train_mlp_surrogate(
            rows,
            feature_names=feature_names,
            target_names=target_names,
            training_data_hash=training_data_hash,
            seed=int(seed) + index,
            model_id=f"steady_surrogate_mlp_member_{index:02d}",
            **kwargs,
        )
        for index in range(member_count)
    )
    return EnsembleSteadyStateSurrogate(members=members)


def rows_to_matrices(
    rows: list[dict[str, Any]],
    *,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert dataset rows into dense feature and target matrices."""

    if not rows:
        raise ValueError("cannot train surrogate with zero rows")
    if not feature_names:
        raise ValueError("cannot train surrogate without feature_names")
    if not target_names:
        raise ValueError("cannot train surrogate without target_names")
    x = np.asarray(
        [[float(row.get("features", {}).get(name, 0.0)) for name in feature_names] for row in rows],
        dtype=float,
    )
    y = np.asarray(
        [[float(row.get("targets", {}).get(name, 0.0)) for name in target_names] for row in rows],
        dtype=float,
    )
    if not np.all(np.isfinite(x)):
        raise ValueError("feature matrix contains non-finite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("target matrix contains non-finite values")
    return x, y


def write_linear_surrogate(model: LinearSteadyStateSurrogate, output_dir: str | Path) -> Path:
    """Write a JSON model artifact and return its path."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.json"
    model_path.write_text(
        json.dumps(_linear_model_to_payload(model), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model_path


def write_mlp_surrogate(model: MLPSteadyStateSurrogate, output_dir: str | Path) -> Path:
    """Write a JSON MLP model artifact and return its path."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.json"
    model_path.write_text(
        json.dumps(model.to_payload(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model_path


def load_linear_surrogate(path: str | Path) -> LinearSteadyStateSurrogate:
    """Load a linear surrogate from a model directory or JSON artifact."""

    payload = _read_model_payload(path)
    if str(payload.get("model_type", "linear_steady_state_surrogate")).startswith("mlp"):
        raise TypeError("model artifact is an MLP surrogate; use load_surrogate_model")
    return _linear_model_from_payload(payload)


def load_mlp_surrogate(path: str | Path) -> MLPSteadyStateSurrogate:
    """Load an MLP surrogate from a model directory or JSON artifact."""

    payload = _read_model_payload(path)
    if not str(payload.get("model_type", "")).startswith("mlp"):
        raise TypeError("model artifact is not an MLP surrogate")
    return _mlp_model_from_payload(payload)


def load_surrogate_model(
    path: str | Path,
) -> LinearSteadyStateSurrogate | MLPSteadyStateSurrogate:
    """Load any built-in HetKin surrogate artifact."""

    payload = _read_model_payload(path)
    model_type = str(payload.get("model_type", "linear_steady_state_surrogate"))
    if model_type.startswith("mlp"):
        return _mlp_model_from_payload(payload)
    return _linear_model_from_payload(payload)


def _linear_model_to_payload(model: LinearSteadyStateSurrogate) -> dict[str, Any]:
    return {
        "kind": "hetkin_ml_model",
        "schema_version": ML_MODEL_SCHEMA_VERSION,
        "model_id": model.model_id,
        "model_type": model.model_type,
        "backend": "numpy",
        "feature_names": list(model.feature_names),
        "target_names": list(model.target_names),
        "coefficients": [list(row) for row in model.coefficients],
        "intercepts": list(model.intercepts),
        "feature_means": list(model.feature_means),
        "feature_scales": list(model.feature_scales),
        "feature_normalizer": model.feature_normalizer.to_payload(),
        "target_transform": (
            model.target_transform.to_payload() if model.target_transform is not None else None
        ),
        "target_residual_std": list(model.target_residual_std),
        "feature_ranges": {
            name: [bounds[0], bounds[1]] for name, bounds in model.feature_ranges.items()
        },
        "coverage_transform": (
            model.coverage_transform.to_payload() if model.coverage_transform is not None else None
        ),
        "training_data_hash": model.training_data_hash,
        "validation_status": "ml-trained-local",
    }


def _linear_model_from_payload(payload: Mapping[str, Any]) -> LinearSteadyStateSurrogate:
    target_names = tuple(str(name) for name in payload["target_names"])
    target_transform = (
        TargetTransform.from_payload(payload["target_transform"])
        if payload.get("target_transform") is not None
        else None
    )
    return LinearSteadyStateSurrogate(
        feature_names=tuple(str(name) for name in payload["feature_names"]),
        target_names=target_names,
        coefficients=tuple(tuple(float(value) for value in row) for row in payload["coefficients"]),
        intercepts=tuple(float(value) for value in payload["intercepts"]),
        feature_means=tuple(float(value) for value in payload["feature_means"]),
        feature_scales=tuple(float(value) for value in payload["feature_scales"]),
        target_residual_std=tuple(float(value) for value in payload["target_residual_std"]),
        feature_ranges={
            str(name): (float(bounds[0]), float(bounds[1]))
            for name, bounds in dict(payload["feature_ranges"]).items()
        },
        training_data_hash=str(payload["training_data_hash"]),
        model_id=str(payload.get("model_id", "steady_surrogate_linear")),
        model_type=str(payload.get("model_type", "linear_steady_state_surrogate")),
        target_transform=target_transform,
        coverage_transform=CoverageGroupTransform.from_payload(payload.get("coverage_transform")),
    )


def _mlp_model_from_payload(payload: Mapping[str, Any]) -> MLPSteadyStateSurrogate:
    return MLPSteadyStateSurrogate(
        feature_names=tuple(str(name) for name in payload["feature_names"]),
        target_names=tuple(str(name) for name in payload["target_names"]),
        hidden_weights=tuple(
            tuple(float(value) for value in row) for row in payload["hidden_weights"]
        ),
        hidden_biases=tuple(float(value) for value in payload["hidden_biases"]),
        output_weights=tuple(
            tuple(float(value) for value in row) for row in payload["output_weights"]
        ),
        output_biases=tuple(float(value) for value in payload["output_biases"]),
        feature_normalizer=FeatureNormalizer.from_payload(payload["feature_normalizer"]),
        target_transform=TargetTransform.from_payload(payload["target_transform"]),
        target_residual_std=tuple(float(value) for value in payload["target_residual_std"]),
        feature_ranges={
            str(name): (float(bounds[0]), float(bounds[1]))
            for name, bounds in dict(payload["feature_ranges"]).items()
        },
        training_data_hash=str(payload["training_data_hash"]),
        model_id=str(payload.get("model_id", "steady_surrogate_mlp")),
        model_type=str(payload.get("model_type", "mlp_steady_state_surrogate")),
        activation=_coerce_activation(payload.get("activation", "tanh")),
        coverage_transform=CoverageGroupTransform.from_payload(payload.get("coverage_transform")),
        training_loss=tuple(float(value) for value in payload.get("training_loss", ())),
    )


def _read_model_payload(path: str | Path) -> dict[str, Any]:
    model_path = Path(path)
    if model_path.is_dir():
        model_path = model_path / "model.json"
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"model artifact at {model_path} must be a mapping")
    return payload


def _mapping_from_row(names: tuple[str, ...], row: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(names, row.tolist(), strict=True)}


def _physical_residual_std(
    y: np.ndarray,
    transformed_prediction: np.ndarray,
    transform: TargetTransform,
    coverage_transform: CoverageGroupTransform | None,
) -> np.ndarray:
    physical_prediction = transform.inverse(transformed_prediction)
    if coverage_transform is not None:
        physical_prediction = coverage_transform.apply_matrix(physical_prediction, transform.names)
    residuals = y - physical_prediction
    return np.asarray(residuals.std(axis=0), dtype=float)


def _as_2d(values: np.ndarray, *, expected_width: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional")
    if array.shape[1] != expected_width:
        raise ValueError(f"{name} width must be {expected_width}, got {array.shape[1]}")
    return array


def _transform_target_column(
    values: np.ndarray,
    mode: TargetTransformName,
    eps: float,
) -> np.ndarray:
    if mode == "identity":
        return np.asarray(values, dtype=float)
    if mode == "signed_log1p":
        return np.asarray(np.sign(values) * np.log1p(np.abs(values)), dtype=float)
    if mode == "log_rate":
        return np.asarray(np.log(np.clip(values, eps, None)), dtype=float)
    raise ValueError(f"unknown target transform: {mode}")


def _inverse_target_column(
    values: np.ndarray,
    mode: TargetTransformName,
    eps: float,
) -> np.ndarray:
    if mode == "identity":
        return np.asarray(values, dtype=float)
    if mode == "signed_log1p":
        return np.asarray(np.sign(values) * np.expm1(np.abs(values)), dtype=float)
    if mode == "log_rate":
        return np.asarray(np.exp(np.clip(values, -700.0, 700.0)), dtype=float)
    raise ValueError(f"unknown target transform: {mode}")


def _is_log_rate_target(name: str) -> bool:
    text = name.lower()
    return text.startswith(("net_rates.", "tof", "rate.", "rates.")) or ".rate" in text


def _coverage_site_name(name: str) -> str | None:
    prefix = "surface_coverages."
    if not name.startswith(prefix):
        return None
    species = name[len(prefix) :]
    if "@" in species:
        return species.rsplit("@", 1)[-1]
    if "*" in species:
        return "*"
    return "default"


def _apply_activation(values: np.ndarray, activation: ActivationName) -> np.ndarray:
    if activation == "tanh":
        return np.asarray(np.tanh(values), dtype=float)
    if activation == "relu":
        return np.asarray(np.maximum(values, 0.0), dtype=float)
    raise ValueError(f"unknown activation: {activation}")


def _activation_derivative(
    hidden_linear: np.ndarray,
    hidden: np.ndarray,
    activation: ActivationName,
) -> np.ndarray:
    if activation == "tanh":
        return np.asarray(1.0 - hidden * hidden, dtype=float)
    if activation == "relu":
        return (hidden_linear > 0.0).astype(float)
    raise ValueError(f"unknown activation: {activation}")


def _coerce_target_transform(value: object) -> TargetTransformName:
    text = str(value)
    if text in {"identity", "signed_log1p", "log_rate"}:
        return cast(TargetTransformName, text)
    raise ValueError(f"unknown target transform: {text}")


def _coerce_coverage_transform(value: object) -> CoverageTransformName:
    text = str(value)
    if text in {"none", "site_sum"}:
        return cast(CoverageTransformName, text)
    raise ValueError(f"unknown coverage transform: {text}")


def _coerce_activation(value: object) -> ActivationName:
    text = str(value)
    if text in {"tanh", "relu"}:
        return cast(ActivationName, text)
    raise ValueError(f"unknown activation: {text}")


__all__ = [
    "CoverageGroupTransform",
    "EnsembleSteadyStateSurrogate",
    "FeatureNormalizer",
    "LinearSteadyStateSurrogate",
    "MLPSteadyStateSurrogate",
    "TargetTransform",
    "load_linear_surrogate",
    "load_mlp_surrogate",
    "load_surrogate_model",
    "rows_to_matrices",
    "train_linear_surrogate",
    "train_mlp_ensemble",
    "train_mlp_surrogate",
    "write_linear_surrogate",
    "write_mlp_surrogate",
]
