#!/usr/bin/env python3
"""Solver-assistant helpers for optional HetKin ML workflows.

These utilities can propose initial guesses or diagnostics, but they never
replace canonical ``hetkin run`` solver outputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from .constraints import (
    ConstraintViolation,
    PhysicsConstraintReport,
    normalize_site_coverages,
    softmax_by_site_group,
    validate_coverage_constraints,
)
from .features import coerce_finite_float, coerce_integer, coerce_string_tuple

ASSISTANT_ARTIFACT_SCHEMA_VERSION = "hetkin.ml.assistant.v1"
ADVISORY_SOURCE = "ml_solver_assistant_advisory_not_hetkin_run"


@dataclass(frozen=True, slots=True)
class CoverageInitNet:
    """Transparent coverage-initialization model with site-wise normalization."""

    species: tuple[str, ...]
    site_groups: Mapping[str, str]
    weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    intercepts: Mapping[str, float] = field(default_factory=dict)
    site_inventories: Mapping[str, float] = field(default_factory=dict)
    feature_names: tuple[str, ...] = ()
    model_id: str = "coverage_init_net"
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    advisory_only: bool = True

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        species: Sequence[str] | None = None,
        site_groups: Mapping[str, str] | None = None,
        feature_names: Sequence[str] | None = None,
        site_inventories: Mapping[str, float] | None = None,
        model_id: str = "coverage_init_net",
        training_data_hash: str = "untracked",
    ) -> CoverageInitNet:
        """Fit a deterministic log-coverage linear advisory model."""

        species_names = tuple(str(name) for name in (species or _coverage_species(rows) or ("*",)))
        features = _infer_feature_names(rows, feature_names)
        groups = _site_groups_for_species(species_names, site_groups)
        inventories = _float_mapping(site_inventories or {})
        weights: dict[str, dict[str, float]] = {}
        intercepts: dict[str, float] = {}
        for species_name in species_names:
            xs: list[dict[str, float]] = []
            ys: list[float] = []
            site_group = groups[species_name]
            inventory = max(1.0e-300, inventories.get(site_group, 1.0))
            for row in rows:
                target = _target_value(row, species_name)
                if target is None:
                    continue
                xs.append(_row_features(row))
                share = max(1.0e-12, min(1.0, float(target) / inventory))
                ys.append(math.log(share))
            intercept, fitted = _fit_centered_linear(xs, ys, features)
            intercepts[species_name] = intercept
            weights[species_name] = fitted
        return cls(
            species=species_names,
            site_groups=groups,
            weights=weights,
            intercepts=intercepts,
            site_inventories=inventories,
            feature_names=features,
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def logits(self, features: Mapping[str, float]) -> dict[str, float]:
        """Return raw coverage logits from scalar features."""

        output: dict[str, float] = {}
        for species_name in self.species:
            value = float(self.intercepts.get(species_name, 0.0))
            for feature_name, weight in self.weights.get(species_name, {}).items():
                value += float(weight) * float(features.get(feature_name, 0.0))
            output[species_name] = value if math.isfinite(value) else 0.0
        return output

    def predict_initial_coverages(self, features: Mapping[str, float]) -> dict[str, float]:
        """Return non-negative, site-normalized initial coverages."""

        groups = {species: self.site_groups[species] for species in self.species}
        return softmax_by_site_group(
            self.logits(features),
            groups,
            site_inventories=self.site_inventories,
        )

    def predict(self, features: Mapping[str, float]) -> dict[str, object]:
        """Return an advisory-only initial-coverage prediction artifact."""

        coverages = self.predict_initial_coverages(features)
        report = validate_coverage_constraints(
            coverages,
            self.site_groups,
            site_inventories=self.site_inventories,
        )
        return {
            "schema_version": ASSISTANT_ARTIFACT_SCHEMA_VERSION,
            "model_id": self.model_id,
            "task": "coverage_init",
            "source": ADVISORY_SOURCE,
            "advisory_only": True,
            "mutates_solver_result": False,
            "prediction": {"initial_coverages": coverages},
            "warnings": list(report.warnings),
            "fallback_recommendation": "run_hetkin_physics_solver_if_advisory_is_rejected",
        }

    def validate(self) -> PhysicsConstraintReport:
        """Validate the serialized model contract and coverage projection."""

        violations: list[ConstraintViolation] = []
        if not self.advisory_only:
            violations.append(
                ConstraintViolation(
                    "assistant_not_advisory_only", "assistant must be advisory-only"
                )
            )
        missing = [species for species in self.species if species not in self.site_groups]
        if missing:
            violations.append(
                ConstraintViolation(
                    "coverage_species_missing_site_group",
                    f"species missing site groups: {', '.join(missing)}",
                )
            )
        _append_finite_mapping_violations(violations, self.intercepts, "assistant_intercept")
        for species_name, feature_weights in self.weights.items():
            _append_finite_mapping_violations(
                violations,
                feature_weights,
                f"assistant_weight:{species_name}",
            )
        for site_group, inventory in self.site_inventories.items():
            if not math.isfinite(float(inventory)) or float(inventory) <= 0.0:
                violations.append(
                    ConstraintViolation(
                        "assistant_site_inventory_invalid",
                        f"{site_group} inventory must be finite and positive",
                    )
                )
        if not violations and self.species:
            projection_report = validate_coverage_constraints(
                self.predict_initial_coverages({}),
                self.site_groups,
                site_inventories=self.site_inventories,
            )
            violations.extend(projection_report.violations)
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Serialize the advisory initial-coverage model."""

        return {
            "schema_version": ASSISTANT_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_solver_assistant_model",
            "task": "coverage_init",
            "model_type": "coverage_init_linear_softmax",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "advisory_only": self.advisory_only,
            "species": list(self.species),
            "site_groups": dict(self.site_groups),
            "weights": _nested_float_mapping(self.weights),
            "intercepts": _float_mapping(self.intercepts),
            "site_inventories": _float_mapping(self.site_inventories),
            "feature_names": list(self.feature_names),
            "boundary": "advisory-only initial coverage proposal; does not change hetkin run",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> CoverageInitNet:
        """Load a coverage-initialization model from a serialized payload."""

        species = coerce_string_tuple(payload.get("species"))
        return cls(
            species=species,
            site_groups=_string_mapping(payload.get("site_groups", {})),
            weights=_nested_float_mapping(payload.get("weights", {})),
            intercepts=_float_mapping(payload.get("intercepts", {})),
            site_inventories=_float_mapping(payload.get("site_inventories", {})),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            model_id=str(payload.get("model_id", "coverage_init_net")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            advisory_only=bool(payload.get("advisory_only", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the assistant model artifact and return the JSON path."""

        return _write_json(self.to_payload(), _artifact_path(path, "assistant_model.json"))

    @classmethod
    def load(cls, path: str | Path) -> CoverageInitNet:
        """Load a coverage-initialization model artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "assistant_model.json")))


def merge_initial_guess(
    predicted_coverages: Mapping[str, float],
    *,
    fallback_coverages: Mapping[str, float] | None = None,
    site_groups: Mapping[str, str],
    site_inventories: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Merge ML-predicted and fallback coverages, then re-normalize."""

    merged = dict(fallback_coverages or {})
    merged.update({str(key): float(value) for key, value in predicted_coverages.items()})
    return normalize_site_coverages(
        merged,
        site_groups,
        site_inventories=site_inventories,
    )


@dataclass(frozen=True, slots=True)
class DiagnosticPrediction:
    """Compact solver-assistant diagnostic payload."""

    label: str
    score: float
    reasons: tuple[str, ...] = ()
    source: str = "ml_solver_assistant"
    advisory_only: bool = True
    mutates_solver_result: bool = False
    fallback_recommendation: str = "treat_hetkin_physics_solver_as_authoritative"

    def to_payload(self) -> dict[str, object]:
        """Return a deterministic advisory payload for doctor/report integration."""

        return {
            "label": self.label,
            "score": self.score,
            "reasons": list(self.reasons),
            "source": self.source,
            "advisory_only": self.advisory_only,
            "mutates_solver_result": self.mutates_solver_result,
            "fallback_recommendation": self.fallback_recommendation,
        }


@dataclass(frozen=True, slots=True)
class ConvergenceClassifier:
    """Rule-based convergence helper suitable for later ML replacement."""

    residual_tolerance: float = 1.0e-8
    stiffness_threshold: float = 1.0e6
    max_iterations: int = 100
    ood_threshold: float = 1.0
    model_id: str = "convergence_classifier"
    feature_names: tuple[str, ...] = (
        "residual_norm",
        "iterations",
        "stiffness_index",
        "domain_score",
    )
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    advisory_only: bool = True

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        model_id: str = "convergence_classifier",
        training_data_hash: str = "untracked",
    ) -> ConvergenceClassifier:
        """Calibrate deterministic thresholds from solver-history rows."""

        all_features = [_row_features(row) for row in rows]
        converged = [
            _row_features(row)
            for row in rows
            if str(row.get("status", row.get("label", "converged"))).lower()
            in {"converged", "passed", "success", "likely_converged"}
        ]
        basis = converged or all_features
        residuals = [item["residual_norm"] for item in basis if "residual_norm" in item]
        iterations = [item["iterations"] for item in basis if "iterations" in item]
        stiffness = [item["stiffness_index"] for item in basis if "stiffness_index" in item]
        domain_scores = [item["domain_score"] for item in all_features if "domain_score" in item]
        return cls(
            residual_tolerance=max(1.0e-12, _max_or_default(residuals, 1.0e-8)),
            stiffness_threshold=max(1.0, _max_or_default(stiffness, 1.0e6)),
            max_iterations=max(1, int(math.ceil(_max_or_default(iterations, 100.0)))),
            ood_threshold=max(1.0e-12, _max_or_default(domain_scores, 1.0)),
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def predict(self, features: Mapping[str, float]) -> DiagnosticPrediction:
        """Predict convergence risk from scalar solver features."""

        reasons: list[str] = []
        residual = float(features.get("residual_norm", 0.0))
        iterations = float(features.get("iterations", 0.0))
        stiffness = float(features.get("stiffness_index", 0.0))
        ood_score = float(features.get("domain_score", 0.0))
        if residual > self.residual_tolerance:
            reasons.append("residual_norm_above_tolerance")
        if iterations > self.max_iterations:
            reasons.append("iteration_budget_exceeded")
        if stiffness > self.stiffness_threshold:
            reasons.append("stiff_ode_or_jacobian")
        if ood_score > self.ood_threshold:
            reasons.append("ood_condition")
        if not reasons:
            return DiagnosticPrediction("likely_converged", 1.0, ())
        score = min(1.0, 0.25 * len(reasons) + min(0.5, ood_score / max(self.ood_threshold, 1.0)))
        return DiagnosticPrediction("convergence_risk", score, tuple(reasons))

    def validate(self) -> PhysicsConstraintReport:
        """Validate classifier thresholds and advisory-only status."""

        violations: list[ConstraintViolation] = []
        _append_positive_threshold_violations(
            violations,
            {
                "residual_tolerance": self.residual_tolerance,
                "stiffness_threshold": self.stiffness_threshold,
                "max_iterations": float(self.max_iterations),
                "ood_threshold": self.ood_threshold,
            },
        )
        if not self.advisory_only:
            violations.append(
                ConstraintViolation(
                    "assistant_not_advisory_only", "classifier must be advisory-only"
                )
            )
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Serialize classifier thresholds for advisory artifacts."""

        return {
            "schema_version": ASSISTANT_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_solver_assistant_model",
            "task": "convergence_classifier",
            "model_type": "threshold_convergence_classifier",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "advisory_only": self.advisory_only,
            "feature_names": list(self.feature_names),
            "residual_tolerance": self.residual_tolerance,
            "stiffness_threshold": self.stiffness_threshold,
            "max_iterations": self.max_iterations,
            "ood_threshold": self.ood_threshold,
            "boundary": "advisory-only convergence risk model; does not change solver results",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ConvergenceClassifier:
        """Load classifier thresholds from an artifact payload."""

        return cls(
            residual_tolerance=coerce_finite_float(
                payload.get("residual_tolerance"), default=1.0e-8
            ),
            stiffness_threshold=coerce_finite_float(
                payload.get("stiffness_threshold"), default=1.0e6
            ),
            max_iterations=coerce_integer(payload.get("max_iterations"), default=100),
            ood_threshold=coerce_finite_float(payload.get("ood_threshold"), default=1.0),
            model_id=str(payload.get("model_id", "convergence_classifier")),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            advisory_only=bool(payload.get("advisory_only", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the classifier artifact and return the JSON path."""

        return _write_json(self.to_payload(), _artifact_path(path, "convergence_classifier.json"))

    @classmethod
    def load(cls, path: str | Path) -> ConvergenceClassifier:
        """Load a convergence classifier artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "convergence_classifier.json")))


@dataclass(frozen=True, slots=True)
class FailureClassifier:
    """Rule-based failure classifier for solver-assistant diagnostics."""

    all_zero_rate_threshold: float = 1.0e-300
    negative_coverage_tolerance: float = 1.0e-12
    model_id: str = "failure_classifier"
    feature_names: tuple[str, ...] = (
        "unknown_species_count",
        "missing_kinetics_count",
        "min_initial_coverage",
        "max_abs_rate",
        "unsupported_import_field_count",
        "domain_score",
    )
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    advisory_only: bool = True

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        model_id: str = "failure_classifier",
        training_data_hash: str = "untracked",
    ) -> FailureClassifier:
        """Calibrate deterministic failure thresholds from diagnostic rows."""

        features = [_row_features(row) for row in rows]
        positive_rates = [
            item["max_abs_rate"] for item in features if float(item.get("max_abs_rate", 0.0)) > 0.0
        ]
        negative_coverages = [
            abs(item["min_initial_coverage"])
            for item in features
            if float(item.get("min_initial_coverage", 0.0)) < 0.0
        ]
        rate_threshold = min(positive_rates) * 1.0e-6 if positive_rates else 1.0e-300
        coverage_tolerance = max(1.0e-12, max(negative_coverages, default=0.0) * 1.0e-6)
        return cls(
            all_zero_rate_threshold=max(1.0e-300, rate_threshold),
            negative_coverage_tolerance=coverage_tolerance,
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def predict(self, features: Mapping[str, float]) -> DiagnosticPrediction:
        """Classify likely HetKin setup/runtime failure causes."""

        if float(features.get("unknown_species_count", 0.0)) > 0.0:
            return DiagnosticPrediction("unknown_species", 1.0, ("unknown_species_count_positive",))
        if float(features.get("missing_kinetics_count", 0.0)) > 0.0:
            return DiagnosticPrediction(
                "missing_kinetics", 1.0, ("missing_kinetics_count_positive",)
            )
        if float(features.get("min_initial_coverage", 0.0)) < -self.negative_coverage_tolerance:
            return DiagnosticPrediction("bad_initial_coverage", 1.0, ("negative_initial_coverage",))
        if float(features.get("max_abs_rate", 1.0)) <= self.all_zero_rate_threshold:
            return DiagnosticPrediction("all_zero_rates", 0.9, ("max_abs_rate_near_zero",))
        if float(features.get("unsupported_import_field_count", 0.0)) > 0.0:
            return DiagnosticPrediction(
                "unsupported_import_field",
                0.8,
                ("unsupported_import_field_count_positive",),
            )
        if float(features.get("domain_score", 0.0)) > 1.0:
            return DiagnosticPrediction(
                "ood_condition", 0.8, ("domain_score_above_training_range",)
            )
        return DiagnosticPrediction("no_failure_predicted", 1.0, ())

    def validate(self) -> PhysicsConstraintReport:
        """Validate classifier thresholds and advisory-only status."""

        violations: list[ConstraintViolation] = []
        _append_positive_threshold_violations(
            violations,
            {
                "all_zero_rate_threshold": self.all_zero_rate_threshold,
                "negative_coverage_tolerance": self.negative_coverage_tolerance,
            },
        )
        if not self.advisory_only:
            violations.append(
                ConstraintViolation(
                    "assistant_not_advisory_only", "classifier must be advisory-only"
                )
            )
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Serialize failure-classifier thresholds for doctor advisory use."""

        return {
            "schema_version": ASSISTANT_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_solver_assistant_model",
            "task": "failure_classifier",
            "model_type": "threshold_failure_classifier",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "advisory_only": self.advisory_only,
            "feature_names": list(self.feature_names),
            "all_zero_rate_threshold": self.all_zero_rate_threshold,
            "negative_coverage_tolerance": self.negative_coverage_tolerance,
            "boundary": "advisory-only failure hint; does not alter doctor facts",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> FailureClassifier:
        """Load classifier thresholds from an artifact payload."""

        return cls(
            all_zero_rate_threshold=coerce_finite_float(
                payload.get("all_zero_rate_threshold"), default=1.0e-300
            ),
            negative_coverage_tolerance=coerce_finite_float(
                payload.get("negative_coverage_tolerance"), default=1.0e-12
            ),
            model_id=str(payload.get("model_id", "failure_classifier")),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            advisory_only=bool(payload.get("advisory_only", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the classifier artifact and return the JSON path."""

        return _write_json(self.to_payload(), _artifact_path(path, "failure_classifier.json"))

    @classmethod
    def load(cls, path: str | Path) -> FailureClassifier:
        """Load a failure classifier artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "failure_classifier.json")))


def train_coverage_init_model(
    rows: list[Mapping[str, object]],
    *,
    species: tuple[str, ...] | None = None,
) -> CoverageInitNet:
    """Fit a transparent coverage-init model from dataset rows."""

    return CoverageInitNet.train(rows, species=species)


def write_solver_assistant_artifact(
    model: CoverageInitNet | ConvergenceClassifier | FailureClassifier,
    output_dir: str | Path,
    *,
    model_id: str,
    training_data_hash: str | None = None,
) -> Path:
    """Write one advisory solver-assistant artifact."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = model.to_payload()
    payload.update(
        {
            "model_id": model_id,
            "training_data_hash": training_data_hash,
            "validation_status": "ml-trained-local",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    path = output / "assistant_model.json"
    _write_json(payload, path)
    (output / "assistant_card.md").write_text(_assistant_card(payload), encoding="utf-8")
    return path


def load_solver_assistant_artifact(
    path: str | Path,
) -> CoverageInitNet | ConvergenceClassifier | FailureClassifier:
    """Load a solver-assistant model from a JSON artifact."""

    payload = _read_json(Path(path))
    task = str(payload.get("task", ""))
    if task == "coverage_init":
        return CoverageInitNet.from_payload(payload)
    if task == "convergence_classifier":
        return ConvergenceClassifier.from_payload(payload)
    if task == "failure_classifier":
        return FailureClassifier.from_payload(payload)
    raise ValueError(f"unknown solver assistant task: {task}")


def build_doctor_ml_advisory(
    predictions: Iterable[DiagnosticPrediction],
    *,
    source: str = "ml_advisory_only_not_hetkin_doctor_fact",
) -> dict[str, object]:
    """Build an advisory-only payload that cannot replace doctor facts."""

    return {
        "schema_version": ASSISTANT_ARTIFACT_SCHEMA_VERSION,
        "kind": "hetkin_ml_doctor_advisory",
        "source": source,
        "advisory_only": True,
        "mutates_solver_result": False,
        "boundary": "advisory-only; does not alter doctor facts, solver status, or result.json",
        "predictions": [prediction.to_payload() for prediction in predictions],
        "fallback_recommendation": "treat_hetkin_doctor_and_physics_solver_as_authoritative",
    }


def doctor_ml_advisory(features: Mapping[str, float]) -> dict[str, object]:
    """Return deterministic ML advisory diagnostics for ``hetkin doctor`` payloads."""

    convergence = ConvergenceClassifier().predict(features)
    failure = FailureClassifier().predict(features)
    return build_doctor_ml_advisory((convergence, failure))


def _coverage_species(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    species: set[str] = set()
    for row in rows:
        targets = row.get("targets")
        if not isinstance(targets, Mapping):
            continue
        for name in targets:
            text = str(name)
            if text.startswith("surface_coverages."):
                species.add(text.removeprefix("surface_coverages."))
    return tuple(sorted(species))


def _site_groups_for_species(
    species: Sequence[str],
    site_groups: Mapping[str, str] | None,
) -> dict[str, str]:
    explicit = _string_mapping(site_groups or {})
    return {str(name): explicit.get(str(name), "default_site") for name in species}


def _row_features(row: Mapping[str, Any]) -> dict[str, float]:
    features = row.get("features", row)
    if not isinstance(features, Mapping):
        return {}
    output: dict[str, float] = {}
    for key, value in features.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            output[str(key)] = numeric
    return output


def _target_value(row: Mapping[str, Any], species_name: str) -> float | None:
    containers = (row.get("targets"), row.get("coverages"), row)
    keys = (species_name, f"surface_coverages.{species_name}", f"coverage.{species_name}")
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            value = container.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric = float(value)
            if math.isfinite(numeric):
                return numeric
    return None


def _infer_feature_names(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if feature_names is not None:
        return tuple(str(name) for name in feature_names)
    names: set[str] = set()
    for row in rows:
        names.update(_row_features(row))
    return tuple(sorted(names))


def _fit_centered_linear(
    rows: Sequence[Mapping[str, float]],
    targets: Sequence[float],
    feature_names: Sequence[str],
) -> tuple[float, dict[str, float]]:
    if not rows or not targets:
        return 0.0, {str(name): 0.0 for name in feature_names}
    target_mean = sum(targets) / len(targets)
    feature_means = {
        str(name): sum(float(row.get(name, 0.0)) for row in rows) / len(rows)
        for name in feature_names
    }
    weights: dict[str, float] = {}
    for feature_name in feature_names:
        centered_x = [
            float(row.get(feature_name, 0.0)) - feature_means[str(feature_name)] for row in rows
        ]
        centered_y = [float(value) - target_mean for value in targets]
        variance = sum(value * value for value in centered_x)
        if variance <= 0.0:
            weights[str(feature_name)] = 0.0
            continue
        covariance = sum(
            x_value * y_value for x_value, y_value in zip(centered_x, centered_y, strict=True)
        )
        weights[str(feature_name)] = _clip(covariance / variance, -5.0, 5.0)
    intercept = target_mean - sum(weights[name] * feature_means[name] for name in weights)
    return float(intercept), weights


def _clip(value: float, lower: float, upper: float) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return min(float(upper), max(float(lower), float(value)))


def _max_or_default(values: Sequence[float], default: float) -> float:
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    return max(finite_values) if finite_values else float(default)


def _append_finite_mapping_violations(
    violations: list[ConstraintViolation],
    values: Mapping[str, float],
    prefix: str,
) -> None:
    for name, value in values.items():
        if not math.isfinite(float(value)):
            violations.append(
                ConstraintViolation(f"{prefix}_nonfinite", f"{name} value is not finite")
            )


def _append_positive_threshold_violations(
    violations: list[ConstraintViolation],
    thresholds: Mapping[str, float],
) -> None:
    for name, value in thresholds.items():
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0.0:
            violations.append(
                ConstraintViolation(
                    "assistant_threshold_invalid",
                    f"{name} must be finite and positive",
                )
            )


def _artifact_path(path: str | Path, default_name: str) -> Path:
    candidate = Path(path)
    if candidate.suffix == ".json":
        return candidate
    return candidate / default_name


def _write_json(payload: Mapping[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return payload


def _float_mapping(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): float(item)
        for key, item in value.items()
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    }


def _nested_float_mapping(value: object) -> dict[str, dict[str, float]]:
    if not isinstance(value, Mapping):
        return {}
    output: dict[str, dict[str, float]] = {}
    for key, inner in value.items():
        output[str(key)] = _float_mapping(inner)
    return output


def _string_mapping(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def _assistant_card(payload: Mapping[str, object]) -> str:
    return (
        "# HetKin ML Solver Assistant Card\n\n"
        f"- Model id: `{payload.get('model_id')}`\n"
        f"- Task: `{payload.get('task')}`\n"
        f"- Validation status: `{payload.get('validation_status')}`\n\n"
        "This artifact is advisory-only. It can suggest initial coverages or diagnostic "
        "labels, but it does not replace `hetkin run`, change solver results, or write "
        "canonical `result.json`.\n"
    )


__all__ = [
    "ADVISORY_SOURCE",
    "ASSISTANT_ARTIFACT_SCHEMA_VERSION",
    "ConvergenceClassifier",
    "CoverageInitNet",
    "DiagnosticPrediction",
    "FailureClassifier",
    "build_doctor_ml_advisory",
    "doctor_ml_advisory",
    "load_solver_assistant_artifact",
    "merge_initial_guess",
    "train_coverage_init_model",
    "write_solver_assistant_artifact",
]
