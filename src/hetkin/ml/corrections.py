#!/usr/bin/env python3
"""Lightweight ML correction models for physics-first HetKin workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from .constraints import (
    BOLTZMANN_EV_PER_K,
    ConstraintViolation,
    PhysicsConstraintReport,
    guarded_event_rate,
    positive_rate,
    validate_electrochem_bounds,
)
from .features import coerce_finite_float, coerce_integer, coerce_string_tuple

CORRECTION_ARTIFACT_SCHEMA_VERSION = "hetkin.ml.correction.v1"
CORRECTION_SOURCE = "ml_correction_guarded_not_canonical_kinetics"


def _linear_response(
    features: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    intercept: float = 0.0,
) -> float:
    value = float(intercept)
    for name, weight in weights.items():
        value += float(weight) * float(features.get(name, 0.0))
    return value if math.isfinite(value) else 0.0


def _clip_abs(value: float, max_abs: float | None) -> float:
    numeric = float(value)
    if max_abs is None:
        return numeric
    bound = abs(float(max_abs))
    return min(bound, max(-bound, numeric))


@dataclass(frozen=True, slots=True)
class BarrierDeltaNet:
    """Deterministic barrier delta model.

    This small model is intentionally a transparent linear correction. It is
    useful for tests and artifact contracts without introducing a hidden solver
    or a heavy neural-network dependency.
    """

    reaction_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    intercepts_ev: Mapping[str, float] = field(default_factory=dict)
    max_abs_delta_ev: float = 1.0
    feature_names: tuple[str, ...] = ()
    model_id: str = "barrier_delta_net"
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    guarded_correction: bool = True

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        reaction_ids: Sequence[str] | None = None,
        feature_names: Sequence[str] | None = None,
        max_abs_delta_ev: float = 1.0,
        model_id: str = "barrier_delta_net",
        training_data_hash: str = "untracked",
    ) -> BarrierDeltaNet:
        """Fit deterministic linear barrier-delta models from rows."""

        reactions = tuple(str(value) for value in (reaction_ids or _reaction_ids(rows)))
        features = _infer_feature_names(rows, feature_names)
        weights: dict[str, dict[str, float]] = {}
        intercepts: dict[str, float] = {}
        for reaction in reactions:
            xs, ys = _rows_for_target(rows, reaction, ("delta_ea_ev", "barrier_delta_ev"))
            intercept, fitted = _fit_centered_linear(xs, ys, features)
            intercepts[reaction] = _clip_abs(intercept, max_abs_delta_ev)
            weights[reaction] = fitted
        return cls(
            reaction_weights=weights,
            intercepts_ev=intercepts,
            max_abs_delta_ev=max_abs_delta_ev,
            feature_names=features,
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def predict_delta_ea(self, reaction: str, features: Mapping[str, float]) -> float:
        """Return bounded ``delta Ea`` in eV for one reaction."""

        raw = _linear_response(
            features,
            self.reaction_weights.get(reaction, {}),
            intercept=float(self.intercepts_ev.get(reaction, 0.0)),
        )
        return _clip_abs(raw, self.max_abs_delta_ev)

    def predict(self, reaction: str, features: Mapping[str, float]) -> dict[str, object]:
        """Return a guarded correction payload for one reaction."""

        delta = self.predict_delta_ea(reaction, features)
        report = self.validate()
        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "model_id": self.model_id,
            "task": "barrier_delta",
            "source": CORRECTION_SOURCE,
            "guarded_correction": True,
            "mutates_canonical_kinetics": False,
            "reaction_id": str(reaction),
            "prediction": {"delta_ea_ev": delta},
            "warnings": list(report.warnings),
            "fallback_recommendation": "use_uncorrected_physical_barrier_when_guard_fails",
        }

    def corrected_barrier(
        self,
        reaction: str,
        base_barrier_ev: float,
        features: Mapping[str, float],
        *,
        floor_ev: float = 0.0,
    ) -> float:
        """Apply ``Ea_final = Ea_base + delta_Ea`` with a non-negative floor."""

        return max(
            float(floor_ev), float(base_barrier_ev) + self.predict_delta_ea(reaction, features)
        )

    def corrected_rate(
        self,
        reaction: str,
        base_rate: float,
        features: Mapping[str, float],
        *,
        temperature_k: float,
        event_is_legal: bool = True,
    ) -> float:
        """Apply Arrhenius-style correction to a positive base rate."""

        kbt = BOLTZMANN_EV_PER_K * float(temperature_k)
        if kbt <= 0.0:
            raise ValueError("temperature_k must be positive")
        delta = self.predict_delta_ea(reaction, features)
        return guarded_event_rate(
            event_is_legal=event_is_legal,
            base_rate=positive_rate(base_rate),
            log_rate_correction=-delta / kbt,
        )

    def validate(self) -> PhysicsConstraintReport:
        """Validate correction contract and finite weights."""

        violations = _base_correction_violations(
            max_abs_value=self.max_abs_delta_ev,
            guarded_correction=self.guarded_correction,
        )
        for reaction, weights in self.reaction_weights.items():
            _append_finite_mapping_violations(violations, weights, f"barrier_weight:{reaction}")
        _append_finite_mapping_violations(violations, self.intercepts_ev, "barrier_intercept")
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Return a deterministic JSON-ready artifact payload."""

        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_correction_model",
            "task": "barrier_delta",
            "model_type": "linear_barrier_delta",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "guarded_correction": self.guarded_correction,
            "feature_names": list(self.feature_names),
            "reaction_weights": _nested_float_mapping(self.reaction_weights),
            "intercepts_ev": _float_mapping(self.intercepts_ev),
            "max_abs_delta_ev": self.max_abs_delta_ev,
            "boundary": "guarded ML delta; does not replace canonical physical kinetics",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> BarrierDeltaNet:
        """Build a model from a JSON-ready artifact payload."""

        return cls(
            reaction_weights=_nested_float_mapping(payload.get("reaction_weights", {})),
            intercepts_ev=_float_mapping(payload.get("intercepts_ev", {})),
            max_abs_delta_ev=coerce_finite_float(payload.get("max_abs_delta_ev"), default=1.0),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            model_id=str(payload.get("model_id", "barrier_delta_net")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            guarded_correction=bool(payload.get("guarded_correction", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the correction model artifact and return the JSON path."""

        return _write_json(self.to_payload(), _artifact_path(path, "barrier_delta_model.json"))

    @classmethod
    def load(cls, path: str | Path) -> BarrierDeltaNet:
        """Load a barrier-delta correction artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "barrier_delta_model.json")))


@dataclass(frozen=True, slots=True)
class ThermoDeltaNet:
    """Transparent species free-energy delta model."""

    species_weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    intercepts_ev: Mapping[str, float] = field(default_factory=dict)
    max_abs_delta_ev: float = 2.0
    feature_names: tuple[str, ...] = ()
    model_id: str = "thermo_delta_net"
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    guarded_correction: bool = True

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        species_ids: Sequence[str] | None = None,
        feature_names: Sequence[str] | None = None,
        max_abs_delta_ev: float = 2.0,
        model_id: str = "thermo_delta_net",
        training_data_hash: str = "untracked",
    ) -> ThermoDeltaNet:
        """Fit deterministic linear thermo-delta models from rows."""

        species = tuple(str(value) for value in (species_ids or _species_ids(rows)))
        features = _infer_feature_names(rows, feature_names)
        weights: dict[str, dict[str, float]] = {}
        intercepts: dict[str, float] = {}
        for species_name in species:
            xs, ys = _rows_for_target(rows, species_name, ("delta_g_ev", "thermo_delta_ev"))
            intercept, fitted = _fit_centered_linear(xs, ys, features)
            intercepts[species_name] = _clip_abs(intercept, max_abs_delta_ev)
            weights[species_name] = fitted
        return cls(
            species_weights=weights,
            intercepts_ev=intercepts,
            max_abs_delta_ev=max_abs_delta_ev,
            feature_names=features,
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def predict_delta_g(self, species: str, features: Mapping[str, float]) -> float:
        """Return bounded species free-energy correction in eV."""

        raw = _linear_response(
            features,
            self.species_weights.get(species, {}),
            intercept=float(self.intercepts_ev.get(species, 0.0)),
        )
        return _clip_abs(raw, self.max_abs_delta_ev)

    def predict(self, species: str, features: Mapping[str, float]) -> dict[str, object]:
        """Return a guarded thermo-correction payload for one species."""

        delta = self.predict_delta_g(species, features)
        report = self.validate()
        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "model_id": self.model_id,
            "task": "thermo_delta",
            "source": CORRECTION_SOURCE,
            "guarded_correction": True,
            "mutates_canonical_thermo": False,
            "species": str(species),
            "prediction": {"delta_g_ev": delta},
            "warnings": list(report.warnings),
            "fallback_recommendation": "use_uncorrected_physical_thermo_when_guard_fails",
        }

    def corrected_species_free_energy(
        self,
        species: str,
        base_free_energy_ev: float,
        features: Mapping[str, float],
    ) -> float:
        """Return ``G_base + delta_G`` for one species."""

        return float(base_free_energy_ev) + self.predict_delta_g(species, features)

    def reaction_delta_g(
        self,
        stoichiometry: Mapping[str, float],
        base_species_free_energy_ev: Mapping[str, float],
        features: Mapping[str, float],
    ) -> float:
        """Compute reaction delta-G from corrected species energies."""

        total = 0.0
        for species, coefficient in stoichiometry.items():
            corrected = self.corrected_species_free_energy(
                species,
                float(base_species_free_energy_ev.get(species, 0.0)),
                features,
            )
            total += float(coefficient) * corrected
        return total

    def validate(self) -> PhysicsConstraintReport:
        """Validate correction contract and finite weights."""

        violations = _base_correction_violations(
            max_abs_value=self.max_abs_delta_ev,
            guarded_correction=self.guarded_correction,
        )
        for species, weights in self.species_weights.items():
            _append_finite_mapping_violations(violations, weights, f"thermo_weight:{species}")
        _append_finite_mapping_violations(violations, self.intercepts_ev, "thermo_intercept")
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Return a deterministic JSON-ready artifact payload."""

        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_correction_model",
            "task": "thermo_delta",
            "model_type": "linear_thermo_delta",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "guarded_correction": self.guarded_correction,
            "feature_names": list(self.feature_names),
            "species_weights": _nested_float_mapping(self.species_weights),
            "intercepts_ev": _float_mapping(self.intercepts_ev),
            "max_abs_delta_ev": self.max_abs_delta_ev,
            "boundary": "guarded ML delta; does not replace canonical physical thermo",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ThermoDeltaNet:
        """Build a model from a JSON-ready artifact payload."""

        return cls(
            species_weights=_nested_float_mapping(payload.get("species_weights", {})),
            intercepts_ev=_float_mapping(payload.get("intercepts_ev", {})),
            max_abs_delta_ev=coerce_finite_float(payload.get("max_abs_delta_ev"), default=2.0),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            model_id=str(payload.get("model_id", "thermo_delta_net")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            guarded_correction=bool(payload.get("guarded_correction", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the correction model artifact and return the JSON path."""

        return _write_json(self.to_payload(), _artifact_path(path, "thermo_delta_model.json"))

    @classmethod
    def load(cls, path: str | Path) -> ThermoDeltaNet:
        """Load a thermo-delta correction artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "thermo_delta_model.json")))


@dataclass(frozen=True, slots=True)
class ElectrochemResidualNet:
    """Base electrochemical response plus bounded ML residual."""

    weights: Mapping[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    max_abs_residual: float = 1.0
    symmetry_factor: float = 0.5
    electrons_transferred: int = 1
    feature_names: tuple[str, ...] = ()
    model_id: str = "electrochem_residual_net"
    training_data_hash: str = "untracked"
    validation_status: str = "ml-trained-local"
    guarded_correction: bool = True

    def __post_init__(self) -> None:
        report = validate_electrochem_bounds(
            symmetry_factor=self.symmetry_factor,
            electrons_transferred=self.electrons_transferred,
        )
        if not report.ok:
            raise ValueError("; ".join(report.warnings))

    @classmethod
    def train(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        feature_names: Sequence[str] | None = None,
        max_abs_residual: float = 1.0,
        symmetry_factor: float = 0.5,
        electrons_transferred: int = 1,
        model_id: str = "electrochem_residual_net",
        training_data_hash: str = "untracked",
    ) -> ElectrochemResidualNet:
        """Fit a deterministic linear electrochemical residual model."""

        features = _infer_feature_names(rows, feature_names)
        xs: list[dict[str, float]] = []
        ys: list[float] = []
        for row in rows:
            target = _target_from_keys(row, ("current_residual", "current_residual_density"))
            if target is None:
                continue
            xs.append(_row_features(row))
            ys.append(target)
        intercept, weights = _fit_centered_linear(xs, ys, features)
        return cls(
            weights=weights,
            intercept=_clip_abs(intercept, max_abs_residual),
            max_abs_residual=max_abs_residual,
            symmetry_factor=symmetry_factor,
            electrons_transferred=electrons_transferred,
            feature_names=features,
            model_id=model_id,
            training_data_hash=training_data_hash,
        )

    def predict_residual(self, features: Mapping[str, float]) -> float:
        """Return bounded residual current/rate correction."""

        return _clip_abs(
            _linear_response(features, self.weights, intercept=self.intercept),
            self.max_abs_residual,
        )

    def predict(self, features: Mapping[str, float]) -> dict[str, object]:
        """Return a guarded electrochemical residual payload."""

        residual = self.predict_residual(features)
        report = self.validate()
        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "model_id": self.model_id,
            "task": "electrochem_residual",
            "source": CORRECTION_SOURCE,
            "guarded_correction": True,
            "mutates_canonical_electrochem": False,
            "prediction": {"current_residual": residual},
            "warnings": list(report.warnings),
            "fallback_recommendation": "use_uncorrected_electrochem_response_when_guard_fails",
        }

    def corrected_current_density(
        self,
        base_current_density: float,
        features: Mapping[str, float],
        *,
        potential_v: float | None = None,
        ph: float | None = None,
    ) -> float:
        """Return base electrochemical response plus bounded residual."""

        report = validate_electrochem_bounds(
            symmetry_factor=self.symmetry_factor,
            electrons_transferred=self.electrons_transferred,
            potential_v=potential_v,
            ph=ph,
        )
        if not report.ok:
            raise ValueError("; ".join(report.warnings))
        return float(base_current_density) + self.predict_residual(features)

    def validate(self) -> PhysicsConstraintReport:
        """Validate correction contract, finite weights, and electrochem bounds."""

        violations = _base_correction_violations(
            max_abs_value=self.max_abs_residual,
            guarded_correction=self.guarded_correction,
        )
        _append_finite_mapping_violations(violations, self.weights, "electrochem_weight")
        if not math.isfinite(float(self.intercept)):
            violations.append(
                ConstraintViolation("electrochem_intercept_nonfinite", "intercept is not finite")
            )
        report = validate_electrochem_bounds(
            symmetry_factor=self.symmetry_factor,
            electrons_transferred=self.electrons_transferred,
        )
        violations.extend(report.violations)
        return PhysicsConstraintReport(ok=not violations, violations=tuple(violations))

    def to_payload(self) -> dict[str, object]:
        """Return a deterministic JSON-ready artifact payload."""

        return {
            "schema_version": CORRECTION_ARTIFACT_SCHEMA_VERSION,
            "kind": "hetkin_ml_correction_model",
            "task": "electrochem_residual",
            "model_type": "linear_electrochem_residual",
            "model_id": self.model_id,
            "training_data_hash": self.training_data_hash,
            "validation_status": self.validation_status,
            "guarded_correction": self.guarded_correction,
            "feature_names": list(self.feature_names),
            "weights": _float_mapping(self.weights),
            "intercept": self.intercept,
            "max_abs_residual": self.max_abs_residual,
            "symmetry_factor": self.symmetry_factor,
            "electrons_transferred": self.electrons_transferred,
            "boundary": "guarded ML residual; does not replace canonical electrochem model",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ElectrochemResidualNet:
        """Build a model from a JSON-ready artifact payload."""

        return cls(
            weights=_float_mapping(payload.get("weights", {})),
            intercept=coerce_finite_float(payload.get("intercept"), default=0.0),
            max_abs_residual=coerce_finite_float(payload.get("max_abs_residual"), default=1.0),
            symmetry_factor=coerce_finite_float(payload.get("symmetry_factor"), default=0.5),
            electrons_transferred=coerce_integer(payload.get("electrons_transferred"), default=1),
            feature_names=coerce_string_tuple(payload.get("feature_names")),
            model_id=str(payload.get("model_id", "electrochem_residual_net")),
            training_data_hash=str(payload.get("training_data_hash", "untracked")),
            validation_status=str(payload.get("validation_status", "ml-trained-local")),
            guarded_correction=bool(payload.get("guarded_correction", True)),
        )

    def save(self, path: str | Path) -> Path:
        """Write the correction model artifact and return the JSON path."""

        return _write_json(
            self.to_payload(), _artifact_path(path, "electrochem_residual_model.json")
        )

    @classmethod
    def load(cls, path: str | Path) -> ElectrochemResidualNet:
        """Load an electrochemical residual correction artifact."""

        return cls.from_payload(_read_json(_artifact_path(path, "electrochem_residual_model.json")))


def load_correction_artifact(
    path: str | Path,
) -> BarrierDeltaNet | ThermoDeltaNet | ElectrochemResidualNet:
    """Load any supported correction model artifact."""

    payload = _read_json(Path(path))
    task = str(payload.get("task", ""))
    if task == "barrier_delta":
        return BarrierDeltaNet.from_payload(payload)
    if task == "thermo_delta":
        return ThermoDeltaNet.from_payload(payload)
    if task == "electrochem_residual":
        return ElectrochemResidualNet.from_payload(payload)
    raise ValueError(f"unknown correction task: {task}")


def _base_correction_violations(
    *,
    max_abs_value: float,
    guarded_correction: bool,
) -> list[ConstraintViolation]:
    violations: list[ConstraintViolation] = []
    if not guarded_correction:
        violations.append(
            ConstraintViolation("correction_not_guarded", "correction must be guarded")
        )
    numeric = float(max_abs_value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        violations.append(
            ConstraintViolation("correction_bound_invalid", "correction bound must be positive")
        )
    return violations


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


def _reaction_ids(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    ids: set[str] = set()
    for row in rows:
        reaction = row.get("reaction_id", row.get("reaction"))
        if reaction is not None:
            ids.add(str(reaction))
    return tuple(sorted(ids))


def _species_ids(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    ids: set[str] = set()
    for row in rows:
        species = row.get("species_id", row.get("species"))
        if species is not None:
            ids.add(str(species))
    return tuple(sorted(ids))


def _rows_for_target(
    rows: Sequence[Mapping[str, Any]],
    row_id: str,
    target_keys: Sequence[str],
) -> tuple[list[dict[str, float]], list[float]]:
    xs: list[dict[str, float]] = []
    ys: list[float] = []
    for row in rows:
        candidate_id = row.get(
            "reaction_id", row.get("reaction", row.get("species_id", row.get("species")))
        )
        if str(candidate_id) != str(row_id):
            continue
        target = _target_from_keys(row, target_keys)
        if target is None:
            continue
        xs.append(_row_features(row))
        ys.append(target)
    return xs, ys


def _target_from_keys(row: Mapping[str, Any], target_keys: Sequence[str]) -> float | None:
    containers = (row.get("targets"), row)
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in target_keys:
            value = container.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric = float(value)
            if math.isfinite(numeric):
                return numeric
    return None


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
        weights[str(feature_name)] = _clip_abs(covariance / variance, 10.0)
    intercept = target_mean - sum(weights[name] * feature_means[name] for name in weights)
    return float(intercept), weights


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


__all__ = [
    "CORRECTION_ARTIFACT_SCHEMA_VERSION",
    "CORRECTION_SOURCE",
    "BarrierDeltaNet",
    "ElectrochemResidualNet",
    "ThermoDeltaNet",
    "load_correction_artifact",
]
