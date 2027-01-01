#!/usr/bin/env python3
"""Optional ML/data utilities for HetKin physics-first workflows.

The package namespace is intentionally lazy: importing a focused module such as
``hetkin.ml.constraints`` must not import dataset execution adapters or create
cycles through ``hetkin.execution``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DatasetBuildResult": (".datasets", "DatasetBuildResult"),
    "build_dataset_from_batch": (".datasets", "build_dataset_from_batch"),
    "load_dataset": (".datasets", "load_dataset"),
    "summarize_dataset": (".datasets", "summarize_dataset"),
    "write_dataset_splits": (".datasets", "write_dataset_splits"),
    "explain_model_prediction": (".active_learning", "explain_model_prediction"),
    "select_active_learning_candidates": (".active_learning", "select_active_learning_candidates"),
    "ConvergenceClassifier": (".assistant", "ConvergenceClassifier"),
    "CoverageInitNet": (".assistant", "CoverageInitNet"),
    "FailureClassifier": (".assistant", "FailureClassifier"),
    "PhysicsConstraintReport": (".constraints", "PhysicsConstraintReport"),
    "enforce_detailed_balance": (".constraints", "enforce_detailed_balance"),
    "normalize_site_coverages": (".constraints", "normalize_site_coverages"),
    "positive_rate": (".constraints", "positive_rate"),
    "validate_coverage_constraints": (".constraints", "validate_coverage_constraints"),
    "validate_detailed_balance": (".constraints", "validate_detailed_balance"),
    "validate_electrochem_bounds": (".constraints", "validate_electrochem_bounds"),
    "validate_event_legality": (".constraints", "validate_event_legality"),
    "BarrierDeltaNet": (".corrections", "BarrierDeltaNet"),
    "ElectrochemResidualNet": (".corrections", "ElectrochemResidualNet"),
    "ThermoDeltaNet": (".corrections", "ThermoDeltaNet"),
    "load_feature_payload": (".inference", "load_feature_payload"),
    "predict_with_model": (".inference", "predict_with_model"),
    "build_kmc_ensemble_dataset": (".kmc", "build_kmc_ensemble_dataset"),
    "build_kmc_ensemble_dataset_summary": (".kmc", "build_kmc_ensemble_dataset_summary"),
    "build_kmc_ensemble_row": (".kmc", "build_kmc_ensemble_row"),
    "find_kmc_ensemble_dataset_issues": (".kmc", "find_kmc_ensemble_dataset_issues"),
    "load_kmc_ensemble_dataset": (".kmc", "load_kmc_ensemble_dataset"),
    "load_kmc_ensemble_rows": (".kmc", "load_kmc_ensemble_rows"),
    "validate_kmc_ensemble_dataset": (".kmc", "validate_kmc_ensemble_dataset"),
    "build_mechanism_pruning_proposal": (".proposals", "build_mechanism_pruning_proposal"),
    "build_mlip_parameter_proposal": (".proposals", "build_mlip_parameter_proposal"),
    "build_parameter_proposal": (".proposals", "build_parameter_proposal"),
    "inference_parameters_from_proposal": (".proposals", "inference_parameters_from_proposal"),
    "parameter_set_from_proposal": (".proposals", "parameter_set_from_proposal"),
    "validate_parameter_proposal": (".proposals", "validate_parameter_proposal"),
    "write_parameter_proposal": (".proposals", "write_parameter_proposal"),
    "ArrheniusRateProvider": (".providers", "ArrheniusRateProvider"),
    "CorrectedThermoProvider": (".providers", "CorrectedThermoProvider"),
    "DictThermoProvider": (".providers", "DictThermoProvider"),
    "ElectrochemResidualProvider": (".providers", "ElectrochemResidualProvider"),
    "MLIPRateProvider": (".providers", "MLIPRateProvider"),
    "MLIPThermoProvider": (".providers", "MLIPThermoProvider"),
    "NeuralBarrierCorrectionProvider": (".providers", "NeuralBarrierCorrectionProvider"),
    "PhysicsGuardedSurrogatePredictor": (".providers", "PhysicsGuardedSurrogatePredictor"),
    "latent_ood_score": (".providers", "latent_ood_score"),
    "ML_ACTIVE_LEARNING_SCHEMA_VERSION": (".schema", "ML_ACTIVE_LEARNING_SCHEMA_VERSION"),
    "ML_CONSTRAINT_SCHEMA_VERSION": (".schema", "ML_CONSTRAINT_SCHEMA_VERSION"),
    "ML_DATASET_SCHEMA_VERSION": (".schema", "ML_DATASET_SCHEMA_VERSION"),
    "ML_KMC_ENSEMBLE_SCHEMA_VERSION": (".schema", "ML_KMC_ENSEMBLE_SCHEMA_VERSION"),
    "ML_MLIP_BUNDLE_SCHEMA_VERSION": (".schema", "ML_MLIP_BUNDLE_SCHEMA_VERSION"),
    "ML_MODEL_SCHEMA_VERSION": (".schema", "ML_MODEL_SCHEMA_VERSION"),
    "ML_PARAMETER_PROPOSAL_SCHEMA_VERSION": (".schema", "ML_PARAMETER_PROPOSAL_SCHEMA_VERSION"),
    "ML_PREDICTION_SCHEMA_VERSION": (".schema", "ML_PREDICTION_SCHEMA_VERSION"),
    "ML_TRANSIENT_REPORT_SCHEMA_VERSION": (".schema", "ML_TRANSIENT_REPORT_SCHEMA_VERSION"),
    "ML_TRANSIENT_SCHEMA_VERSION": (".schema", "ML_TRANSIENT_SCHEMA_VERSION"),
    "ML_VALIDATION_STATUSES": (".schema", "ML_VALIDATION_STATUSES"),
    "MLIP_SUPPORTED_ENGINES": (".schema", "MLIP_SUPPORTED_ENGINES"),
    "MLIPBundle": (".schema", "MLIPBundle"),
    "MLIPCoadsorptionSample": (".schema", "MLIPCoadsorptionSample"),
    "MLIPFieldResponseEntry": (".schema", "MLIPFieldResponseEntry"),
    "MLIPModelOrigin": (".schema", "MLIPModelOrigin"),
    "MLIPReactionEntry": (".schema", "MLIPReactionEntry"),
    "MLIPSpeciesEntry": (".schema", "MLIPSpeciesEntry"),
    "load_mlip_bundle": (".schema", "load_mlip_bundle"),
    "mlip_bundle_from_mapping": (".schema", "mlip_bundle_from_mapping"),
    "mlip_bundle_to_mapping": (".schema", "mlip_bundle_to_mapping"),
    "write_mlip_bundle": (".schema", "write_mlip_bundle"),
    "build_transient_residual_report": (".transient", "build_transient_residual_report"),
    "validate_transient_residual_report": (".transient", "validate_transient_residual_report"),
    "write_transient_residual_report": (".transient", "write_transient_residual_report"),
    "regression_metrics": (".training", "regression_metrics"),
    "train_steady_surrogate": (".training", "train_steady_surrogate"),
    "EnsembleSummary": (".ensemble", "EnsembleSummary"),
    "ensemble_summary_mapping": (".ensemble", "ensemble_summary_mapping"),
    "summarize_ensemble": (".ensemble", "summarize_ensemble"),
    "vmap_over_members": (".ensemble", "vmap_over_members"),
    "ModelCardGateResult": (".model_cards", "ModelCardGateResult"),
    "append_validation_sections": (".model_cards", "append_validation_sections"),
    "evaluate_model_card_gate": (".model_cards", "evaluate_model_card_gate"),
    "production_claim_statement": (".model_cards", "production_claim_statement"),
    "render_model_card": (".model_cards", "render_model_card"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
