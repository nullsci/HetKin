#!/usr/bin/env python3
"""CLI doctor, diagnostic summarization, and supported payload loading.

The main :mod:`hetkin.cli` package owns argument parsing and command orchestration;
this module owns the cohesive read-only diagnostics domain used by run summaries,
``doctor``, and ``explain-failure``. It stays a sibling module rather than a
``hetkin.cli`` submodule because the command groups import it directly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
from typing import TypeGuard

from hetkin.core.payload import summarize_import_losses
from hetkin.execution import BatchCaseStatus, build_batch_summary
from hetkin.io.runtime_overrides import (
    DEFAULT_RUNTIME_YAML_NAME,
    HetkinCarError,
    load_runtime_yaml,
)
from hetkin.schema.validation import ensure_integer


def _required_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    return numeric


def _required_int(value: object, *, field_name: str) -> int:
    return ensure_integer(value, field_name=field_name)


def _load_mapping(path: Path) -> dict[str, object]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON input at {path}: {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported input file extension for {path}; expected json/yaml/yml")
    if not isinstance(payload, dict):
        raise TypeError(f"input payload at {path} must be a mapping")
    return payload


def _looks_like_canonical_output_payload(payload: dict[str, object]) -> bool:
    metadata = payload.get("metadata")
    return isinstance(metadata, dict) and {"problem_name", "solver_family", "solve_mode"} <= set(
        metadata
    )


def _resolve_problem_input_path(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        return path
    candidates = [
        candidate
        for candidate in (
            path / "problem.json",
            path / "problem.yaml",
            path / "problem.yml",
        )
        if candidate.is_file()
    ]
    if not candidates:
        raise ValueError(
            f"run directory {path} must contain one of: problem.json, problem.yaml, problem.yml"
        )
    if len(candidates) > 1:
        joined = ", ".join(str(candidate.name) for candidate in candidates)
        raise ValueError(f"run directory {path} contains multiple problem files: {joined}")
    return candidates[0]


def _doctor_payload(path: Path) -> dict[str, object]:
    if path.is_dir():
        return _doctor_case_directory(path)
    payload = _load_mapping(path)
    if payload.get("kind") == "batch_result_index":
        payload = build_batch_summary(payload)
    kind = _classify_doctor_payload(payload)
    issues: list[str] = []
    recommendations: list[str] = []
    response: dict[str, object] = {
        "path": str(path),
        "kind": kind,
    }
    if kind == "execution_summary":
        status = str(payload.get("status"))
        response["status"] = status
        response["diagnostics_summary"] = _diagnostics_summary_from_payload(payload)
        failure = _extract_failure_payload(payload)
        if status in {"failed", "not_converged"}:
            issues.append(f"execution status is {status}")
        if failure is not None:
            response["failure"] = failure
            hint = failure.get("remediation_hint")
            if isinstance(hint, str) and hint:
                recommendations.append(hint)
    elif kind == "canonical_output":
        diagnostics = _extract_diagnostics_payload(payload)
        response["metadata"] = payload.get("metadata")
        if diagnostics:
            response["diagnostics"] = diagnostics
        response["diagnostics_summary"] = _diagnostics_summary_from_payload(payload)
        failure = _extract_failure_payload(payload)
        if failure is not None:
            issues.append("canonical output metadata records a failure payload")
            response["failure"] = failure
            hint = failure.get("remediation_hint")
            if isinstance(hint, str) and hint:
                recommendations.append(hint)
    elif kind == "import_summary":
        import_summary = summarize_import_losses(payload)
        blocking = bool(import_summary["blocking_count"])
        compile_probe = payload.get("compile_probe")
        response["blocking"] = blocking
        response["compile_probe"] = compile_probe
        response["import_loss_summary"] = import_summary
        if blocking:
            issues.append("import summary reports blocking losses")
        if isinstance(compile_probe, dict) and compile_probe.get("status") == "blocked":
            issues.append("compile probe is blocked")
        if blocking:
            recommendations.append(
                "Inspect `loss_report` entries and remove blocking source features or unsupported fields."
            )
    elif kind == "condition_sweep":
        n_conditions = _required_int(payload.get("n_conditions"), field_name="n_conditions")
        n_converged = _required_int(payload.get("n_converged"), field_name="n_converged")
        n_failed = _required_int(payload.get("n_failed"), field_name="n_failed")
        points = payload.get("points")
        n_points_with_rates = 0
        if isinstance(points, list):
            n_points_with_rates = sum(
                1 for row in points if isinstance(row, Mapping) and "net_rates" in row
            )
        response["n_conditions"] = n_conditions
        response["n_converged"] = n_converged
        response["n_failed"] = n_failed
        response["n_points_with_net_rates"] = n_points_with_rates
        response["solver_method"] = payload.get("solver_method", "multi_guess")
        response["continuation_chunk"] = payload.get("continuation_chunk")
        if n_failed > 0:
            issues.append(f"condition sweep has {n_failed} non-converged point(s)")
            recommendations.append(
                "Order points along the ramp and retry with --continuation-chunk, "
                "or raise --max-iterations; non-converged points are reported, never dropped."
            )
        if n_conditions > 0 and n_points_with_rates == 0:
            recommendations.append(
                "Re-run with --net-rates to attach per-reaction rates for selectivity screens."
            )
    elif kind == "detailed_balance_report":
        n_violated = _required_int(payload.get("n_violated"), field_name="n_violated")
        n_checked = _required_int(
            payload.get("n_reactions_checked"), field_name="n_reactions_checked"
        )
        response["temperature_k"] = payload.get("temperature_k")
        response["n_reactions_checked"] = n_checked
        response["n_violated"] = n_violated
        response["violated_reactions"] = payload.get("violated_reactions")
        if n_violated > 0:
            issues.append(f"{n_violated} reaction(s) violate detailed balance above tolerance")
            recommendations.append(
                "Re-derive reverse barriers/prefactors from the species free energies, "
                "or relax to thermodynamic reverse rates."
            )
    elif kind == "study_cli_payload":
        response["study_name"] = payload.get("study_name")
        status = str(payload.get("status"))
        response["status"] = status
        response["physical_execution"] = bool(payload.get("physical_execution", False))
        if payload.get("kind") == "study_run":
            response["n_segments"] = payload.get("n_segments")
            response["solver"] = payload.get("solver")
        if payload.get("kind") == "fit":
            response["converged"] = bool(payload.get("converged", False))
            response["parameters"] = payload.get("parameters")
        if payload.get("kind") == "posterior_sample":
            response["summary"] = payload.get("summary")
            response["requested_method"] = payload.get("requested_method")
        if status != "executed" and status != "valid":
            issues.append(f"study payload status is {status}")
        if payload.get("kind") == "fit" and payload.get("converged") is False:
            issues.append("fit did not converge")
    elif kind == "batch_summary":
        status_counts = payload.get("status_counts")
        if not isinstance(status_counts, dict):
            raise TypeError("batch summary requires a `status_counts` mapping")
        normalized_status_counts = {
            str(name): _required_int(value, field_name=f"status_counts[{name}]")
            for name, value in status_counts.items()
        }
        response["batch_id"] = payload.get("batch_id")
        response["map_kind"] = payload.get("map_kind")
        response["case_count"] = payload.get("case_count")
        response["status_counts"] = normalized_status_counts
        response["resume_supported"] = bool(payload.get("resume_supported"))
        response["retry_failed_supported"] = bool(payload.get("retry_failed_supported"))
        response["selected_case_count"] = payload.get("selected_case_count")
        response["selected_case_ids"] = payload.get("selected_case_ids")
        response["rerun_reason"] = payload.get("rerun_reason")
        failed_case_import_diagnostics = payload.get("failed_case_import_diagnostics")
        if isinstance(failed_case_import_diagnostics, Mapping):
            response["failed_case_import_diagnostics"] = dict(failed_case_import_diagnostics)
        running_count = normalized_status_counts.get(BatchCaseStatus.RUNNING.value, 0)
        pending_count = normalized_status_counts.get(BatchCaseStatus.PENDING.value, 0)
        failed_count = normalized_status_counts.get(BatchCaseStatus.FAILED.value, 0)
        incomplete_count = normalized_status_counts.get(BatchCaseStatus.INCOMPLETE.value, 0)
        if running_count > 0:
            issues.append(f"batch still has {running_count} running case(s)")
        if failed_count > 0:
            issues.append(f"batch has {failed_count} failed case(s)")
        if incomplete_count > 0:
            issues.append(f"batch has {incomplete_count} incomplete case(s)")
        if pending_count > 0:
            issues.append(f"batch has {pending_count} pending case(s)")
        input_path = payload.get("input_path")
        if response["resume_supported"] and (pending_count > 0 or incomplete_count > 0):
            if isinstance(input_path, str) and input_path:
                recommendations.append(f"Resume with `hetkin batch run {input_path} --resume`.")
            else:
                recommendations.append("Resume with `hetkin batch run <batch-map> --resume`.")
        if response["retry_failed_supported"] and (failed_count > 0 or incomplete_count > 0):
            if isinstance(input_path, str) and input_path:
                recommendations.append(
                    f"Retry failed or incomplete work with `hetkin batch run {input_path} --retry-failed`."
                )
            else:
                recommendations.append(
                    "Retry failed or incomplete work with `hetkin batch run <batch-map> --retry-failed`."
                )
        if isinstance(failed_case_import_diagnostics, Mapping):
            failed_import_case_count = _required_int(
                failed_case_import_diagnostics.get("failed_import_case_count", 0),
                field_name="failed_import_case_count",
            )
            if failed_import_case_count > 0:
                issues.append(
                    f"batch has {failed_import_case_count} failed case(s) carrying import-loss diagnostics"
                )
                recommendations.append(
                    "Use `hetkin explain-failure <failure.json>` on a failed case to inspect source import loss and compile-probe details."
                )
    elif kind == "reference_manifest":
        reference_summary = _summarize_reference_manifest(payload)
        response["manifest_version"] = payload.get("manifest_version")
        response["entry_count"] = reference_summary["entry_count"]
        response["status_counts"] = reference_summary["status_counts"]
        response["evidence_field_counts"] = reference_summary["evidence_field_counts"]
        response["blocking_entries"] = reference_summary["blocking_entries"]
        response["blockers"] = reference_summary["blockers"]
        reference_issues = reference_summary.get("issues")
        if isinstance(reference_issues, list):
            issues.extend(str(item) for item in reference_issues)
        reference_recommendations = reference_summary.get("recommendations")
        if isinstance(reference_recommendations, list):
            recommendations.extend(str(item) for item in reference_recommendations)
    else:
        issues.append("doctor could not classify this payload against a supported contract")
    _attach_doctor_ml_advisory(response, kind=kind, source_payloads=(payload, response))
    response["issues"] = issues
    response["recommendations"] = recommendations
    return response


def _doctor_case_directory(path: Path) -> dict[str, object]:
    issues: list[str] = []
    recommendations: list[str] = []
    problem_path: str | None = None
    try:
        resolved_problem = _resolve_problem_input_path(path)
        problem_path = str(resolved_problem)
    except Exception as exc:
        issues.append(str(exc))
        recommendations.append("Create `problem.yaml` or `problem.json` in the case root.")
        resolved_problem = None
    out_dir = path / "OUT"
    out_files = sorted(item.name for item in out_dir.glob("*")) if out_dir.is_dir() else []
    runtime_path = path / DEFAULT_RUNTIME_YAML_NAME
    runtime_exists = runtime_path.is_file()
    runtime_errors: dict[str, str] = {}
    if runtime_exists:
        try:
            load_runtime_yaml(runtime_path)
        except (HetkinCarError, ValueError, TypeError) as exc:
            runtime_errors["runtime_yaml"] = str(exc)
    runtime_surface_status = (
        "runtime_invalid"
        if runtime_errors
        else ("runtime_yaml" if runtime_exists else "defaults_only")
    )
    if not out_dir.is_dir():
        issues.append("case directory is missing OUT/")
        recommendations.append("Run `hetkin init-case` or create `OUT/` for default outputs.")
    if not runtime_exists:
        recommendations.append(
            "No `runtime.yaml` detected; runtime overrides will use problem defaults."
        )
    elif runtime_errors:
        issues.append(f"runtime.yaml is invalid: {runtime_errors['runtime_yaml']}")
        recommendations.append("Fix the invalid runtime.yaml before running the case.")
    response: dict[str, object] = {
        "path": str(path),
        "kind": "case_directory",
        "problem_path": problem_path,
        "runtime_path": str(runtime_path) if runtime_exists else None,
        "out_dir": str(out_dir),
        "out_files": out_files,
        "runtime_surface_status": runtime_surface_status,
        "runtime_semantic_match": runtime_surface_status in {"runtime_yaml", "defaults_only"},
        "runtime_mismatch_keys": [],
        "runtime_errors": runtime_errors,
        "issues": issues,
        "recommendations": recommendations,
    }
    ml_features: dict[str, float] = {}
    if not runtime_exists:
        ml_features["domain_score"] = 1.0
    if runtime_errors:
        ml_features["domain_score"] = max(ml_features.get("domain_score", 0.0), 2.0)
    _attach_doctor_ml_advisory(response, kind="case_directory", features=ml_features)
    return response


def _attach_doctor_ml_advisory(
    response: dict[str, object],
    *,
    kind: str,
    source_payloads: tuple[Mapping[str, object], ...] = (),
    features: Mapping[str, float] | None = None,
) -> None:
    """Attach advisory-only ML diagnostics without changing doctor facts or exit status."""

    merged_features = dict(features or {})
    for payload in source_payloads:
        merged_features.update(_doctor_ml_features_from_payload(payload))
    if not merged_features:
        return
    from hetkin.ml.assistant import doctor_ml_advisory

    advisory = doctor_ml_advisory(merged_features)
    advisory["feature_source"] = f"hetkin_doctor:{kind}"
    advisory["features"] = dict(sorted(merged_features.items()))
    response["ml_advisory"] = advisory


def _doctor_ml_features_from_payload(payload: Mapping[str, object]) -> dict[str, float]:
    features: dict[str, float] = {}
    _collect_doctor_ml_scalar_features(payload, features)
    _collect_doctor_ml_mapping_features(payload, features)
    diagnostics = _extract_diagnostics_payload(dict(payload))
    if diagnostics is not None:
        _collect_doctor_ml_scalar_features(diagnostics, features)
        _collect_doctor_ml_mapping_features(diagnostics, features)
    failure = _extract_failure_payload(dict(payload))
    if failure is not None:
        _collect_doctor_ml_failure_features(failure, features)
    return features


def _collect_doctor_ml_scalar_features(
    payload: Mapping[str, object],
    features: dict[str, float],
) -> None:
    direct_names = (
        "residual_norm",
        "iterations",
        "stiffness_index",
        "domain_score",
        "unknown_species_count",
        "missing_kinetics_count",
        "min_initial_coverage",
        "max_abs_rate",
        "unsupported_import_field_count",
    )
    for name in direct_names:
        value = payload.get(name)
        if _is_finite_cli_number(value):
            features[name] = _required_float(value, field_name=name)
    prefixed_names = {
        "diagnostics_residual_norm": "residual_norm",
        "diagnostics_iterations": "iterations",
    }
    for raw_name, feature_name in prefixed_names.items():
        value = payload.get(raw_name)
        if _is_finite_cli_number(value):
            features[feature_name] = _required_float(value, field_name=feature_name)


def _collect_doctor_ml_mapping_features(
    payload: Mapping[str, object],
    features: dict[str, float],
) -> None:
    rates = payload.get("net_rates")
    if isinstance(rates, Mapping):
        numeric_rates = [
            abs(_required_float(value, field_name="net_rate"))
            for value in rates.values()
            if _is_finite_cli_number(value)
        ]
        if numeric_rates:
            features["max_abs_rate"] = max(numeric_rates)
    coverages = payload.get("surface_coverages", payload.get("coverages"))
    if isinstance(coverages, Mapping):
        numeric_coverages = [
            _required_float(value, field_name="surface_coverage")
            for value in coverages.values()
            if _is_finite_cli_number(value)
        ]
        if numeric_coverages:
            features["min_initial_coverage"] = min(numeric_coverages)
    canonical_output = payload.get("canonical_output")
    if isinstance(canonical_output, Mapping):
        _collect_doctor_ml_scalar_features(canonical_output, features)
        _collect_doctor_ml_mapping_features(canonical_output, features)
    output = payload.get("output")
    if isinstance(output, Mapping):
        _collect_doctor_ml_scalar_features(output, features)
        _collect_doctor_ml_mapping_features(output, features)


def _collect_doctor_ml_failure_features(
    failure: Mapping[str, object],
    features: dict[str, float],
) -> None:
    message = " ".join(
        str(failure.get(key, "")) for key in ("error_type", "message", "status_code", "reason_code")
    ).lower()
    if "unknown species" in message:
        features["unknown_species_count"] = max(features.get("unknown_species_count", 0.0), 1.0)
    if "missing kinetics" in message or "missing reaction" in message:
        features["missing_kinetics_count"] = max(features.get("missing_kinetics_count", 0.0), 1.0)
    if "unsupported" in message or "import" in message:
        features["unsupported_import_field_count"] = max(
            features.get("unsupported_import_field_count", 0.0), 1.0
        )


def _is_finite_cli_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _classify_doctor_payload(payload: dict[str, object]) -> str:
    if _looks_like_reference_manifest_payload(payload):
        return "reference_manifest"
    if payload.get("kind") == "condition_sweep":
        return "condition_sweep"
    if payload.get("kind") == "detailed_balance_report":
        return "detailed_balance_report"
    if payload.get("kind") in {
        "study_run",
        "study_validation",
        "fit",
        "posterior_sample",
        "study_design",
    }:
        return "study_cli_payload"
    if payload.get("kind") in {"batch_summary", "batch_result_index"}:
        return "batch_summary"
    if {"status_counts", "resume_supported"} <= set(payload):
        return "batch_summary"
    if "loss_report" in payload and "compile_probe" in payload:
        return "import_summary"
    if "status" in payload and "diagnostics" in payload:
        return "execution_summary"
    if _looks_like_canonical_output_payload(payload):
        return "canonical_output"
    return "unknown"


def _looks_like_reference_manifest_payload(payload: Mapping[str, object]) -> bool:
    if "manifest_version" not in payload:
        return False
    entries = payload.get("entries")
    if not isinstance(entries, list):
        return False
    if not entries:
        return True
    return all(
        isinstance(entry, Mapping)
        and (
            "status" in entry or "blocker" in entry or "source_xml" in entry or "case_name" in entry
        )
        for entry in entries
    )


def _summarize_reference_manifest(payload: Mapping[str, object]) -> dict[str, object]:
    entries = payload.get("entries")
    if isinstance(entries, list):
        return _summarize_reference_manifest_entries(entries)
    return {
        "entry_count": 0,
        "status_counts": {},
        "blocking_entries": [],
        "blockers": {},
        "issues": ["reference manifest has no supported entries"],
        "recommendations": [
            "Regenerate the reference manifest before using it as release evidence."
        ],
    }


def _summarize_reference_manifest_entries(entries: list[object]) -> dict[str, object]:
    status_counts: Counter[str] = Counter()
    blocker_counts: Counter[str] = Counter()
    blocking_entries: list[dict[str, object]] = []
    evidence_field_counts: Counter[str] = Counter()
    malformed_count = 0
    entry_count = 0
    succeeded_count = 0

    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            malformed_count += 1
            continue
        entry_count += 1
        status = str(entry.get("status", "unknown")).strip().lower() or "unknown"
        status_counts[status] += 1
        if status == "succeeded":
            succeeded_count += 1
        blocker = entry.get("blocker")
        if isinstance(blocker, str) and blocker.strip():
            blocker_counts[blocker.strip()] += 1
        artifact_uri = entry.get("artifact_uri")
        if isinstance(artifact_uri, str) and artifact_uri.strip():
            evidence_field_counts["artifact_uri"] += 1
        else:
            artifact_uri = None
        status_reason = entry.get("status_reason")
        if isinstance(status_reason, str) and status_reason.strip():
            evidence_field_counts["status_reason"] += 1
        else:
            status_reason = None
        metric = entry.get("metric")
        if isinstance(metric, str) and metric.strip():
            evidence_field_counts["metric"] += 1
        else:
            metric = None
        threshold = entry.get("threshold")
        if isinstance(threshold, str) and threshold.strip():
            evidence_field_counts["threshold"] += 1
        else:
            threshold = None
        observed = entry.get("observed")
        if observed is not None and str(observed).strip():
            evidence_field_counts["observed"] += 1
        else:
            observed = None
        if metric is not None and threshold is not None and observed is not None:
            evidence_field_counts["metric_triplet"] += 1
        if status == "succeeded":
            continue
        blocking_entry: dict[str, object] = {
            "index": index,
            "case_name": entry.get("case_name"),
            "status": status,
            "blocker": blocker,
        }
        source_xml = entry.get("source_xml")
        if isinstance(source_xml, str) and source_xml:
            blocking_entry["source_xml"] = source_xml
        if artifact_uri is not None:
            blocking_entry["artifact_uri"] = artifact_uri
        if status_reason is not None:
            blocking_entry["status_reason"] = status_reason
        if metric is not None:
            blocking_entry["metric"] = metric
        if threshold is not None:
            blocking_entry["threshold"] = threshold
        if observed is not None:
            blocking_entry["observed"] = observed
        blocking_entries.append(blocking_entry)

    issues: list[str] = []
    recommendations: list[str] = []
    for status, count in sorted(status_counts.items()):
        if status != "succeeded" and count > 0:
            issues.append(f"reference manifest has {count} {status} entry(s)")
    if malformed_count:
        issues.append(f"reference manifest has {malformed_count} malformed entry item(s)")
    missing_status_reason_count = entry_count - evidence_field_counts.get("status_reason", 0)
    if missing_status_reason_count > 0:
        issues.append(
            f"reference manifest has {missing_status_reason_count} entry(s) missing status_reason"
        )
    missing_artifact_uri_count = succeeded_count - evidence_field_counts.get("artifact_uri", 0)
    if missing_artifact_uri_count > 0:
        issues.append(
            f"reference manifest has {missing_artifact_uri_count} succeeded entry(s) missing artifact_uri"
        )
    if blocking_entries:
        recommendations.append(
            "Do not treat blocked or failed reference entries as parity until reference "
            "artifacts and metrics are available."
        )
    if missing_status_reason_count > 0 or missing_artifact_uri_count > 0:
        recommendations.append(
            "Regenerate the reference manifest so each entry records artifact_uri and status_reason."
        )
    if succeeded_count > evidence_field_counts.get("metric_triplet", 0):
        recommendations.append(
            "Succeeded reference entries without metric/threshold/observed remain anchors, not parity."
        )
    if malformed_count:
        recommendations.append(
            "Regenerate the reference manifest before using it as release evidence."
        )

    return {
        "entry_count": entry_count,
        "status_counts": dict(sorted(status_counts.items())),
        "blocking_entries": blocking_entries,
        "blockers": dict(sorted(blocker_counts.items())),
        "evidence_field_counts": dict(sorted(evidence_field_counts.items())),
        "issues": issues,
        "recommendations": recommendations,
    }


def _extract_diagnostics_payload(payload: dict[str, object]) -> dict[str, object] | None:
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, dict):
        return diagnostics
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return None
    nested = metadata.get("metadata")
    if isinstance(nested, dict):
        diagnostics = nested.get("diagnostics")
        if isinstance(diagnostics, dict):
            return diagnostics
    return None


def _extract_failure_payload(payload: dict[str, object]) -> dict[str, object] | None:
    if "status_code" in payload and "failure_stage" in payload:
        return dict(payload)
    failure = payload.get("failure")
    if isinstance(failure, dict):
        return failure
    diagnostics = _extract_diagnostics_payload(payload)
    if diagnostics is None:
        return None
    failure = diagnostics.get("failure")
    if isinstance(failure, dict):
        return failure
    return None


def _diagnostics_summary_from_payload(payload: Mapping[str, object]) -> dict[str, object]:
    diagnostics = _extract_diagnostics_payload(dict(payload)) or {}
    failure = _extract_failure_payload(dict(payload))
    status = str(payload.get("status", "")).strip() or None

    status_code: str | None = None
    reason_code: str | None = None
    failure_stage: str | None = None
    remediation: str | None = None
    capability_snapshot: dict[str, object] = {}

    if isinstance(failure, Mapping):
        raw_status_code = failure.get("status_code")
        if isinstance(raw_status_code, str) and raw_status_code:
            status_code = raw_status_code
            reason_code = raw_status_code
        raw_reason_code = failure.get("reason_code")
        if isinstance(raw_reason_code, str) and raw_reason_code:
            reason_code = raw_reason_code
        raw_failure_stage = failure.get("failure_stage")
        if isinstance(raw_failure_stage, str) and raw_failure_stage:
            failure_stage = raw_failure_stage
        raw_remediation = failure.get("remediation_hint")
        if isinstance(raw_remediation, str) and raw_remediation:
            remediation = raw_remediation

    if status_code is None and status is not None:
        status_code = status
    if reason_code is None and status_code is not None:
        reason_code = status_code

    raw_capability_snapshot = diagnostics.get("capability_snapshot")
    if isinstance(raw_capability_snapshot, Mapping):
        capability_snapshot = dict(raw_capability_snapshot)

    return {
        "status_code": status_code,
        "reason_code": reason_code,
        "failure_stage": failure_stage,
        "remediation": remediation,
        "capability_snapshot": capability_snapshot,
        "provenance_hash": _diagnostics_provenance_hash(
            payload=payload,
            diagnostics=diagnostics,
            failure=failure,
        ),
    }


def _diagnostics_provenance_hash(
    *,
    payload: Mapping[str, object],
    diagnostics: Mapping[str, object],
    failure: Mapping[str, object] | None,
) -> str:
    material = {
        "problem_name": payload.get("problem_name"),
        "solver_family": payload.get("solver_family"),
        "mode": payload.get("mode"),
        "status": payload.get("status"),
        "run_label": payload.get("run_label"),
        "diagnostics": dict(diagnostics),
        "failure": None if failure is None else dict(failure),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "_diagnostics_summary_from_payload",
    "_doctor_payload",
    "_extract_failure_payload",
    "_load_mapping",
    "_looks_like_canonical_output_payload",
    "_resolve_problem_input_path",
]
