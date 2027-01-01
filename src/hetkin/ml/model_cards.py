#!/usr/bin/env python3
"""Model-card gate: honesty boundary for production claims.

HetKin ML models trained by ``train_steady_surrogate`` are research baselines:
their artifact carries ``validation_status = "ml-trained-local"`` and no
validated metrics.  A model card is allowed to claim production usefulness
(catalyst screening, ranking, deployment) only when the supporting evidence is
present:

- a validation-metrics report (``metrics.json`` / ``validation_metrics.json``)
  with finite aggregate error metrics on a held-out split, and
- an OOD/domain report (``ood_report.json`` / ``domain_report.json``) with the
  training feature ranges used to gate out-of-distribution inputs.

``evaluate_model_card_gate`` inspects a model directory and decides whether
production claims are permitted; ``production_claim_statement`` renders the
exact wording that the evidence supports (blocked statements are explicit
about what is missing).  ``render_model_card`` / ``append_validation_sections``
write the gate status into the model-card markdown itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path

_METRICS_REPORT_NAMES = ("metrics.json", "validation_metrics.json")
_OOD_REPORT_NAMES = ("ood_report.json", "domain_report.json")
_MODEL_ARTIFACT_NAMES = ("model.json",)

# Statuses that explicitly mark a locally trained, unvalidated baseline.
_LOCAL_ONLY_STATUSES = ("ml-trained-local", "provisional", "")

# Metric keys that must be present and finite for an accuracy claim.
_REQUIRED_METRIC_KEYS = ("mae", "rmse")


@dataclass(frozen=True, slots=True)
class ModelCardGateResult:
    """Verdict of the model-card production-claim gate.

    ``production_ready`` is true only when every required evidence report is
    present and the model's ``validation_status`` is not a local-only
    baseline status.  ``blocked_reasons`` lists the human-readable reasons;
    ``missing_reports`` the short names of the absent evidence files.
    """

    model_id: str | None
    validation_status: str | None
    production_ready: bool
    blocked_reasons: tuple[str, ...]
    missing_reports: tuple[str, ...]
    metrics_present: bool
    ood_report_present: bool
    metrics_aggregate: Mapping[str, float] | None
    ood_feature_count: int | None


def evaluate_model_card_gate(
    model_dir_or_file: str | Path,
    *,
    require_metrics: bool = True,
    require_ood_report: bool = True,
) -> ModelCardGateResult:
    """Evaluate whether production claims are supported for a model directory.

    Parameters
    ----------
    model_dir_or_file:
        Model directory (or the ``model.json`` artifact inside one).  The
        sibling evidence reports are resolved next to it.
    require_metrics:
        Require a validation-metrics report with finite aggregate error
        metrics (MAE/RMSE on a held-out split).
    require_ood_report:
        Require an OOD/domain report with recorded training feature ranges.
    """
    model_dir = _resolve_model_dir(model_dir_or_file)
    model_payload = _load_optional_json(_find_first(model_dir, _MODEL_ARTIFACT_NAMES))
    model_id = None if model_payload is None else _optional_str(model_payload.get("model_id"))
    validation_status = (
        None if model_payload is None else _optional_str(model_payload.get("validation_status"))
    )
    metrics_payload = _load_optional_json(_find_first(model_dir, _METRICS_REPORT_NAMES))
    ood_payload = _load_optional_json(_find_first(model_dir, _OOD_REPORT_NAMES))
    return _evaluate_evidence(
        model_id,
        validation_status,
        metrics_payload,
        ood_payload,
        require_metrics=require_metrics,
        require_ood_report=require_ood_report,
    )


def _evaluate_evidence(
    model_id: str | None,
    validation_status: str | None,
    metrics_payload: Mapping[str, object] | None,
    ood_payload: Mapping[str, object] | None,
    *,
    require_metrics: bool,
    require_ood_report: bool,
) -> ModelCardGateResult:
    """Shared gate logic over already-loaded evidence payloads."""
    reasons: list[str] = []
    missing: list[str] = []

    if validation_status is None:
        reasons.append("model artifact (model.json) missing; nothing to claim about")
        missing.append("model.json")
    elif validation_status in _LOCAL_ONLY_STATUSES:
        status_label = validation_status or "unset"
        reasons.append(
            f"validation_status {status_label!r} does not permit production claims; "
            "re-validate the model and write a validated status into model.json"
        )

    metrics_present = False
    metrics_aggregate: Mapping[str, float] | None = None
    if require_metrics:
        if metrics_payload is None:
            missing.append(_METRICS_REPORT_NAMES[0])
            reasons.append(
                f"validation-metrics report ({', '.join(_METRICS_REPORT_NAMES)}) missing; "
                "accuracy claims are unsupported without held-out metrics"
            )
        else:
            aggregate = metrics_payload.get("aggregate")
            if not isinstance(aggregate, Mapping):
                reasons.append("validation-metrics report has no 'aggregate' section with MAE/RMSE")
            else:
                metrics_aggregate = {
                    str(key): float(value)
                    for key, value in aggregate.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                missing_keys = [
                    key
                    for key in _REQUIRED_METRIC_KEYS
                    if key not in metrics_aggregate or not math.isfinite(metrics_aggregate[key])
                ]
                count = float(metrics_aggregate.get("count", math.nan))
                if missing_keys or not math.isfinite(count) or count <= 0.0:
                    reasons.append(
                        "validation-metrics report lacks finite aggregate MAE/RMSE on "
                        f">0 samples (missing: {', '.join(missing_keys) or 'count'})"
                    )
                else:
                    metrics_present = True

    ood_report_present = False
    ood_feature_count: int | None = None
    if require_ood_report:
        if ood_payload is None:
            missing.append(_OOD_REPORT_NAMES[0])
            reasons.append(
                f"OOD/domain report ({', '.join(_OOD_REPORT_NAMES)}) missing; "
                "generalization claims are unsupported without training feature ranges"
            )
        else:
            feature_ranges = ood_payload.get("feature_ranges")
            if not isinstance(feature_ranges, Mapping) or not feature_ranges:
                reasons.append("OOD/domain report must record non-empty training feature_ranges")
            else:
                ood_feature_count = len(feature_ranges)
                ood_report_present = True

    return ModelCardGateResult(
        model_id=model_id,
        validation_status=validation_status,
        production_ready=not reasons,
        blocked_reasons=tuple(reasons),
        missing_reports=tuple(dict.fromkeys(missing)),
        metrics_present=metrics_present,
        ood_report_present=ood_report_present,
        metrics_aggregate=metrics_aggregate,
        ood_feature_count=ood_feature_count,
    )


def production_claim_statement(result: ModelCardGateResult) -> str:
    """Render the exact production-claim wording the gate evidence supports.

    Blocked results yield an explicit "not approved" statement that names the
    missing evidence; allowed results are scoped to the documented training
    domain and never imply external parity.
    """
    model_label = result.model_id or "model"
    if result.production_ready:
        return (
            f"Model {model_label!r} may be used for catalyst screening within its "
            f"documented training domain: held-out validation metrics and an OOD "
            "coverage report are present. Claims outside the recorded feature "
            "ranges are not supported."
        )
    missing = ", ".join(result.missing_reports) if result.missing_reports else "no evidence reports"
    reasons = "; ".join(result.blocked_reasons) if result.blocked_reasons else missing
    return (
        f"Model {model_label!r} is NOT approved for production or catalyst-ranking "
        f"claims. Missing/insufficient evidence: {reasons}. "
        "Use it for research and exploration only until validated."
    )


def render_model_card(
    *,
    model_id: str,
    model_type: str,
    dataset_hash: str,
    model_checksum: str,
    feature_names: Sequence[str],
    target_names: Sequence[str],
    metrics: Mapping[str, object] | None = None,
    ood_report: Mapping[str, object] | None = None,
    validation_status: str = "ml-trained-local",
) -> str:
    """Render a full model card whose claim section reflects the gate evidence.

    The card mirrors the layout written by ``train_steady_surrogate`` and adds
    a "Claim gate" section computed from the optional ``metrics`` and
    ``ood_report`` payloads: production claims are stated only when both
    reports are present and ``validation_status`` is not a local-only
    baseline status.
    """
    features = "\n".join(f"- `{name}`" for name in feature_names) or "- none"
    targets = "\n".join(f"- `{name}`" for name in target_names) or "- none"
    gate = _evaluate_evidence(
        model_id,
        validation_status,
        metrics,
        ood_report,
        require_metrics=True,
        require_ood_report=True,
    )
    card = (
        "# HetKin ML Model Card\n\n"
        f"- Model id: `{model_id}`\n"
        f"- Model type: `{model_type}`\n"
        "- Role: `steady_surrogate`\n"
        "- Backend: `numpy`\n"
        f"- Training data hash: `{dataset_hash}`\n"
        f"- Model checksum: `{model_checksum}`\n"
        f"- Validation status: `{validation_status}`\n\n"
        "This model is a bounded surrogate baseline. It does not replace "
        "`hetkin run`, does not create `result.json`, and must be validated "
        "before catalyst ranking.\n\n"
        "## Features\n\n"
        f"{features}\n\n"
        "## Targets\n\n"
        f"{targets}\n"
    )
    return append_validation_sections(card, gate)


def append_validation_sections(
    card_markdown: str,
    result: ModelCardGateResult,
) -> str:
    """Append the validation-evidence and OOD-coverage sections to a model card."""
    verdict = "ALLOWED" if result.production_ready else "BLOCKED"
    sections = ["\n## Claim gate\n\n", f"- Production claims: **{verdict}**\n"]
    if result.production_ready:
        sections.append("- Scope: documented training domain only.\n")
    else:
        sections.append(
            "- Reasons: " + "; ".join(result.blocked_reasons) + "\n"
            if result.blocked_reasons
            else "- Reasons: none recorded.\n"
        )
        sections.append(
            "- Missing reports: " + ", ".join(result.missing_reports) + "\n"
            if result.missing_reports
            else "- Missing reports: none.\n"
        )
    sections.append("\n## Validation evidence\n\n")
    if result.metrics_present and result.metrics_aggregate:
        lines = [
            f"- {key}: `{value:.6g}`"
            for key, value in sorted(result.metrics_aggregate.items())
            if key in ("mae", "rmse", "r2", "count")
        ]
        sections.append("\n".join(lines) + "\n")
    else:
        sections.append("- No validated metrics report with finite aggregate MAE/RMSE.\n")
    sections.append("\n## OOD coverage\n\n")
    if result.ood_report_present and result.ood_feature_count is not None:
        sections.append(f"- Training feature ranges recorded: {result.ood_feature_count}\n")
    else:
        sections.append("- No OOD/domain report with training feature ranges.\n")
    return card_markdown.rstrip("\n") + "".join(sections)


def _resolve_model_dir(model_dir_or_file: str | Path) -> Path:
    path = Path(model_dir_or_file)
    if path.is_file():
        return path.parent
    return path


def _find_first(directory: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _load_optional_json(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


__all__ = [
    "ModelCardGateResult",
    "append_validation_sections",
    "evaluate_model_card_gate",
    "production_claim_statement",
    "render_model_card",
]
