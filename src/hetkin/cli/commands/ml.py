"""HetKin CLI — the ``ml`` command group."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from hetkin.cli._bootstrap import _required_float, _required_int
import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    pass


def _filter_ml_rows_by_split(
    rows: list[dict[str, Any]],
    *,
    dataset_path: Path,
    split: str | None,
) -> list[dict[str, Any]]:
    if split is None:
        return rows
    split_dir = dataset_path / "splits" if dataset_path.is_dir() else dataset_path.parent / "splits"
    split_path = split_dir / f"{split}.txt"
    case_ids = {
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    return [row for row in rows if str(row.get("case_id")) in case_ids]


def _handle_ml_active_learn_command(args: argparse.Namespace) -> int:
    from hetkin.ml.active_learning import select_active_learning_candidates

    try:
        payload = select_active_learning_candidates(
            args.candidates,
            args.model,
            strategy=str(args.strategy),
            n_cases=_required_int(args.n_cases, field_name="n_cases"),
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    response = {
        "kind": "hetkin_ml_active_learning_plan_written",
        "output_path": str(output_path),
        "selected_case_count": payload.get("selected_case_count"),
        "selected_case_ids": payload.get("selected_case_ids"),
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


def _handle_ml_explain_command(args: argparse.Namespace) -> int:
    from hetkin.ml.active_learning import explain_model_prediction
    from hetkin.ml.inference import load_feature_payload

    if args.input is None:
        print("ml explain requires --case or --input", file=sys.stderr)
        return 2
    try:
        features = load_feature_payload(args.input)
        payload = explain_model_prediction(args.model, features)
        payload["features"] = features
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    response = {
        "kind": "hetkin_ml_prediction_explanation_written",
        "output_path": str(output_path),
        "model_id": payload.get("model_id"),
        "target_count": (
            len(payload.get("target_names", []))
            if isinstance(payload.get("target_names"), list)
            else 0
        ),
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


def _handle_ml_kmc_ensemble_command(args: argparse.Namespace) -> int:
    from hetkin.ml.kmc import load_kmc_ensemble_dataset, validate_kmc_ensemble_dataset

    try:
        payload = load_kmc_ensemble_dataset(args.input)
        validation = validate_kmc_ensemble_dataset(payload)
    except (FileNotFoundError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    response = {
        "kind": "hetkin_ml_kmc_ensemble_dataset_written",
        "output_path": str(output_path),
        "row_count": payload.get("row_count"),
        "min_replicates": payload.get("min_replicates"),
        "validation_status": validation.get("status"),
        "boundary": "ensemble summary artifact only; single stochastic trajectories are not truth",
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0 if validation.get("status") == "passed" else 1


def _handle_ml_predict_command(args: argparse.Namespace) -> int:
    from hetkin.ml.inference import load_feature_payload, predict_with_model

    output_path = Path(args.output)
    if output_path.name == "result.json":
        print(
            "ml predict writes ML predictions; use ml_prediction.json, not result.json",
            file=sys.stderr,
        )
        return 2
    try:
        features = load_feature_payload(args.input)
        payload = predict_with_model(args.model, features)
        if bool(args.fallback_run) and payload.get("warnings"):
            fallback_payload = _ml_physics_fallback_payload(Path(args.input))
            payload["fallback_run"] = fallback_payload
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    response = {
        "kind": "hetkin_ml_prediction_written",
        "output_path": str(output_path),
        "model_id": payload.get("model_id"),
        "domain_score": payload.get("domain_score"),
        "warning_count": (
            len(payload.get("warnings", [])) if isinstance(payload.get("warnings"), list) else 0
        ),
        "fallback_run_executed": bool(payload.get("fallback_run")),
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0


def _handle_ml_propose_parameters_command(args: argparse.Namespace) -> int:
    from hetkin.ml.proposals import validate_parameter_proposal, write_parameter_proposal

    try:
        output_path = write_parameter_proposal(
            args.input,
            args.output,
            proposal_id=str(args.proposal_id),
            model_id=str(args.model_id),
            baseline_uncertainty=float(args.baseline_uncertainty),
            max_uncertainty=float(args.max_uncertainty),
            max_ood_score=float(args.max_ood_score),
        )
        validation = validate_parameter_proposal(output_path)
    except (FileNotFoundError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    response: dict[str, object] = {
        "kind": "hetkin_ml_parameter_proposal_written",
        "output_path": str(output_path),
        "patch_path": str(output_path.with_name("parameter_set.patch.json")),
        "validation_status": validation.get("status"),
        "boundary": "offline review artifact only; does not replace hetkin run",
    }
    priors_path = output_path.with_name("inference_priors.patch.json")
    if priors_path.exists():
        response["inference_priors_patch_path"] = str(priors_path)
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0 if validation.get("status") == "passed" else 1


def _handle_ml_train_command(args: argparse.Namespace) -> int:
    from hetkin.ml.training import train_steady_surrogate

    model_family = str(args.model)
    try:
        payload = train_steady_surrogate(
            args.dataset,
            args.output,
            model_id=f"steady_surrogate_{model_family}",
            model_family=model_family,
            ridge_alpha=_required_float(args.ridge_alpha, field_name="ridge_alpha"),
            epochs=_required_int(args.epochs, field_name="epochs"),
            hidden_dim=_required_int(args.hidden_size, field_name="hidden_size"),
            learning_rate=_required_float(args.learning_rate, field_name="learning_rate"),
            seed=_required_int(args.seed, field_name="seed"),
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _handle_ml_transient_report_command(args: argparse.Namespace) -> int:
    from hetkin.ml.transient import (
        validate_transient_residual_report,
        write_transient_residual_report,
    )

    try:
        output_path = write_transient_residual_report(args.input, args.output)
        validation = validate_transient_residual_report(output_path)
    except (FileNotFoundError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    response = {
        "kind": "hetkin_ml_transient_residual_report_written",
        "output_path": str(output_path),
        "validation_status": validation.get("status"),
        "boundary": "provisional calibration artifact only; does not replace the ODE solver",
    }
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0 if validation.get("status") == "passed" else 1


def _handle_ml_validate_command(args: argparse.Namespace) -> int:
    from hetkin.ml.datasets import load_dataset
    from hetkin.ml.models import load_surrogate_model
    from hetkin.ml.training import regression_metrics

    try:
        rows = load_dataset(args.dataset)
        rows = _filter_ml_rows_by_split(rows, dataset_path=Path(args.dataset), split=args.split)
        rows = _ml_supervised_rows(rows)
        model = load_surrogate_model(args.model)
        predictions: list[Mapping[str, float]] = []
        targets: list[Mapping[str, float]] = []
        for row in rows:
            features = {
                str(name): _required_float(value, field_name=f"features[{name}]")
                for name, value in dict(row["features"]).items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            prediction, _uncertainty = model.predict(features)
            target = {
                str(name): _required_float(value, field_name=f"targets[{name}]")
                for name, value in dict(row["targets"]).items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            predictions.append(prediction)
            targets.append(target)
        metrics = regression_metrics(predictions, targets, target_names=model.target_names)
        warnings: list[str] = []
        if not rows:
            warnings.append("validation split has no supervised rows")
        status = "ml-validated-in-domain" if rows and not warnings else "ml-trained-local"
        payload = {
            "kind": "hetkin_ml_validation_report",
            "model_id": model.model_id,
            "model_type": model.model_type,
            "training_data_hash": model.training_data_hash,
            "validation_status": status,
            "split": args.split,
            "row_count": len(rows),
            "target_names": list(model.target_names),
            "metrics": metrics,
            "warnings": warnings,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        if args.figure is not None:
            figure_path = _write_ml_validation_figure(
                predictions,
                targets,
                target_names=model.target_names,
                output_path=Path(args.figure),
            )
            payload["figure_path"] = str(figure_path)
        if args.calibration_figure is not None:
            calibration_path = _write_ml_calibration_figure(
                predictions,
                targets,
                target_names=model.target_names,
                output_path=Path(args.calibration_figure),
            )
            payload["calibration_figure_path"] = str(calibration_path)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        payload["output_path"] = str(output_path)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _ml_physics_fallback_payload(input_path: Path) -> dict[str, object]:
    problem_path = _shared._resolve_problem_input_path(input_path)
    problem = _shared._load_problem_from_path(problem_path)
    compiled = _shared.compile_problem(problem)
    prepared = _shared.prepare_run(compiled)
    result = _shared.run(prepared)
    payload: dict[str, object] = {
        "executed": True,
        "status": result.status.value,
        "input_path": str(problem_path),
        "result_kind": type(result).__name__,
    }
    if result.failure is not None:
        payload["failure"] = asdict(result.failure)
        return payload
    try:
        payload["canonical_output"] = _shared.dump_schema_payload(
            _shared.to_canonical_output(result)
        )
    except _shared.ExecutionOutputAdapterError as exc:
        payload["canonical_output_error"] = str(exc)
    return payload


def _ml_supervised_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    supervised: list[dict[str, Any]] = []
    for row in rows:
        if row.get("source_status") not in {"passed", "succeeded"}:
            continue
        if not isinstance(row.get("features"), Mapping):
            continue
        if not isinstance(row.get("targets"), Mapping) or not row["targets"]:
            continue
        supervised.append(row)
    return supervised


def _write_ml_calibration_figure(
    predictions: list[Mapping[str, float]],
    targets: list[Mapping[str, float]],
    *,
    target_names: tuple[str, ...],
    output_path: Path,
) -> Path:
    absolute_errors: list[float] = []
    for prediction, target in zip(predictions, targets, strict=True):
        for name in target_names:
            if name in prediction and name in target:
                absolute_errors.append(
                    abs(
                        _required_float(prediction[name], field_name=f"prediction[{name}]")
                        - _required_float(target[name], field_name=f"target[{name}]")
                    )
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure

    theme = configure_matplotlib(dpi=300)
    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    if absolute_errors:
        ordered = sorted(absolute_errors)
        quantiles = [(index + 1) / len(ordered) for index in range(len(ordered))]
        ax.plot(ordered, quantiles, marker="o", color=theme.positive_color, linewidth=1.4)
        ax.set_xlabel("Absolute prediction error")
        ax.set_ylabel("Empirical cumulative fraction")
    else:
        ax.text(0.5, 0.5, "no supervised rows", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title("HetKin ML residual calibration")
    finalize_figure(fig)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return output_path


def _write_ml_validation_figure(
    predictions: list[Mapping[str, float]],
    targets: list[Mapping[str, float]],
    *,
    target_names: tuple[str, ...],
    output_path: Path,
) -> Path:
    values_x: list[float] = []
    values_y: list[float] = []
    for prediction, target in zip(predictions, targets, strict=True):
        for name in target_names:
            if name in prediction and name in target:
                values_x.append(_required_float(target[name], field_name=f"target[{name}]"))
                values_y.append(_required_float(prediction[name], field_name=f"prediction[{name}]"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure

    theme = configure_matplotlib(dpi=300)
    fig, ax = plt.subplots(figsize=(4.2, 4.2), layout="constrained")
    if values_x and values_y:
        ax.scatter(
            values_x,
            values_y,
            s=22,
            alpha=0.85,
            color=theme.positive_color,
            edgecolor=theme.axes_facecolor,
            linewidth=0.4,
        )
        lower = min(min(values_x), min(values_y))
        upper = max(max(values_x), max(values_y))
        if lower == upper:
            lower -= 1.0
            upper += 1.0
        ax.plot([lower, upper], [lower, upper], "--", color=theme.spine_color, linewidth=0.9)
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
    else:
        ax.text(0.5, 0.5, "no supervised rows", ha="center", va="center")
        ax.set_axis_off()
    ax.set_xlabel("Reference target")
    ax.set_ylabel("ML prediction")
    ax.set_title("HetKin ML validation")
    finalize_figure(fig)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return output_path


def _add_ml_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``ml`` command parser."""

    ml_parser = subparsers.add_parser(
        "ml",
        help="Train, validate, and run optional ML surrogates without replacing hetkin run.",
    )
    ml_subparsers = ml_parser.add_subparsers(dest="ml_command", required=True)

    ml_train_parser = ml_subparsers.add_parser(
        "train",
        help="Train a bounded steady-state surrogate from a HetKin ML dataset.",
    )
    ml_train_parser.add_argument("dataset", help="Dataset directory or dataset.jsonl path.")
    ml_train_parser.add_argument(
        "--task",
        default="steady_surrogate",
        choices=("steady_surrogate",),
        help="Training task. The first public task is steady_surrogate.",
    )
    ml_train_parser.add_argument(
        "--model",
        default="linear",
        choices=("linear", "mlp"),
        help="Model family. linear is deterministic ridge; mlp is a bounded NumPy/JAX-ready MLP.",
    )
    ml_train_parser.add_argument("--output", required=True, help="Output model directory.")
    ml_train_parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1.0e-8,
        help="Ridge regularization for the deterministic linear baseline.",
    )
    ml_train_parser.add_argument(
        "--epochs",
        type=int,
        default=250,
        help="Training epochs for the MLP surrogate.",
    )
    ml_train_parser.add_argument(
        "--hidden-size",
        type=int,
        default=16,
        help="Hidden-layer size for the MLP surrogate.",
    )
    ml_train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=1.0e-2,
        help="Learning rate for the MLP surrogate.",
    )
    ml_train_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for ML training.",
    )
    ml_train_parser.set_defaults(handler=_handle_ml_train_command)

    ml_validate_parser = ml_subparsers.add_parser(
        "validate",
        help="Validate a local ML model against a HetKin ML dataset.",
    )
    ml_validate_parser.add_argument("model", help="Model directory or model.json path.")
    ml_validate_parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset directory or dataset.jsonl path.",
    )
    ml_validate_parser.add_argument(
        "--split",
        default=None,
        choices=("train", "val", "test"),
        help="Optional split file under dataset/splits to validate.",
    )
    ml_validate_parser.add_argument(
        "--calibration-figure",
        default=None,
        help="Optional uncertainty calibration figure path for supervised validation rows.",
    )
    ml_validate_parser.add_argument(
        "--output",
        default=None,
        help="Optional validation report JSON path.",
    )
    ml_validate_parser.add_argument(
        "--figure",
        default=None,
        help="Optional prediction-vs-reference figure path for supervised validation rows.",
    )
    ml_validate_parser.set_defaults(handler=_handle_ml_validate_command)

    ml_predict_parser = ml_subparsers.add_parser(
        "predict",
        help="Write ml_prediction.json from a feature payload or canonical case.",
    )
    ml_predict_parser.add_argument("input", help="Feature JSON, problem file, or case directory.")
    ml_predict_parser.add_argument(
        "--model",
        required=True,
        help="Model directory or model.json path.",
    )
    ml_predict_parser.add_argument(
        "--output",
        required=True,
        help="Prediction output path. Use ml_prediction.json, not result.json.",
    )
    ml_predict_parser.add_argument(
        "--fallback-run",
        action="store_true",
        help="Run the physical solver when the ML prediction is outside its training domain.",
    )
    ml_predict_parser.set_defaults(handler=_handle_ml_predict_command)

    ml_active_parser = ml_subparsers.add_parser(
        "active-learn",
        help="Prioritize candidate cases by ML uncertainty/domain diagnostics.",
    )
    ml_active_parser.add_argument(
        "candidates",
        help="Candidate JSON/JSONL payload or canonical batch map with case features.",
    )
    ml_active_parser.add_argument(
        "--model",
        required=True,
        help="Model directory or model.json path.",
    )
    ml_active_parser.add_argument(
        "--strategy",
        default="uncertainty",
        choices=("uncertainty", "domain", "expected-improvement", "hybrid"),
        help="Candidate ranking strategy.",
    )
    ml_active_parser.add_argument(
        "--n-cases",
        type=int,
        default=32,
        help="Maximum number of candidate cases to select.",
    )
    ml_active_parser.add_argument(
        "--output",
        required=True,
        help="Output active-learning plan JSON path.",
    )
    ml_active_parser.set_defaults(handler=_handle_ml_active_learn_command)

    ml_proposal_parser = ml_subparsers.add_parser(
        "propose-parameters",
        help="Write an offline parameter proposal artifact for explicit review.",
    )
    ml_proposal_parser.add_argument(
        "input",
        help="Feature JSON or MLIPBundle payload for the offline parameter-proposal adapter.",
    )
    ml_proposal_parser.add_argument(
        "--output",
        required=True,
        help="Output parameter proposal JSON path; this is not a canonical ParameterSet.",
    )
    ml_proposal_parser.add_argument(
        "--proposal-id",
        default="parameter_proposal_v1",
        help="Identifier recorded in the proposal artifact.",
    )
    ml_proposal_parser.add_argument(
        "--model-id",
        default="offline_structure_to_parameter_adapter",
        help="Offline adapter identifier recorded in the proposal artifact.",
    )
    ml_proposal_parser.add_argument(
        "--baseline-uncertainty",
        type=float,
        default=0.05,
        help="Baseline aleatoric DFT/functional floor (eV) combined in quadrature with MLIP std.",
    )
    ml_proposal_parser.add_argument(
        "--max-uncertainty",
        type=float,
        default=0.50,
        help="Uncertainty warning threshold (eV) for MLIP proposal guardrails.",
    )
    ml_proposal_parser.add_argument(
        "--max-ood-score",
        type=float,
        default=3.0,
        help="Latent-space OOD threshold for MLIP proposal guardrails.",
    )
    ml_proposal_parser.set_defaults(handler=_handle_ml_propose_parameters_command)

    ml_transient_parser = ml_subparsers.add_parser(
        "transient-report",
        help="Write a provisional transient residual report from trajectory rows.",
    )
    ml_transient_parser.add_argument(
        "input",
        help="Trajectory JSON/JSONL with predicted/reference values.",
    )
    ml_transient_parser.add_argument(
        "--output",
        required=True,
        help="Output transient residual report JSON path.",
    )
    ml_transient_parser.set_defaults(handler=_handle_ml_transient_report_command)

    ml_kmc_parser = ml_subparsers.add_parser(
        "kmc-ensemble",
        help="Normalize and validate a provisional KMC ensemble-summary dataset.",
    )
    ml_kmc_parser.add_argument(
        "input",
        help="KMC ensemble dataset directory, dataset JSON, or JSONL row file.",
    )
    ml_kmc_parser.add_argument(
        "--output",
        required=True,
        help="Output normalized KMC ensemble dataset JSON path.",
    )
    ml_kmc_parser.set_defaults(handler=_handle_ml_kmc_ensemble_command)

    ml_explain_parser = ml_subparsers.add_parser(
        "explain",
        help="Explain one linear surrogate prediction without claiming physical sensitivity.",
    )
    ml_explain_parser.add_argument("model", help="Model directory or model.json path.")
    ml_explain_parser.add_argument(
        "--case",
        dest="input",
        default=None,
        help="Canonical case directory/problem or feature JSON to explain.",
    )
    ml_explain_parser.add_argument(
        "--input",
        dest="input",
        default=None,
        help="Feature JSON, problem file, or case directory to explain.",
    )
    ml_explain_parser.add_argument(
        "--output",
        required=True,
        help="Output explanation JSON path.",
    )
    ml_explain_parser.set_defaults(handler=_handle_ml_explain_command)


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)
