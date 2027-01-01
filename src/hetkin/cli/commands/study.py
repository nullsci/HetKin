"""HetKin CLI — the ``study`` command group."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import itertools
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, cast

from hetkin.cli._bootstrap import _required_int
import hetkin.cli._shared as _shared

if TYPE_CHECKING:
    from hetkin.cli._shared import (
        StudyDefinition,
        StudyValidationReport,
    )


def _require_config_keys(
    cfg: Mapping[str, object],
    required: Mapping[str, str],
    *,
    command: str,
) -> None:
    """Raise a clear usage error naming missing keys and their units."""

    missing = sorted(set(required) - set(cfg))
    if missing:
        details = "; ".join(f"{key} ({required[key]})" for key in missing)
        raise ValueError(
            f"{command} input is a dedicated configuration file (not study.yaml) and is "
            f"missing required key(s): {details}"
        )


_EDL_REQUIRED_KEYS: dict[str, str] = {
    "species": "list of ion species names",
    "diffusivities": "diffusivity per species, m^2/s",
    "charges": "charge number per species, elementary charge units (e)",
    "bulk_concentrations": "bulk concentration per species, mol/m^3",
}

_GDE_REQUIRED_KEYS: dict[str, str] = {
    "problem": "inline canonical problem mapping or problem file path relative to the config",
    "gas_layer": "gas-diffusion layer definition (mapping with 'regions' or a region list)",
    "boundary_layer": (
        "boundary-layer definition (species; diffusivities in m^2/s; charges in "
        "elementary charge units; bulk_concentrations in mol/m^3)"
    ),
    "gas_diffusivities_m2_s": "gas diffusivity per species, m^2/s",
    "henry_constants_mol_m3_bar": "Henry constant per species, mol/(m^3 bar)",
    "feed_partial_pressures_bar": "feed partial pressure per species, bar",
}

_BEEF_REQUIRED_KEYS: dict[str, str] = {
    "energies": "BEEF-vdW energy ensemble in eV, shape (n_beef, n_species)",
}


def _build_inference_problem(input_path: Path, spec: dict[str, object]) -> Any:
    """Build an :class:`InferenceProblem` from a problem file + inference spec."""
    from hetkin.inference import (
        ChannelObservationModel,
        ExperimentProtocol,
        InferenceProblem,
    )

    problem = _shared._load_problem_with_runtime_overrides(
        input_path,
        overrides=_shared._load_runtime_overrides(
            _shared._resolve_runtime_selection(input_path, explicit_runtime_path=None)
        ),
    )
    compiled = _shared.compile_problem(problem)
    if not isinstance(compiled, _shared.CompiledMeanfieldProblem):
        raise ValueError("inference requires a meanfield problem")
    model = compiled.build_model()
    protocol_payload = spec.get("protocol")
    observation_payload = spec.get("observation")
    data_payload = spec.get("data")
    if not isinstance(protocol_payload, Mapping) or not isinstance(observation_payload, Mapping):
        raise TypeError("inference spec protocol and observation must be mappings")
    if not isinstance(data_payload, Mapping):
        raise TypeError("inference spec data must be a mapping")
    protocol = ExperimentProtocol.from_dict(protocol_payload)
    observation = ChannelObservationModel.from_dict(observation_payload)
    data = {str(k): float(cast(Any, v)) for k, v in data_payload.items()}
    noise_std = spec.get("noise_std", 1.0)
    if isinstance(noise_std, dict):
        noise_std = {str(k): float(v) for k, v in noise_std.items()}
    else:
        noise_std = float(cast(Any, noise_std))
    parameter_slots = tuple(
        str(slot)
        for slot in cast(list[object] | tuple[object, ...], spec.get("parameter_slots", []))
    )
    return InferenceProblem(
        model=model,
        protocol=protocol,
        observation=observation,
        data=data,
        noise_std=noise_std,
        parameter_slots=parameter_slots,
    )


def _cli_output_paths(
    output: str | None, default_dir: Path, default_name: str
) -> tuple[Path, Path]:
    """Resolve a JSON summary path and the standard artifact directory."""
    if output is None:
        artifact_dir = default_dir / f"{default_name}.artifacts"
        return artifact_dir / "summary.json", artifact_dir
    path = Path(output)
    if path.suffix.lower() in {".json", ".yaml", ".yml"}:
        return path, path.parent / f"{path.stem}.artifacts"
    return path / "summary.json", path


def _handle_compare_mechanisms_command(args: argparse.Namespace) -> int:
    try:
        import dataclasses

        from hetkin.inference import compare_mechanisms

        first, second = Path(args.study_a), Path(args.study_b)
        matrices = {
            first.stem: _load_mechanism_matrix(first),
            second.stem: _load_mechanism_matrix(second),
        }
        results = compare_mechanisms(matrices)
        payload = {
            "kind": "mechanism_comparison",
            "status": "experimental",
            "experimental": True,
            "seed": 0 if args.seed is None else args.seed,
            "mechanisms": [dataclasses.asdict(result) for result in results],
            "results": [dataclasses.asdict(result) for result in results],
            "ranking": [result.name for result in results],
            "message": "predictive comparison only; no claim of physical parity",
        }
        output_path, artifact_dir = _cli_output_paths(args.output, Path.cwd(), "comparison")
        writer = _shared.StudyArtifactWriter(artifact_dir)
        writer.write_evidence(
            "comparison", payload, seed=payload["seed"], provenance={"source": "hetkin.cli"}
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"mechanism comparison failed: {exc}", file=sys.stderr)
        return 2


def _handle_design_command(args: argparse.Namespace) -> int:
    path = Path(args.input)
    try:
        if args.n_experiments <= 0:
            raise ValueError("--n-experiments must be greater than zero")
        study, _ = _load_study_cli(path)
        seed = _study_seed(study, args.seed)
        design = getattr(study, "design", None)
        declared = getattr(design, "n_experiments", None)
        variables = tuple(getattr(design, "variables", ()))
        if (
            args.objective == "information_gain"
            and not args.dry_run
            and study.inference is not None
        ):
            import numpy as np

            from hetkin.compile import (
                compile_study_likelihood,
                study_controls_with_overrides,
            )
            from hetkin.design import linear_gaussian_eig

            likelihood = compile_study_likelihood(study)
            reference = likelihood.reference_vector()
            prior_covariance = likelihood.prior_covariance()
            noise = likelihood.noise_vector()
            # Deterministic candidate set: linspace over each variable's bounds,
            # crossed when several variables exist, capped by n_experiments.
            grids = [
                (
                    np.linspace(
                        float(variable.bounds[0]), float(variable.bounds[1]), args.n_experiments
                    )
                    if args.n_experiments > 1
                    else np.asarray([(float(variable.bounds[0]) + float(variable.bounds[1])) / 2.0])
                )
                for variable in variables
            ]
            names = [variable.name for variable in variables]
            paths = {variable.name: variable.path for variable in variables}
            if grids:
                candidate_values = [
                    {name: float(value) for name, value in zip(names, combination, strict=True)}
                    for combination in itertools.islice(
                        itertools.product(*grids), args.n_experiments
                    )
                ]
            else:
                candidate_values = [{}]
            scored: list[dict[str, object]] = []
            for candidate_index, assignment in enumerate(candidate_values):
                controls = study_controls_with_overrides(
                    study,
                    {paths[name]: value for name, value in assignment.items()},
                )
                jac_diag: dict[str, object] = {}
                jacobian = likelihood.jacobian(reference, controls=controls, diagnostics=jac_diag)
                eig = linear_gaussian_eig(prior_covariance, jacobian, noise_std=noise)
                scored.append(
                    {
                        "label": f"candidate-{candidate_index + 1:03d}",
                        "variables": assignment,
                        "expected_information_gain": float(eig),
                        "objective": "information_gain",
                        "executable": True,
                        "gradient_backend": jac_diag.get("gradient_backend", "unknown"),
                    }
                )
            scored.sort(key=lambda item: -float(cast(float, item["expected_information_gain"])))
            backends = sorted({str(item.get("gradient_backend", "unknown")) for item in scored})
            payload = {
                "kind": "design",
                "status": "executed",
                "experimental": True,
                "physical_execution": True,
                "dry_run": False,
                "study_name": getattr(study, "name", "study"),
                "seed": seed,
                "objective": args.objective,
                "n_experiments": args.n_experiments,
                "declared_n_experiments": declared,
                "candidates": scored,
                "gradient_backend": backends[0] if len(backends) == 1 else "mixed",
                "gradient_backends": backends,
                "prior_standard_deviations": list(likelihood.prior_std),
                "message": (
                    "physical experiment design: each candidate re-executes the coupled study "
                    "likelihood under overridden protocol paths and scores the linear-gaussian "
                    "expected information gain; ranked candidates are suggestions, not guarantees"
                ),
            }
            payload = _write_study_cli_output(
                args.output,
                default_dir=path.parent,
                default_name="design",
                study=study,
                payload=payload,
                artifact_kind="design",
                seed=seed,
            )
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        payload = _study_workflow_payload(study, kind="design", seed=seed, dry_run=args.dry_run)
        candidates: list[dict[str, object]] = []
        for index in range(args.n_experiments):
            values = {variable.name: float(sum(variable.bounds) / 2.0) for variable in variables}
            candidates.append(
                {
                    "label": f"candidate-{index + 1:03d}",
                    "variables": values,
                    "objective": args.objective,
                    "executable": False,
                }
            )
        payload.update(
            {
                "objective": args.objective,
                "n_experiments": args.n_experiments,
                "declared_n_experiments": declared,
                "candidates": candidates,
                "message": (
                    "dry-run only; no physical study executed"
                    if args.dry_run
                    else "no executable design path for this study; information_gain requires an "
                    "inference section and a non-dry run"
                ),
            }
        )
        payload = _write_study_cli_output(
            args.output,
            default_dir=path.parent,
            default_name="design",
            study=study,
            payload=payload,
            artifact_kind="design",
            seed=seed,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        NotImplementedError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"design failed: {exc}", file=sys.stderr)
        return 2


def _handle_design_next_command(args: argparse.Namespace) -> int:
    try:
        from hetkin.inference import ExperimentProtocol, design_next, information_gain_summary

        input_path = _shared._resolve_problem_input_path(Path(args.input))
        spec = _load_inference_spec(Path(args.spec))
        problem = _build_inference_problem(input_path, spec)
        candidates_payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
        if not isinstance(candidates_payload, list):
            raise ValueError("--candidates must be a JSON list of ExperimentProtocol objects")
        candidates = [ExperimentProtocol.from_dict(item) for item in candidates_payload]
        ranked = design_next(problem, candidates, objective=args.objective)
        payload = information_gain_summary(ranked)
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _handle_fit_command(args: argparse.Namespace) -> int:
    if args.spec is None:
        try:
            path = Path(args.input)
            study, _ = _load_study_cli(path)
            seed = _study_seed(study, args.seed)
            if not args.dry_run and study.inference is not None:
                import numpy as np

                from hetkin.compile import compile_study_likelihood

                likelihood = compile_study_likelihood(study)
                if args.maxiter < 1:
                    raise ValueError("--maxiter must be at least 1")
                fit = likelihood.map_estimate(maxiter=args.maxiter)
                covariance, laplace_diagnostics = likelihood.laplace_covariance(
                    np.asarray(list(fit.parameters.values()), dtype=float)
                )
                names = likelihood.binding_names()
                payload: dict[str, object] = {
                    "kind": "fit",
                    "method": "map",
                    "status": "executed",
                    "experimental": True,
                    "physical_execution": True,
                    "dry_run": False,
                    "study_name": getattr(study, "name", "study"),
                    "study_input": str(path),
                    "seed": seed,
                    "converged": fit.converged,
                    "n_iterations": fit.n_iterations,
                    "log_likelihood": fit.log_likelihood,
                    "log_prior": fit.diagnostics.get("log_prior"),
                    "parameters": fit.parameters,
                    "parameter_names": list(names),
                    "slots": {
                        name: binding.slot
                        for name, binding in zip(names, likelihood.bindings, strict=True)
                    },
                    "marginal_std": {
                        name: float(np.sqrt(max(covariance[i, i], 0.0)))
                        for i, name in enumerate(names)
                    },
                    "prior_standard_deviations": list(likelihood.prior_std),
                    "measurement_times_s": {
                        entry.name: list(entry.channel.measurement_times_s)
                        for entry in likelihood.channels
                    },
                    "forward_model": "coupled study execution (protocol-aware)",
                    "message": (
                        "physical MAP fit through the compiled study likelihood; uncertainty "
                        "is the Laplace (gaussian) approximation around the MAP"
                    ),
                }
                payload = _write_study_cli_output(
                    args.output,
                    default_dir=path.parent,
                    default_name="fit",
                    study=study,
                    payload=payload,
                    artifact_kind="fit",
                    seed=seed,
                )
                print(json.dumps(payload, indent=2, sort_keys=True))
                return 0
            inference = getattr(study, "inference", None)
            payload = _study_workflow_payload(study, kind="fit", seed=seed, dry_run=args.dry_run)
            payload.update(
                {
                    "method": args.method,
                    "parameter_names": sorted(getattr(inference, "parameters", {}).keys()),
                    "message": (
                        "dry-run only; no physical fit executed"
                        if args.dry_run
                        else "no inference section present; nothing to fit physically"
                    ),
                }
            )
            payload = _write_study_cli_output(
                args.output,
                default_dir=path.parent,
                default_name="fit",
                study=study,
                payload=payload,
                artifact_kind="fit",
                seed=seed,
            )
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        except (
            FileNotFoundError,
            _shared.SchemaValidationError,
            NotImplementedError,
            TypeError,
            ValueError,
        ) as exc:
            print(f"study fit failed: {exc}", file=sys.stderr)
            return 2
    try:
        input_path = _shared._resolve_problem_input_path(Path(args.input))
        spec = _load_inference_spec(Path(args.spec))
        problem = _build_inference_problem(input_path, spec)
        result = problem.map_estimate()
        payload = {
            "method": "map",
            "converged": result.converged,
            "n_iterations": result.n_iterations,
            "log_likelihood": result.log_likelihood,
            "parameters": result.parameters,
            "message": result.message,
        }
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _handle_identify_command(args: argparse.Namespace) -> int:
    if args.spec is None or args.candidates is None:
        try:
            fit_payload = _load_fit_payload(Path(args.input))
            fit_path = Path(args.input)
            seed = 0 if args.seed is None else _required_int(args.seed, field_name="seed")
            parameters = fit_payload.get("parameter_names", fit_payload.get("parameters", {}))
            if isinstance(parameters, Mapping):
                declared_order = fit_payload.get("parameter_names")
                names = (
                    [str(name) for name in declared_order]
                    if isinstance(declared_order, (list, tuple))
                    and set(str(name) for name in declared_order)
                    == set(str(name) for name in parameters)
                    else [str(name) for name in parameters]
                )
            else:
                names = (
                    [str(name) for name in parameters]
                    if isinstance(parameters, (list, tuple))
                    else []
                )
            study_input = fit_payload.get("study_input")
            if (
                not args.dry_run
                and study_input
                and fit_payload.get("physical_execution") is True
                and isinstance(fit_payload.get("parameters"), Mapping)
            ):
                import numpy as np

                from hetkin.compile import compile_study_likelihood
                from hetkin.inference import fim_spectrum, parameter_correlations

                study, _ = _load_study_cli(Path(str(study_input)))
                likelihood = compile_study_likelihood(study)
                if list(likelihood.binding_names()) != names:
                    raise ValueError(
                        "fit artifact parameter order does not match the study inference section"
                    )
                parameter_mapping = cast(dict[str, float], fit_payload["parameters"])
                vector = np.asarray([parameter_mapping[name] for name in names], dtype=float)
                jac_diag: dict[str, object] = {}
                jacobian = likelihood.jacobian(vector, diagnostics=jac_diag)
                noise = likelihood.noise_vector()
                information = (jacobian / noise[:, None]).T @ (jacobian / noise[:, None])
                spectrum = fim_spectrum(information)
                rank = int(cast(int, spectrum["rank"]))
                correlations = parameter_correlations(information)
                backend = str(jac_diag.get("gradient_backend", "finite_difference"))
                payload = {
                    "kind": "identifiability",
                    "status": "executed",
                    "experimental": True,
                    "physical_execution": True,
                    "dry_run": False,
                    "seed": seed,
                    "parameters": names,
                    "rank": int(rank),
                    "identifiable": int(rank) == len(names),
                    "fim_spectrum": spectrum,
                    "gradient_backend": backend,
                    "correlations": {
                        names[i]: {names[j]: float(correlations[i, j]) for j in range(len(names))}
                        for i in range(len(names))
                    },
                    "message": (
                        "physical identifiability from the compiled study likelihood jacobian "
                        f"({backend}); FIM rank equals the parameter count means "
                        "locally identifiable at the fit point"
                    ),
                }
                if "fallback_reason" in jac_diag:
                    payload["fallback_reason"] = jac_diag["fallback_reason"]
            else:
                payload = {
                    "kind": "identifiability",
                    "status": "validated" if args.dry_run else "experimental",
                    "experimental": True,
                    "dry_run": bool(args.dry_run),
                    "seed": seed,
                    "parameters": [str(name) for name in names],
                    "rank": None,
                    "identifiable": None,
                    "message": "identifiability requires compiled observation Jacobians; no physical claim",
                }
            out_path, artifact_dir = _cli_output_paths(
                args.output, fit_path.parent, "identifiability"
            )
            writer = _shared.StudyArtifactWriter(artifact_dir)
            writer.write_evidence(
                "identifiability", payload, seed=seed, provenance={"source": "hetkin.cli"}
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        except (
            FileNotFoundError,
            NotImplementedError,
            TypeError,
            ValueError,
        ) as exc:
            print(f"identifiability failed: {exc}", file=sys.stderr)
            return 2
    try:
        from hetkin.inference import (
            ExperimentProtocol,
            identifiability_summary,
            structural_identifiability,
        )

        input_path = _shared._resolve_problem_input_path(Path(args.input))
        spec = _load_inference_spec(Path(args.spec))
        problem = _build_inference_problem(input_path, spec)
        candidates_payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
        if not isinstance(candidates_payload, list):
            raise ValueError("--candidates must be a JSON list of ExperimentProtocol objects")
        candidates = [ExperimentProtocol.from_dict(item) for item in candidates_payload]
        result = structural_identifiability(problem, candidates, tolerance=args.tolerance)
        legacy_payload = cast(dict[str, object], identifiability_summary(result))
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(legacy_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(legacy_payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _handle_infer_command(args: argparse.Namespace) -> int:
    try:
        input_path = _shared._resolve_problem_input_path(Path(args.input))
        spec = _load_inference_spec(Path(args.spec))
        problem = _build_inference_problem(input_path, spec)
        if args.method == "map":
            result = problem.map_estimate()
            payload = {
                "method": "map",
                "converged": result.converged,
                "n_iterations": result.n_iterations,
                "log_likelihood": result.log_likelihood,
                "parameters": result.parameters,
                "message": result.message,
            }
        else:
            posterior = problem.posterior()
            payload = {
                "method": "posterior",
                "map": {
                    "converged": posterior.map.converged,
                    "log_likelihood": posterior.map.log_likelihood,
                    "parameters": posterior.map.parameters,
                },
                "marginal_std": posterior.marginal_std,
                "covariance": posterior.covariance,
                "correlation": posterior.correlation,
            }
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _initial_waveform_from_protocol(
    wrapper: Any,
    constraints: Any,
    duration: float,
) -> Any:
    from hetkin.design import TwoLevelWaveform
    from hetkin.schema import PeriodicProtocol, PiecewiseConstantProtocol

    proto = getattr(wrapper, "protocol", wrapper)
    period = float(duration)
    if isinstance(proto, PeriodicProtocol):
        period = float(proto.period_s)
        proto = proto.protocol
    bounds = getattr(constraints, "value_bounds", None)
    lo = -0.6 if bounds is None else float(bounds[0])
    hi = 0.0 if bounds is None else float(bounds[1])
    if isinstance(proto, PiecewiseConstantProtocol) and len(proto.values) >= 2:
        t0 = float(proto.times_s[0])
        t1 = float(proto.times_s[1])
        d1 = max(t1 - t0, 1.0e-3)
        d2 = max(period - d1, 1.0e-3)
        v0 = float(cast(Any, proto.values[0]))
        v1 = float(cast(Any, proto.values[1]))
    else:
        d1 = 0.5 * max(period, 1.0e-2)
        d2 = d1
        v0 = 0.75 * lo + 0.25 * hi
        v1 = 0.25 * lo + 0.75 * hi
    if bounds is not None:
        v0 = min(max(v0, lo), hi)
        v1 = min(max(v1, lo), hi)
    return TwoLevelWaveform((v0, v1), (d1, d2))


def _handle_optimize_protocol_command(args: argparse.Namespace) -> int:
    path = Path(args.input)
    try:
        study, _ = _load_study_cli(path)
        raw_constraints = _shared._load_mapping(Path(args.constraints))
        allowed = {
            "value_bounds",
            "charge_bounds",
            "energy_bounds",
            "total_variation_max",
            "slew_rate_max",
        }
        unknown = sorted(set(raw_constraints) - allowed)
        if unknown:
            raise ValueError("unsupported constraint field(s): " + ", ".join(unknown))
        from hetkin.design import TwoLevelWaveform, WaveformConstraints, optimize_protocol

        constraints = WaveformConstraints(
            **cast(
                Any,
                {
                    key: tuple(cast(Any, value)) if key.endswith("_bounds") else value
                    for key, value in raw_constraints.items()
                },
            )
        )
        seed = _study_seed(study, args.seed)
        payload = _study_workflow_payload(
            study, kind="optimize_protocol", seed=seed, dry_run=args.dry_run
        )
        if args.dry_run:
            waveform = TwoLevelWaveform((0.0, 1.0), (1.0, 1.0))
            feasibility = waveform.feasibility(constraints)
            payload.update(
                {
                    "objective": args.objective,
                    "constraints": dict(raw_constraints),
                    "feasible_constraint_schema": True,
                    "protocol": {
                        **waveform.as_dict(),
                        "feasible": feasibility.feasible,
                        "metrics": dict(feasibility.metrics),
                        "violations": dict(feasibility.violations),
                    },
                    "message": "dry-run only; constraints parsed but no physical optimization executed",
                }
            )
        else:
            import diffrax
            import jax
            import jax.numpy as jnp

            from hetkin.compile import CompiledMeanfieldProblem, compile_study
            from hetkin.compile.study_compiler import resolve_study_time_span
            from hetkin.core.components import RuntimeContext, RuntimeControls

            compiled = compile_study(study)
            if not isinstance(compiled.physical_problem, CompiledMeanfieldProblem):
                raise ValueError(
                    "optimize-protocol requires a meanfield physical study; "
                    "pass --dry-run to validate constraints only"
                )
            proto_name: str | None = None
            proto_wrapper: Any = None
            for name, wrapper in study.protocols.items():
                if getattr(wrapper, "kind", "") == "potential" or "potential" in str(name):
                    proto_name = str(name)
                    proto_wrapper = wrapper
                    break
            if proto_name is None or proto_wrapper is None:
                raise ValueError(
                    "optimize-protocol requires a potential protocol in study.protocols"
                )
            start_t, end_t = resolve_study_time_span(
                study, physical_problem=compiled.physical_problem
            )
            initial = _initial_waveform_from_protocol(proto_wrapper, constraints, end_t - start_t)
            target_rxn = None
            if study.design is not None and isinstance(study.design.options, Mapping):
                raw_target = study.design.options.get("target_reaction")
                if raw_target is not None:
                    target_rxn = str(raw_target)

            graph = compiled.graph
            other_controls = RuntimeControls(
                {k: v for k, v in study.protocols.items() if k != proto_name}
            )
            base_params = compiled.parameters
            y0_state = graph.initialize(RuntimeContext())
            solver_obj = diffrax.Kvaerno5()
            pid = diffrax.PIDController(rtol=1.0e-5, atol=1.0e-8)

            p_name: str = proto_name

            class _WaveformSegmentControls:
                def __init__(self, u_scalar: jax.Array) -> None:
                    self._u = u_scalar
                    self.protocols: dict[str, object] = {
                        **other_controls.protocols,
                        p_name: proto_wrapper,
                    }

                def value(self, name: str, time: jax.Array | float) -> object:
                    if name == p_name:
                        return self._u
                    return other_controls.value(name, time)

            def _seg_rhs(t: Any, y: jax.Array, args: Any) -> jax.Array:
                return graph.rhs(
                    jnp.asarray(t),
                    y,
                    base_params,
                    cast(Any, _WaveformSegmentControls(args[0])),
                )

            seg_term = diffrax.ODETerm(_seg_rhs)

            def _sample_obs_block(
                ts: jax.Array, ys: jax.Array, u_val: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                ctrl = cast(Any, _WaveformSegmentControls(u_val))

                def _one(ti: jax.Array, yi: jax.Array) -> tuple[jax.Array, jax.Array]:
                    obs = graph.observables(ti, yi, base_params, ctrl)
                    j_tot = jnp.asarray(
                        obs.get("meanfield.faradaic_current_density_a_m2", 0.0), dtype=float
                    )
                    if target_rxn is not None and (
                        f"meanfield.partial_current_density_a_m2.{target_rxn}" in obs
                    ):
                        j_tgt = jnp.asarray(
                            obs[f"meanfield.partial_current_density_a_m2.{target_rxn}"], dtype=float
                        )
                    else:
                        partials = [
                            jnp.asarray(val, dtype=float)
                            for key, val in obs.items()
                            if str(key).startswith("meanfield.partial_current_density_a_m2.")
                        ]
                        j_tgt = (
                            partials[0]
                            if len(partials) == 1
                            else (
                                jnp.max(jnp.abs(jnp.stack(partials)))
                                if partials
                                else jnp.abs(j_tot)
                            )
                        )
                    return jnp.abs(j_tgt), jnp.abs(j_tot)

                return jax.vmap(_one)(ts, ys)

            @jax.jit
            def _eval_two_level_jax(
                v0: jax.Array, v1: jax.Array, d1: jax.Array, d2: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                t_mid = d1
                t_end = d1 + d2
                ts0 = jnp.linspace(0.0, t_mid, 12)
                sol0 = diffrax.diffeqsolve(
                    seg_term,
                    solver=solver_obj,
                    t0=0.0,
                    t1=t_mid,
                    dt0=jnp.maximum(d1 / 40.0, 1.0e-5),
                    y0=y0_state,
                    args=(v0,),
                    saveat=diffrax.SaveAt(ts=ts0),
                    stepsize_controller=pid,
                    max_steps=65_536,
                    throw=True,
                )
                ys0 = cast(jax.Array, sol0.ys)
                ts1 = jnp.linspace(t_mid, t_end, 12)
                sol1 = diffrax.diffeqsolve(
                    seg_term,
                    solver=solver_obj,
                    t0=t_mid,
                    t1=t_end,
                    dt0=jnp.maximum(d2 / 40.0, 1.0e-5),
                    y0=ys0[-1],
                    args=(v1,),
                    saveat=diffrax.SaveAt(ts=ts1),
                    stepsize_controller=pid,
                    max_steps=65_536,
                    throw=True,
                )
                ys1 = cast(jax.Array, sol1.ys)
                tgt0, tot0 = _sample_obs_block(ts0, ys0, v0)
                tgt1, tot1 = _sample_obs_block(ts1, ys1, v1)
                mean_tgt = (d1 * jnp.mean(tgt0) + d2 * jnp.mean(tgt1)) / jnp.maximum(t_end, 1.0e-12)
                mean_tot = (d1 * jnp.mean(tot0) + d2 * jnp.mean(tot1)) / jnp.maximum(t_end, 1.0e-12)
                return mean_tgt, mean_tot

            def _eval_predictor(waveform: Any) -> dict[str, float]:
                v0, v1 = float(waveform.levels[0]), float(waveform.levels[1])
                d1 = max(float(waveform.durations[0]), 1.0e-4)
                d2 = max(float(waveform.durations[1]), 1.0e-4)
                tgt, tot = _eval_two_level_jax(
                    jnp.asarray(v0, dtype=float),
                    jnp.asarray(v1, dtype=float),
                    jnp.asarray(d1, dtype=float),
                    jnp.asarray(d2, dtype=float),
                )
                target_mag = float(tgt)
                total_mag = float(tot)
                fe = float(min(target_mag / total_mag, 1.0)) if total_mag > 1.0e-12 else 0.0
                return {
                    "target_partial_current": target_mag,
                    "faradaic_efficiency": fe,
                    "energy": float(waveform.energy),
                    "degradation": float(waveform.total_variation),
                }

            opt = optimize_protocol(
                initial,
                predictor=_eval_predictor,
                objective_name=args.objective,
                constraints=constraints,
                n_starts=2,
                seed=seed,
                maxiter=15,
            )
            best_metrics = _eval_predictor(opt.protocol)
            feasibility = opt.protocol.feasibility(constraints)
            payload.update(
                {
                    "status": "executed",
                    "physical_execution": True,
                    "dry_run": False,
                    "target_protocol": proto_name,
                    "objective": args.objective,
                    "objective_value": float(opt.objective),
                    "optimizer_success": bool(opt.success),
                    "constraints": dict(raw_constraints),
                    "feasible_constraint_schema": True,
                    "metrics": best_metrics,
                    "diagnostics": dict(opt.diagnostics),
                    "protocol": {
                        **opt.protocol.as_dict(),
                        "feasible": bool(feasibility.feasible),
                        "metrics": dict(feasibility.metrics),
                        "violations": dict(feasibility.violations),
                    },
                    "message": (
                        "physical protocol optimization using optimize_protocol over coupled "
                        "study execution"
                    ),
                }
            )
        payload = _write_study_cli_output(
            args.output,
            default_dir=path.parent,
            default_name="protocol",
            study=study,
            payload=payload,
            artifact_kind="design",
            seed=seed,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(f"optimize-protocol failed: {exc}", file=sys.stderr)
        return 2


def _handle_posterior_sample_command(args: argparse.Namespace) -> int:
    try:
        payload = _load_fit_payload(Path(args.fit))
        seed = 0 if args.seed is None else _required_int(args.seed, field_name="seed")
        if args.n_samples <= 0 or args.warmup < 0:
            raise ValueError("--n-samples must be positive and --warmup must be non-negative")
        parameters = payload.get("parameters")
        if isinstance(parameters, Mapping):
            declared_order = payload.get("parameter_names")
            if isinstance(declared_order, (list, tuple)) and set(
                str(name) for name in declared_order
            ) == set(str(name) for name in parameters):
                parameter_names = [str(name) for name in declared_order]
                parameter_values = [float(parameters[name]) for name in parameter_names]
            else:
                parameter_names = [str(name) for name in parameters]
                parameter_values = [float(value) for value in parameters.values()]
        else:
            parameter_names = []
            parameter_values = []
        result_payload: dict[str, object] = {
            "kind": "posterior_sample",
            "method": args.method,
            "status": "validated" if args.dry_run else "experimental",
            "experimental": True,
            "dry_run": bool(args.dry_run),
            "seed": seed,
            "parameter_names": parameter_names,
            "n_samples": args.n_samples,
            "warmup": args.warmup,
            "samples": [],
            "message": "dry-run only; posterior sampling requires a compiled study likelihood",
        }
        if not args.dry_run:
            if not parameter_values:
                raise ValueError(
                    "fit artifact has no numeric parameters; use --dry-run or provide a completed fit"
                )
            study_input = payload.get("study_input")
            use_physical = bool(study_input) and payload.get("physical_execution") is True
            if not use_physical:
                raise ValueError(
                    "posterior sample requires a physically executed fit artifact "
                    "(re-run with --dry-run only to validate inputs)"
                )
            import jax.numpy as jnp
            import numpy as np

            from hetkin.compile import compile_study_likelihood
            from hetkin.inference import sample_hmc, sample_nuts

            study, _ = _load_study_cli(Path(str(study_input)))
            likelihood = compile_study_likelihood(study)
            names = likelihood.binding_names()
            if list(names) != parameter_names:
                raise ValueError(
                    "fit artifact parameter order does not match the study inference section"
                )
            center = np.asarray(parameter_values, dtype=float)
            covariance, jac_diag = likelihood.laplace_covariance(center)
            sym_cov = 0.5 * (covariance + covariance.T)
            jitter = max(float(np.max(np.diag(sym_cov))) if sym_cov.size else 1.0, 1.0) * 1.0e-12
            chol = np.linalg.cholesky(sym_cov + jitter * np.eye(center.size))

            gradient_backend = "finite_difference"
            jit_vag: Any = None
            if likelihood.runner is None and likelihood._graph is not None:
                try:
                    _, candidate_vag, _ = likelihood._jax_kernels_for(None)
                    test_val, test_grad = candidate_vag(jnp.asarray(center, dtype=float))
                    if np.isfinite(float(test_val)) and np.all(np.isfinite(np.asarray(test_grad))):
                        jit_vag = candidate_vag
                        gradient_backend = "jax_autodiff"
                except (RuntimeError, ValueError, TypeError, ArithmeticError, NotImplementedError):
                    jit_vag = None

            last_eval: list[tuple[bytes, float, np.ndarray] | None] = [None]

            def _eval_whitened(z_vec: np.ndarray) -> tuple[float, np.ndarray]:
                z_arr = np.asarray(z_vec, dtype=float)
                key = z_arr.tobytes()
                cached = last_eval[0]
                if cached is not None and cached[0] == key:
                    return cached[1], cached[2]
                x_arr = center + chol @ z_arr
                for pos, (lo, hi) in enumerate(likelihood.bounds):
                    val_i = float(x_arr[pos])
                    if lo is not None and val_i < float(lo):
                        raise ValueError("sample outside lower parameter bound")
                    if hi is not None and val_i > float(hi):
                        raise ValueError("sample outside upper parameter bound")
                if jit_vag is not None:
                    nll, grad_x = jit_vag(jnp.asarray(x_arr, dtype=float))
                    lp = -float(nll)
                    grad_z = -(chol.T @ np.asarray(grad_x, dtype=float))
                else:
                    lp = -float(likelihood.negative_log_posterior(x_arr))
                    eps = 1.0e-5
                    grad_x = np.zeros_like(x_arr)
                    for pos in range(x_arr.size):
                        h = eps * max(1.0, abs(float(x_arr[pos])))
                        xp = x_arr.copy()
                        xm = x_arr.copy()
                        xp[pos] += h
                        xm[pos] -= h
                        grad_x[pos] = (
                            float(likelihood.negative_log_posterior(xp))
                            - float(likelihood.negative_log_posterior(xm))
                        ) / (2.0 * h)
                    grad_z = -(chol.T @ grad_x)
                if not np.isfinite(lp) or not np.all(np.isfinite(grad_z)):
                    raise FloatingPointError("non-finite posterior log-prob or gradient")
                last_eval[0] = (key, lp, grad_z)
                return lp, grad_z

            def log_prob_z(z_vec: np.ndarray) -> float:
                return _eval_whitened(z_vec)[0]

            def grad_log_prob_z(z_vec: np.ndarray) -> np.ndarray:
                return _eval_whitened(z_vec)[1]

            sampler = sample_hmc if args.method == "hmc" else sample_nuts
            sampled = sampler(
                log_prob_z,
                np.zeros_like(center),
                grad_log_prob=grad_log_prob_z,
                n_samples=args.n_samples,
                warmup=args.warmup,
                step_size=0.35,
                seed=seed,
            )
            draws = center[None, :] + np.asarray(sampled.samples, dtype=float) @ chol.T
            draw_mean = draws.mean(axis=0)
            draw_std = draws.std(axis=0)
            mcmc_diag = dict(sampled.diagnostics)
            mcmc_diag.update(
                {
                    "gradient_backend": gradient_backend,
                    "jacobian_backend": jac_diag.get("gradient_backend", "unknown"),
                    "preconditioned_laplace": True,
                }
            )
            result_payload.update(
                {
                    "status": "executed",
                    "physical_execution": True,
                    "method": args.method,
                    "gradient_backend": gradient_backend,
                    "samples": draws.tolist(),
                    "diagnostics": mcmc_diag,
                    "summary": {
                        name: {
                            "mean": float(draw_mean[i]),
                            "std": float(draw_std[i]),
                            "q05": float(np.quantile(draws[:, i], 0.05)),
                            "q95": float(np.quantile(draws[:, i], 0.95)),
                        }
                        for i, name in enumerate(names)
                    },
                    "laplace_marginal_std": {
                        name: float(np.sqrt(max(covariance[i, i], 0.0)))
                        for i, name in enumerate(names)
                    },
                    "message": (
                        f"physical MCMC posterior sampling ({args.method}, {gradient_backend}) "
                        "preconditioned by the Laplace covariance around the MAP estimate"
                    ),
                }
            )
        out_path, artifact_dir = _cli_output_paths(args.output, Path.cwd(), "posterior")
        writer = _shared.StudyArtifactWriter(artifact_dir)
        writer.write_inference(
            "posterior", result_payload, seed=seed, provenance={"source": "hetkin.cli"}
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result_payload, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"posterior sampling failed: {exc}", file=sys.stderr)
        return 2


def _handle_report_build_command(args: argparse.Namespace) -> int:
    try:
        payload = dict(
            _shared.build_study_report(
                args.input,
                args.output,
                run=args.run,
                fit=args.fit,
                design=args.design,
                seed=args.seed,
            )
        )
        output_dir = Path(args.output)
        payload["output"] = str(output_dir / "report.json")
        payload["artifact_dir"] = str(output_dir)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(f"report build failed: {exc}", file=sys.stderr)
        return 2


def _handle_study_run_command(args: argparse.Namespace) -> int:
    from hetkin.execution import run_study

    path = Path(args.input)
    try:
        study, report = _load_study_cli(path)
        if not report.is_valid:
            messages = "; ".join(issue.message for issue in report.errors)
            raise ValueError(f"study is invalid: {messages}")
        seed = _study_seed(study, args.seed)
        import numpy as np

        run_kwargs: dict[str, object] = {"solver": args.solver}
        if args.num_points is not None:
            if args.num_points < 2:
                raise ValueError("--num-points must be at least 2")
            run_kwargs["num_points"] = args.num_points
        result = run_study(study, **cast(Any, run_kwargs))
        trajectory = result.trajectory
        predictions: dict[str, object] = {}
        for name, predicted in result.predictions.items():
            predictions[name] = [float(value) for value in np.asarray(predicted).ravel()]
        observables = {
            str(name): [float(value) for value in np.asarray(values).ravel()[:8]]
            for name, values in list(trajectory.observables.items())[:4]
        }
        payload: dict[str, object] = {
            "kind": "study_run",
            "status": "executed",
            "experimental": True,
            "physical_execution": True,
            "study_name": study.name,
            "seed": seed,
            "start_time_s": float(trajectory.times_s[0]),
            "end_time_s": float(trajectory.times_s[-1]),
            "n_samples": int(trajectory.times_s.shape[0]),
            "state_names": list(trajectory.state_names),
            "solver": trajectory.solver,
            "n_segments": len(trajectory.segments),
            "event_boundaries": [
                {
                    "time_s": float(boundary.time_s),
                    "controls_after": {
                        str(key): _shared._plain_json_value(value)
                        for key, value in boundary.controls_after.items()
                    },
                }
                for boundary in trajectory.event_boundaries
            ],
            "final_invariants": {
                str(key): _shared._plain_json_value(value)
                for key, value in (
                    trajectory.invariant_diagnostics[-1].invariants
                    if trajectory.invariant_diagnostics
                    else {}
                ).items()
            },
            "observable_preview": observables,
            "channel_predictions": predictions,
            "message": (
                "physical execution through the coupled runtime graph with exact protocol "
                "segmentation; predictions read the canonical trajectory and never modify it"
            ),
        }
        payload = _write_study_cli_output(
            args.output,
            default_dir=path.parent,
            default_name="run",
            study=study,
            payload=payload,
            artifact_kind="study_run",
            seed=seed,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        NotImplementedError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"study run failed: {exc}", file=sys.stderr)
        return 2


def _handle_study_validate_command(args: argparse.Namespace) -> int:
    path = Path(args.input)
    try:
        study, report = _load_study_cli(path)
        seed = _study_seed(study, args.seed)
        payload = _validation_payload(path, study, report, dry_run=args.dry_run)
        payload = _write_study_cli_output(
            args.output,
            default_dir=path.parent,
            default_name=path.stem,
            study=study,
            payload=payload,
            artifact_kind="study_validation",
            seed=seed,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if report.is_valid else 2
    except (FileNotFoundError, _shared.SchemaValidationError, TypeError, ValueError) as exc:
        print(f"study validation failed: {exc}", file=sys.stderr)
        return 2


def _load_fit_payload(path: Path) -> dict[str, object]:
    """Load either a fit summary JSON or a standard inference artifact directory."""
    if path.is_file():
        return _shared._load_mapping(path)
    candidates = [path / "artifact.json", path / "summary.json"]
    candidates.extend(sorted(path.glob("inference/*/artifact.json")))
    for candidate in candidates:
        if candidate.is_file():
            return _shared._load_mapping(candidate)
    raise FileNotFoundError(
        f"fit artifact {path} must be a JSON file or contain artifact.json/summary.json"
    )


def _load_inference_spec(path: Path) -> dict[str, object]:
    """Load an inference spec JSON (protocol, observation, data, noise, slots)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("inference spec must be a JSON object")
    return payload


def _load_mechanism_matrix(path: Path) -> Any:
    import numpy as np

    payload = _shared._load_mapping(path)
    raw: object = payload.get("log_likelihood_draws")
    if raw is None:
        metadata = payload.get("metadata")
        if isinstance(metadata, Mapping):
            raw = metadata.get("log_likelihood_draws")
    if raw is None:
        raise ValueError(
            f"{path} does not contain log_likelihood_draws; provide posterior predictive data"
        )
    matrix = np.asarray(raw, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError(f"{path} log_likelihood_draws must be a non-empty 2D array")
    return matrix


def _load_study_cli(path: Path) -> tuple[StudyDefinition, StudyValidationReport]:
    study = _shared.load_study(path)
    report = _shared.validate_study(path)
    return study, report


def _study_seed(study: object, explicit: int | None) -> int:
    if explicit is not None:
        return _required_int(explicit, field_name="seed")
    for name in ("inference", "design"):
        value = getattr(study, name, None)
        seed = getattr(value, "seed", None)
        if seed is not None:
            return _required_int(seed, field_name="seed")
    metadata = getattr(study, "metadata", {})
    if isinstance(metadata, Mapping) and metadata.get("seed") is not None:
        return _required_int(metadata["seed"], field_name="seed")
    return 0


def _study_workflow_payload(
    study: StudyDefinition, *, kind: str, seed: int, dry_run: bool
) -> dict[str, object]:
    report = _shared.validate_study(study)
    if not report.is_valid:
        messages = "; ".join(issue.message for issue in report.errors)
        raise ValueError(f"study is invalid: {messages}")
    return {
        "kind": kind,
        "status": "validated" if dry_run else "experimental",
        "experimental": True,
        "dry_run": bool(dry_run),
        "study_name": getattr(study, "name", "study"),
        "schema_version": getattr(study, "schema_version", None),
        "seed": seed,
        "provenance": {"source": "hetkin.cli", "physical_execution": False},
    }


def _validation_payload(
    path: Path,
    study: StudyDefinition,
    report: StudyValidationReport,
    *,
    dry_run: bool,
) -> dict[str, object]:
    issues = getattr(report, "issues", ())
    payload = {
        "kind": "study_validation",
        "status": "valid" if getattr(report, "is_valid", False) else "invalid",
        "experimental": bool(dry_run),
        "dry_run": bool(dry_run),
        "input": str(path),
        "study_name": getattr(study, "name", path.stem),
        "schema_version": getattr(study, "schema_version", None),
        "issues": [
            {
                "code": issue.code,
                "severity": issue.severity.value,
                "path": issue.path,
                "message": issue.message,
                "hint": issue.hint,
            }
            for issue in issues
        ],
    }
    if not dry_run:
        # Compile-only physics-consistency screen (same diagnostics as
        # `hetkin detailed-balance`); skipped in --dry-run, which promises
        # no compilation.
        from hetkin.artifacts.report import _physics_consistency_block

        payload["physics_consistency"] = _physics_consistency_block(study)
    return payload


def _write_study_cli_output(
    output: str | None,
    *,
    default_dir: Path,
    default_name: str,
    study: StudyDefinition,
    payload: dict[str, object],
    artifact_kind: str,
    seed: int,
) -> dict[str, object]:
    output_path, artifact_dir = _cli_output_paths(output, default_dir, default_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    study_payload = _shared.study_to_mapping(study) if hasattr(study, "schema_version") else study
    writer = _shared.StudyArtifactWriter(artifact_dir)
    writer.write_study(
        study_payload,
        seed=seed,
        provenance={"source": "hetkin.cli", "command": artifact_kind, "experimental": True},
    )
    artifact_id = default_name
    if artifact_kind == "fit":
        writer.write_inference(artifact_id, payload, seed=seed, provenance={"source": "hetkin.cli"})
    elif artifact_kind == "design":
        writer.write_design(artifact_id, payload, seed=seed, provenance={"source": "hetkin.cli"})
    elif artifact_kind == "comparison":
        writer.write_evidence(artifact_id, payload, seed=seed, provenance={"source": "hetkin.cli"})
    else:
        writer.write_run(artifact_id, payload, seed=seed, provenance={"source": "hetkin.cli"})
    payload = dict(payload)
    payload["output"] = str(output_path)
    payload["artifact_dir"] = str(artifact_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _add_fit_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``fit`` command parser."""

    fit_parser = subparsers.add_parser(
        "fit",
        help="Fit model parameters to observed data (MAP estimate).",
    )
    fit_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    fit_parser.add_argument(
        "--spec",
        default=None,
        help="Legacy inference spec JSON: protocol, observation, data, noise_std, parameter_slots.",
    )
    fit_parser.add_argument(
        "--method",
        choices=("map",),
        default="map",
        help="Study fit method (legacy fit remains MAP).",
    )
    fit_parser.add_argument("--seed", type=int, default=None, help="Deterministic study seed.")
    fit_parser.add_argument(
        "--maxiter",
        type=int,
        default=100,
        help="Physical study fit: optimizer iteration cap (bounds solver effort).",
    )
    fit_parser.add_argument(
        "--dry-run", action="store_true", help="Validate and emit an artifact without solving."
    )
    fit_parser.add_argument("--output", default=None, help="Write JSON result here.")
    fit_parser.set_defaults(handler=_handle_fit_command)


def _add_infer_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``infer`` command parser."""

    infer_parser = subparsers.add_parser(
        "infer",
        help="Run parameter inference (MAP or posterior).",
    )
    infer_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    infer_parser.add_argument(
        "--spec",
        required=True,
        help="Inference spec JSON: protocol, observation, data, noise_std, parameter_slots.",
    )
    infer_parser.add_argument(
        "--method",
        choices=("map", "posterior"),
        default="map",
        help="Inference method: 'map' (point estimate) or 'posterior' (Laplace joint uncertainty).",
    )
    infer_parser.add_argument("--output", default=None, help="Write JSON result here.")
    infer_parser.set_defaults(handler=_handle_infer_command)


def _add_design_next_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``design-next`` command parser."""

    design_next_parser = subparsers.add_parser(
        "design-next",
        help="Choose the next experiment to maximize information gain.",
    )
    design_next_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    design_next_parser.add_argument(
        "--spec",
        required=True,
        help="Inference spec JSON (provides the current posterior).",
    )
    design_next_parser.add_argument(
        "--candidates",
        required=True,
        help="JSON file with a list of candidate ExperimentProtocol dicts.",
    )
    design_next_parser.add_argument(
        "--objective",
        default="information_gain",
        help="Design objective (default: information_gain).",
    )
    design_next_parser.add_argument("--output", default=None, help="Write JSON result here.")
    design_next_parser.set_defaults(handler=_handle_design_next_command)


def _add_posterior_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``posterior`` command parser."""

    posterior_parser = subparsers.add_parser(
        "posterior", help="Sample a posterior artifact produced by a study fit."
    )
    posterior_subparsers = posterior_parser.add_subparsers(dest="posterior_command", required=True)
    posterior_sample_parser = posterior_subparsers.add_parser(
        "sample", help="Sample HMC or NUTS draws."
    )
    posterior_sample_parser.add_argument("fit", help="Fit JSON or inference artifact directory.")
    posterior_sample_parser.add_argument("--method", choices=("hmc", "nuts"), required=True)
    posterior_sample_parser.add_argument(
        "--output", required=True, help="Write posterior JSON artifact."
    )
    posterior_sample_parser.add_argument("--seed", type=int, default=None)
    posterior_sample_parser.add_argument("--n-samples", type=int, default=100)
    posterior_sample_parser.add_argument("--warmup", type=int, default=50)
    posterior_sample_parser.add_argument("--dry-run", action="store_true")
    posterior_sample_parser.set_defaults(handler=_handle_posterior_sample_command)


def _add_study_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``study`` command parser."""

    study_parser = subparsers.add_parser(
        "study", help="Validate or inspect a StudyDefinition workflow."
    )
    study_subparsers = study_parser.add_subparsers(dest="study_command", required=True)
    study_validate_parser = study_subparsers.add_parser(
        "validate", help="Validate study.yaml and emit diagnostics."
    )
    study_validate_parser.add_argument("input", help="Study JSON/YAML path.")
    study_validate_parser.add_argument(
        "--output", default=None, help="Write validation JSON summary."
    )
    study_validate_parser.add_argument("--seed", type=int, default=None)
    study_validate_parser.add_argument(
        "--dry-run", action="store_true", help="Do not compile or execute physics."
    )
    study_validate_parser.set_defaults(handler=_handle_study_validate_command)
    study_run_parser = study_subparsers.add_parser(
        "run", help="Execute the study physics under its protocols and predict channels."
    )
    study_run_parser.add_argument("input", help="Study JSON/YAML path.")
    study_run_parser.add_argument(
        "--output", default=None, help="Write run JSON summary (plus study artifacts)."
    )
    study_run_parser.add_argument("--seed", type=int, default=None)
    study_run_parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help="Uniform sample count when no channel measurement times exist.",
    )
    study_run_parser.add_argument(
        "--solver",
        choices=("explicit", "implicit", "tsit5", "kvaerno5"),
        default="explicit",
    )
    study_run_parser.set_defaults(handler=_handle_study_run_command)

    study_edl_parser = study_subparsers.add_parser(
        "edl", help="Solve a 1D modified Poisson-Nernst-Planck + Stern EDL steady state."
    )
    study_edl_parser.add_argument(
        "input",
        help=(
            "Dedicated EDL configuration file (JSON/YAML; not study.yaml) with "
            "species/diffusivities (m^2/s)/charges (e)/bulk_concentrations (mol/m^3)."
        ),
    )
    study_edl_parser.add_argument("--potential", type=float, default=None)
    study_edl_parser.add_argument("--output", default=None)
    study_edl_parser.set_defaults(handler=_handle_study_edl_command)

    study_gde_parser = study_subparsers.add_parser(
        "gde", help="Solve a 1D gas-diffusion electrode (GDE) steady state."
    )
    study_gde_parser.add_argument(
        "input",
        help=(
            "Dedicated GDE configuration file (JSON/YAML; not study.yaml) with "
            "problem/gas_layer/boundary_layer/gas_diffusivities_m2_s/"
            "henry_constants_mol_m3_bar/feed_partial_pressures_bar."
        ),
    )
    study_gde_parser.add_argument("--potential", type=float, default=None)
    study_gde_parser.add_argument("--applied-potential", type=float, default=None)
    study_gde_parser.add_argument("--output", default=None)
    study_gde_parser.set_defaults(handler=_handle_study_gde_command)

    study_beef_parser = study_subparsers.add_parser(
        "beef", help="Evaluate correlated BEEF-vdW species uncertainty statistics."
    )
    study_beef_parser.add_argument(
        "input",
        help=(
            "Dedicated BEEF configuration file (JSON/YAML; not study.yaml) with an "
            "'energies' ensemble in eV of shape (n_beef, n_species)."
        ),
    )
    study_beef_parser.add_argument("--n-ensembles", type=int, default=2000)
    study_beef_parser.add_argument("--seed", type=int, default=0)
    study_beef_parser.add_argument("--output", default=None)
    study_beef_parser.set_defaults(handler=_handle_study_beef_command)


def _handle_study_edl_command(args: argparse.Namespace) -> int:
    try:
        import numpy as np

        from hetkin.electrochem import PoissonNernstPlanckModel

        cfg = cast(dict[str, Any], _shared._load_mapping(Path(args.input)))
        _require_config_keys(cfg, _EDL_REQUIRED_KEYS, command="study edl")
        species = tuple(str(s) for s in cfg["species"])
        model = PoissonNernstPlanckModel(
            species=species,
            diffusivities=tuple(float(v) for v in cfg["diffusivities"]),
            charges=tuple(float(v) for v in cfg["charges"]),
            bulk_concentrations=tuple(float(v) for v in cfg["bulk_concentrations"]),
            thickness=float(cfg.get("thickness_m", cfg.get("thickness", 80.0e-6))),
            n_points=int(cfg.get("n_points", 48)),
            electrode_potential_v=float(
                args.potential
                if args.potential is not None
                else cfg.get("electrode_potential_v", 0.0)
            ),
            pzc_potential_v=float(cfg.get("pzc_potential_v", 0.0)),
            stern_capacitance_f_m2=(
                None
                if cfg.get("stern_capacitance_f_m2") is None and "stern_capacitance_f_m2" in cfg
                else float(cfg.get("stern_capacitance_f_m2", 0.20))
            ),
            booth_dielectric=bool(cfg.get("booth_dielectric", False)),
            ion_diameters_m=(
                None
                if cfg.get("ion_diameters_m") is None
                else tuple(float(v) for v in cfg["ion_diameters_m"])
            ),
            ph_species=None if cfg.get("ph_species") is None else str(cfg["ph_species"]),
            temperature_k=float(cfg.get("temperature_k", 298.15)),
        )
        fluxes = cfg.get("surface_fluxes")
        sol = model.solve_steady_state(
            surface_fluxes=None if fluxes is None else [float(v) for v in fluxes]
        )
        conc_arr = np.asarray(sol.concentrations, dtype=float)
        payload: dict[str, object] = {
            "kind": "edl",
            "status": "executed",
            "converged": bool(sol.converged),
            "residual_norm": float(sol.residual_norm),
            "electrode_potential_v": float(sol.electrode_potential_v),
            "phi_ohp_v": float(sol.phi_ohp_v),
            "surface_charge_c_m2": float(sol.surface_charge_c_m2),
            "stern_electric_field_v_m": float(sol.stern_electric_field_v_m),
            "local_ph": None if sol.local_ph is None else float(sol.local_ph),
            "surface_concentrations": {
                sp: float(conc_arr[0, idx]) for idx, sp in enumerate(sol.species)
            },
            "potentials_v": [float(v) for v in np.asarray(sol.potentials_v)],
            "grid_m": [float(v) for v in np.asarray(sol.grid)],
        }
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if sol.converged else 3
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"study edl failed: {exc}", file=sys.stderr)
        return 2


def _handle_study_gde_command(args: argparse.Namespace) -> int:
    try:
        from hetkin.compile import compile_problem
        from hetkin.electrochem import BoundaryLayer, GasDiffusionElectrodeModel
        from hetkin.schema.serde import load_problem_definition
        from hetkin.transport.gas_diffusion_layer import GasDiffusionLayer, TransportRegion

        in_path = Path(args.input)
        cfg = cast(dict[str, Any], _shared._load_mapping(in_path))
        _require_config_keys(cfg, _GDE_REQUIRED_KEYS, command="study gde")
        raw_problem = cfg["problem"]
        problem_def = (
            load_problem_definition(raw_problem)
            if isinstance(raw_problem, Mapping)
            else _shared._load_problem_with_runtime_overrides(
                _shared._resolve_problem_input_path(in_path.parent / str(raw_problem)),
                overrides=None,
            )
        )
        compiled_problem = compile_problem(problem_def)
        mf_model = compiled_problem.build_model()

        gdl_raw = cfg["gas_layer"]
        regions_raw = gdl_raw["regions"] if isinstance(gdl_raw, Mapping) else gdl_raw
        gas_layer = GasDiffusionLayer(
            regions=tuple(
                TransportRegion(
                    name=str(item["name"]),
                    thickness_m=float(item["thickness_m"]),
                    porosity=float(item.get("porosity", 1.0)),
                    tortuosity=float(item.get("tortuosity", 1.0)),
                    phase=str(item.get("phase", "gas")),
                )
                for item in regions_raw
            )
        )
        bl_cfg = cast(dict[str, Any], cfg["boundary_layer"])
        bl = BoundaryLayer(
            n_points=int(bl_cfg.get("n_points", 16)),
            thickness=float(bl_cfg.get("thickness_m", bl_cfg.get("thickness", 50.0e-6))),
            species=tuple(str(s) for s in bl_cfg["species"]),
            diffusivities=tuple(float(v) for v in bl_cfg["diffusivities"]),
            charges=tuple(float(v) for v in bl_cfg.get("charges", (0.0,) * len(bl_cfg["species"]))),
            bulk_concentrations=tuple(float(v) for v in bl_cfg["bulk_concentrations"]),
            temperature_k=float(bl_cfg.get("temperature_k", mf_model.temperature)),
        )
        gde = GasDiffusionElectrodeModel(
            gas_layer=gas_layer,
            boundary_layer=bl,
            model=mf_model,
            gas_diffusivities_m2_s={
                str(k): float(v) for k, v in dict(cfg["gas_diffusivities_m2_s"]).items()
            },
            henry_constants_mol_m3_bar={
                str(k): float(v) for k, v in dict(cfg["henry_constants_mol_m3_bar"]).items()
            },
            feed_partial_pressures_bar={
                str(k): float(v) for k, v in dict(cfg["feed_partial_pressures_bar"]).items()
            },
            species_mapping={
                str(k): str(v) for k, v in dict(cfg.get("species_mapping", {})).items()
            },
            ohmic_resistance_ohm_cm2=float(cfg.get("ohmic_resistance_ohm_cm2", 0.0)),
            ph_species=None if cfg.get("ph_species") is None else str(cfg["ph_species"]),
        )
        pot = args.potential if args.potential is not None else cfg.get("potential")
        app_pot = (
            args.applied_potential
            if args.applied_potential is not None
            else cfg.get("applied_potential")
        )
        n_elec = cfg.get("n_electrons")
        sol = gde.solve_steady_state(
            potential=None if pot is None else float(pot),
            applied_potential=None if app_pot is None else float(app_pot),
            n_electrons=(
                None if n_elec is None else {str(k): int(v) for k, v in dict(n_elec).items()}
            ),
        )
        payload: dict[str, object] = {
            "kind": "gde",
            "status": "executed",
            "converged": bool(sol.converged),
            "residual_norm": float(sol.residual_norm),
            "current_density_a_cm2": (
                None if sol.current_density is None else float(sol.current_density)
            ),
            "local_ph": None if sol.local_ph is None else float(sol.local_ph),
            "interfacial_potential_v": (
                None if sol.interfacial_potential is None else float(sol.interfacial_potential)
            ),
            "applied_potential_v": (
                None if sol.applied_potential is None else float(sol.applied_potential)
            ),
            "interfacial_pressures_bar": {
                str(k): float(v) for k, v in sol.interfacial_pressures_bar.items()
            },
            "gdl_fluxes_mol_m2_s": {str(k): float(v) for k, v in sol.gdl_fluxes_mol_m2_s.items()},
        }
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if sol.converged else 3
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"study gde failed: {exc}", file=sys.stderr)
        return 2


def _handle_study_beef_command(args: argparse.Namespace) -> int:
    try:
        import numpy as np

        from hetkin.analysis.beef import BEEFEnsemble, ensemble_std

        cfg = cast(dict[str, Any], _shared._load_mapping(Path(args.input)))
        _require_config_keys(cfg, _BEEF_REQUIRED_KEYS, command="study beef")
        energies = np.asarray(cfg["energies"], dtype=float)
        ui_omega = None if cfg.get("uiOmega") is None else np.asarray(cfg["uiOmega"], dtype=float)
        mean_e = (
            None
            if cfg.get("mean_formation_energies") is None
            else np.asarray(cfg["mean_formation_energies"], dtype=float)
        )
        beef = BEEFEnsemble(energies, uiOmega=ui_omega, mean_formation_energies=mean_e)
        n_draws = _required_int(args.n_ensembles, field_name="n_ensembles")
        seed = _required_int(args.seed, field_name="seed")
        draws = beef.sample(n_ensembles=n_draws, rng=seed)
        stds = ensemble_std(draws)
        cov = np.atleast_2d(np.cov(draws, rowvar=False))
        species = [str(s) for s in cfg.get("species", [f"sp_{i}" for i in range(beef.n_species)])]
        payload: dict[str, object] = {
            "kind": "beef",
            "status": "executed",
            "n_species": int(beef.n_species),
            "n_beef": int(beef.n_beef),
            "n_ensembles": int(n_draws),
            "species": species,
            "mean": [float(v) for v in np.mean(draws, axis=0)],
            "std": {sp: float(stds[i]) for i, sp in enumerate(species)},
            "covariance": np.asarray(cov, dtype=float).tolist(),
        }
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (
        FileNotFoundError,
        _shared.SchemaValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"study beef failed: {exc}", file=sys.stderr)
        return 2


def _add_design_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``design`` command parser."""

    design_parser = subparsers.add_parser(
        "design", help="Design next experiments from a StudyDefinition."
    )
    design_parser.add_argument("input", help="Study JSON/YAML path.")
    design_parser.add_argument(
        "--objective", choices=("information_gain", "mechanism_discrimination"), required=True
    )
    design_parser.add_argument("--n-experiments", type=int, required=True)
    design_parser.add_argument("--output", required=True)
    design_parser.add_argument("--seed", type=int, default=None)
    design_parser.add_argument("--dry-run", action="store_true")
    design_parser.set_defaults(handler=_handle_design_command)


def _add_optimize_protocol_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``optimize-protocol`` command parser."""

    optimize_protocol_parser = subparsers.add_parser(
        "optimize-protocol", help="Optimize a bounded protocol under explicit constraints."
    )
    optimize_protocol_parser.add_argument("input", help="Study JSON/YAML path.")
    optimize_protocol_parser.add_argument(
        "--objective", choices=("target_partial_current", "performance"), required=True
    )
    optimize_protocol_parser.add_argument(
        "--constraints", required=True, help="JSON/YAML constraints file."
    )
    optimize_protocol_parser.add_argument("--output", required=True)
    optimize_protocol_parser.add_argument("--seed", type=int, default=None)
    optimize_protocol_parser.add_argument("--dry-run", action="store_true")
    optimize_protocol_parser.set_defaults(handler=_handle_optimize_protocol_command)


def _add_report_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``report`` command parser."""

    report_parser = subparsers.add_parser(
        "report", help="Assemble an auditable report from study artifacts."
    )
    report_subparsers = report_parser.add_subparsers(dest="report_command", required=True)
    report_build_parser = report_subparsers.add_parser(
        "build",
        help="Build report.json plus an artifact manifest from a study and referenced artifacts.",
    )
    report_build_parser.add_argument("input", help="Study JSON/YAML path.")
    report_build_parser.add_argument(
        "--run", default=None, help="Run artifact directory or result JSON file."
    )
    report_build_parser.add_argument(
        "--fit", default=None, help="Inference/fit artifact directory or JSON file."
    )
    report_build_parser.add_argument(
        "--design", default=None, help="Design artifact directory or JSON file."
    )
    report_build_parser.add_argument("--output", required=True, help="Report output directory.")
    report_build_parser.add_argument("--seed", type=int, default=None)
    report_build_parser.set_defaults(handler=_handle_report_build_command)


def _add_compare_mechanisms_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``compare-mechanisms`` command parser."""

    compare_parser = subparsers.add_parser(
        "compare-mechanisms", help="Compare posterior predictive likelihoods for two mechanisms."
    )
    compare_parser.add_argument("study_a", help="First study or posterior JSON.")
    compare_parser.add_argument("study_b", help="Second study or posterior JSON.")
    compare_parser.add_argument("--output", required=True)
    compare_parser.add_argument("--seed", type=int, default=None)
    compare_parser.set_defaults(handler=_handle_compare_mechanisms_command)


def _add_identify_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``identify`` command parser."""

    identify_parser = subparsers.add_parser(
        "identify",
        help="Check structural identifiability of the estimated parameters.",
    )
    identify_parser.add_argument(
        "input",
        help="Input problem file (.json/.yaml/.yml) or directory containing problem.yaml/json.",
    )
    identify_parser.add_argument(
        "--spec",
        default=None,
        help="Legacy inference spec JSON (provides the parameter slots).",
    )
    identify_parser.add_argument(
        "--candidates",
        default=None,
        help="Legacy JSON list of candidate ExperimentProtocol objects to pool.",
    )
    identify_parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0e-8,
        help="Eigenvalue tolerance for the rank test (default: 1e-8).",
    )
    identify_parser.add_argument("--output", default=None, help="Write JSON result here.")
    identify_parser.add_argument("--seed", type=int, default=None)
    identify_parser.add_argument("--dry-run", action="store_true")
    identify_parser.set_defaults(handler=_handle_identify_command)


def __getattr__(name: str) -> Any:
    return getattr(_shared, name)
