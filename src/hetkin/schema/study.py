"""Top-level StudyDefinition schema, serialization, loading, and validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from .design import DesignDefinition, design_from_mapping
from .experiment import ExperimentDefinition, experiment_from_mapping
from .inference import InferenceDefinition, inference_from_mapping
from .protocol import (
    ProtocolWrapper,
    protocol_wrapper_from_mapping,
    protocol_wrapper_to_mapping,
)
from .serde import dump_schema_payload, load_problem_definition, load_problem_definition_path
from .validation import (
    SchemaValidationError,
    ValidationPolicy,
    copy_metadata,
    ensure_non_empty_name,
)

if TYPE_CHECKING:
    from . import ProblemDefinition

STUDY_SCHEMA_VERSION = "0.3"

_T = TypeVar("_T")


class ValidationSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One stable, machine-readable study validation diagnostic."""

    code: str
    severity: ValidationSeverity
    path: str
    message: str
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class StudyValidationReport:
    """Structured validation result returned instead of logging diagnostics."""

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity is ValidationSeverity.ERROR for issue in self.issues)

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity is ValidationSeverity.ERROR)

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity is ValidationSeverity.WARNING)


@dataclass(frozen=True, slots=True)
class StudyDefinition:
    """A physical problem plus controls, observations, inference, and design."""

    name: str
    problem: ProblemDefinition | str
    protocols: dict[str, ProtocolWrapper] = field(default_factory=dict)
    experiment: ExperimentDefinition | None = None
    inference: InferenceDefinition | None = None
    design: DesignDefinition | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    schema_version: str = STUDY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("study", self.name))
        version = str(self.schema_version).strip()
        if version != STUDY_SCHEMA_VERSION:
            raise SchemaValidationError(
                f"StudyDefinition schema_version must be {STUDY_SCHEMA_VERSION!r}; got {version!r}"
            )
        object.__setattr__(self, "schema_version", version)
        if isinstance(self.problem, str):
            object.__setattr__(
                self, "problem", ensure_non_empty_name("study problem path", self.problem)
            )
        protocols = {
            ensure_non_empty_name("study protocol", str(name)): value
            for name, value in self.protocols.items()
        }
        object.__setattr__(self, "protocols", protocols)
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="study metadata")
        )


def study_to_mapping(study: StudyDefinition) -> dict[str, object]:
    """Convert a study to a stable JSON/YAML-safe mapping."""

    if isinstance(study.problem, str):
        problem: object = study.problem
    else:
        problem = dump_schema_payload(study.problem)
    payload: dict[str, object] = {
        "schema_version": study.schema_version,
        "name": study.name,
        "problem": problem,
        "protocols": {
            name: protocol_wrapper_to_mapping(wrapper) for name, wrapper in study.protocols.items()
        },
    }
    if study.experiment is not None:
        payload["experiment"] = dump_schema_payload(study.experiment)
    if study.inference is not None:
        payload["inference"] = dump_schema_payload(study.inference)
    if study.design is not None:
        payload["design"] = dump_schema_payload(study.design)
    if study.metadata:
        payload["metadata"] = dict(study.metadata)
    return payload


def load_study(
    source: str | Path | Mapping[str, object],
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
) -> StudyDefinition:
    """Load a StudyDefinition from a mapping or JSON/YAML path.

    A string-valued ``problem`` is resolved relative to the study file. Mapping
    inputs retain string problem references because no base directory exists.
    """

    if isinstance(source, Mapping):
        return study_from_mapping(source, policy=policy)
    path = Path(source)
    payload = _load_mapping(path)
    return study_from_mapping(payload, policy=policy, base_path=path.parent)


def load_study_yaml(
    path: str | Path, *, policy: ValidationPolicy | str = ValidationPolicy.STRICT
) -> StudyDefinition:
    path = Path(path)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("load_study_yaml requires a .yaml or .yml path")
    return load_study(path, policy=policy)


def load_study_json(
    path: str | Path, *, policy: ValidationPolicy | str = ValidationPolicy.STRICT
) -> StudyDefinition:
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("load_study_json requires a .json path")
    return load_study(path, policy=policy)


def study_from_mapping(
    payload: Mapping[str, object],
    *,
    policy: ValidationPolicy | str = ValidationPolicy.STRICT,
    base_path: Path | None = None,
) -> StudyDefinition:
    """Construct a typed study from a plain mapping."""

    unknown = sorted(
        set(str(key) for key in payload)
        - {
            "schema_version",
            "name",
            "problem",
            "protocols",
            "experiment",
            "inference",
            "design",
            "metadata",
        }
    )
    if unknown:
        raise SchemaValidationError(f"study: unknown field(s): {', '.join(unknown)}")
    version = str(payload.get("schema_version", STUDY_SCHEMA_VERSION)).strip()
    if version != STUDY_SCHEMA_VERSION:
        raise SchemaValidationError(
            f"study.schema_version must be {STUDY_SCHEMA_VERSION!r}; got {version!r}"
        )

    raw_problem = payload.get("problem")
    if isinstance(raw_problem, Mapping):
        problem: ProblemDefinition | str = load_problem_definition(raw_problem, policy=policy)
    elif isinstance(raw_problem, str):
        if base_path is None:
            problem = raw_problem
        else:
            problem = load_problem_definition_path(base_path / raw_problem, policy=policy)
    else:
        raise TypeError("study.problem must be a canonical problem mapping or relative path")

    raw_protocols = payload.get("protocols", {})
    if not isinstance(raw_protocols, Mapping):
        raise TypeError("study.protocols must be a mapping")
    protocols: dict[str, ProtocolWrapper] = {}
    for name, raw_protocol in raw_protocols.items():
        if not isinstance(raw_protocol, Mapping):
            raise TypeError(f"study.protocols[{name}] must be a mapping")
        protocols[str(name)] = protocol_wrapper_from_mapping(raw_protocol)

    experiment = _optional_mapping(payload, "experiment", experiment_from_mapping)
    inference = _optional_mapping(payload, "inference", inference_from_mapping)
    design = _optional_mapping(payload, "design", design_from_mapping)
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, Mapping):
        raise TypeError("study.metadata must be a mapping")
    return StudyDefinition(
        name=str(payload.get("name", "")),
        problem=problem,
        protocols=protocols,
        experiment=experiment,
        inference=inference,
        design=design,
        metadata=dict(raw_metadata),
        schema_version=version,
    )


def _optional_mapping(
    payload: Mapping[str, object],
    name: str,
    loader: Callable[[Mapping[str, object]], _T],
) -> _T | None:
    value = payload.get(name)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"study.{name} must be a mapping")
    return loader(value)


def write_study(study: StudyDefinition, path: str | Path) -> Path:
    """Write a stable JSON or YAML study payload based on the path suffix."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = study_to_mapping(study)
    suffix = output.suffix.lower()
    if suffix == ".json":
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif suffix in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]

        output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        raise ValueError("study output path must end in .json, .yaml, or .yml")
    return output


def write_study_yaml(study: StudyDefinition, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("write_study_yaml requires a .yaml or .yml path")
    return write_study(study, path)


def write_study_json(study: StudyDefinition, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("write_study_json requires a .json path")
    return write_study(study, path)


def _load_mapping(path: Path) -> dict[str, object]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        import yaml

        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML study payload at {path}: {exc}") from exc
    else:
        raise ValueError("study path must end in .json, .yaml, or .yml")
    if not isinstance(raw, Mapping):
        raise TypeError(f"study payload at {path} must be a mapping")
    return {str(key): value for key, value in raw.items()}


def validate_study(
    study: StudyDefinition | str | Path | Mapping[str, object],
) -> StudyValidationReport:
    """Return structured errors and warnings for a study payload."""

    if not isinstance(study, StudyDefinition):
        try:
            study = load_study(study)
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            return StudyValidationReport(
                issues=(
                    ValidationIssue(
                        code="study.load_error",
                        severity=ValidationSeverity.ERROR,
                        path="study",
                        message=str(exc),
                        hint="Correct the reported field and load the study again.",
                    ),
                )
            )

    issues: list[ValidationIssue] = []
    protocol_names = set(study.protocols)
    if isinstance(study.problem, str):
        issues.append(
            ValidationIssue(
                code="study.problem_unresolved",
                severity=ValidationSeverity.ERROR,
                path="study.problem",
                message="problem path cannot be validated without a study-file base directory",
                hint="Call validate_study with the study YAML/JSON path instead of a mapping.",
            )
        )

    if study.experiment is not None:
        _validate_protocol_refs(
            study.experiment.protocol_refs,
            protocol_names,
            path="study.experiment.protocol_refs",
            issues=issues,
        )

    channel_names = (
        {channel.name for channel in study.experiment.channels}
        if study.experiment is not None
        else set()
    )
    if study.inference is not None:
        if study.experiment is None:
            issues.append(
                ValidationIssue(
                    code="inference.experiment_required",
                    severity=ValidationSeverity.ERROR,
                    path="study.inference",
                    message="inference requires an experiment definition",
                    hint="Add study.experiment with the referenced observation channels.",
                )
            )
        for index, channel in enumerate(study.inference.observation_channels):
            if channel not in channel_names:
                issues.append(
                    ValidationIssue(
                        code="inference.unknown_observation_channel",
                        severity=ValidationSeverity.ERROR,
                        path=f"study.inference.observation_channels[{index}]",
                        message=f"unknown observation channel {channel!r}",
                        hint="Reference a channel declared in study.experiment.channels.",
                    )
                )
        for name, parameter in study.inference.parameters.items():
            if (
                parameter.source_kind.value != "assumed"
                and parameter.source_id is None
                and not parameter.provenance
            ):
                issues.append(
                    ValidationIssue(
                        code="parameter.missing_provenance",
                        severity=ValidationSeverity.WARNING,
                        path=f"study.inference.parameters.{name}.provenance",
                        message=(
                            f"parameter {name!r} has source_kind "
                            f"{parameter.source_kind.value!r} but no source identifier or provenance"
                        ),
                        hint="Add source_id or a provenance mapping for auditability.",
                    )
                )

    if study.design is not None:
        _validate_protocol_refs(
            study.design.protocol_refs,
            protocol_names,
            path="study.design.protocol_refs",
            issues=issues,
        )
        for index, variable in enumerate(study.design.variables):
            parts = variable.path.split(".")
            if len(parts) >= 2 and parts[0] == "protocols" and parts[1] not in protocol_names:
                issues.append(
                    ValidationIssue(
                        code="design.unknown_protocol",
                        severity=ValidationSeverity.ERROR,
                        path=f"study.design.variables[{index}].path",
                        message=f"design variable references unknown protocol {parts[1]!r}",
                        hint="Declare the protocol under study.protocols or correct the path.",
                    )
                )

    return StudyValidationReport(issues=tuple(issues))


def _validate_protocol_refs(
    references: tuple[str, ...],
    known: set[str],
    *,
    path: str,
    issues: list[ValidationIssue],
) -> None:
    for index, reference in enumerate(references):
        if reference not in known:
            issues.append(
                ValidationIssue(
                    code="study.unknown_protocol",
                    severity=ValidationSeverity.ERROR,
                    path=f"{path}[{index}]",
                    message=f"unknown protocol reference {reference!r}",
                    hint="Declare the protocol under study.protocols or correct the reference.",
                )
            )


__all__ = [
    "STUDY_SCHEMA_VERSION",
    "StudyDefinition",
    "StudyValidationReport",
    "ValidationIssue",
    "ValidationSeverity",
    "load_study",
    "load_study_json",
    "load_study_yaml",
    "study_from_mapping",
    "study_to_mapping",
    "validate_study",
    "write_study",
    "write_study_json",
    "write_study_yaml",
]
