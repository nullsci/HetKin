"""Deterministic, auditable artifact manifests for HetKin studies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import subprocess
import tempfile
from typing import Any, cast

import numpy as np

from hetkin.schema import STUDY_SCHEMA_VERSION, StudyDefinition, study_to_mapping

STUDY_ARTIFACT_MANIFEST_VERSION = 1
_SECRET_KEY_PARTS = ("secret", "password", "passwd", "token", "api_key", "apikey", "private_key")
_LOCAL_ONLY_PARTS = {".software", ".worktree"}


@dataclass(frozen=True, slots=True)
class StudyArtifactManifest:
    """Stable metadata shared by study, run, inference, design, and evidence artifacts."""

    artifact_kind: str
    artifact_id: str
    schema_version: str
    package_version: str
    git_commit: str | None
    python_version: str
    operating_system: str
    jax_version: str | None
    input_hash: str
    data_hashes: dict[str, str] = field(default_factory=dict)
    seed: int | None = None
    tolerances: dict[str, object] = field(default_factory=dict)
    wall_time_s: float | None = None
    accelerator: dict[str, object] = field(default_factory=dict)
    provenance: dict[str, object] = field(default_factory=dict)
    environment: dict[str, object] = field(default_factory=dict)
    manifest_version: int = STUDY_ARTIFACT_MANIFEST_VERSION

    def to_mapping(self) -> dict[str, object]:
        """Return a sanitized JSON-compatible mapping."""

        return cast(dict[str, object], _sanitize(asdict(self)))


class StudyArtifactWriter:
    """Create the standard study artifact tree and atomically write its manifests."""

    def __init__(self, output_dir: str | Path) -> None:
        self.root = Path(output_dir)
        self.runs_dir = self.root / "runs"
        self.inference_dir = self.root / "inference"
        self.design_dir = self.root / "design"
        self.evidence_dir = self.root / "evidence"
        for path in (
            self.root,
            self.runs_dir,
            self.inference_dir,
            self.design_dir,
            self.evidence_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def write_study(
        self,
        study: StudyDefinition | Mapping[str, object],
        *,
        data_paths: Mapping[str, str | Path] | Sequence[str | Path] = (),
        seed: int | None = None,
        tolerances: Mapping[str, object] | None = None,
        wall_time_s: float | None = None,
        accelerator: Mapping[str, object] | str | None = None,
        provenance: Mapping[str, object] | None = None,
        environment: Mapping[str, object] | None = None,
    ) -> Path:
        """Write ``study.json`` and its root ``manifest.json``."""

        study_payload = (
            study_to_mapping(study) if isinstance(study, StudyDefinition) else dict(study)
        )
        atomic_write_json(study_payload, self.root / "study.json")
        return self.write_manifest(
            "study",
            "study",
            input_payload=study_payload,
            data_paths=data_paths,
            seed=seed,
            tolerances=tolerances,
            wall_time_s=wall_time_s,
            accelerator=accelerator,
            provenance=provenance,
            environment=environment,
        )

    def write_run(self, run_id: str, payload: object, **metadata_values: object) -> Path:
        """Write one run payload and manifest under ``runs/<run_id>``."""

        return self._write_scoped("run", self.runs_dir, run_id, payload, metadata_values)

    def write_inference(self, fit_id: str, payload: object, **metadata_values: object) -> Path:
        """Write one inference payload and manifest under ``inference/<fit_id>``."""

        return self._write_scoped("inference", self.inference_dir, fit_id, payload, metadata_values)

    def write_design(self, design_id: str, payload: object, **metadata_values: object) -> Path:
        """Write one design payload and manifest under ``design/<design_id>``."""

        return self._write_scoped("design", self.design_dir, design_id, payload, metadata_values)

    def write_evidence(self, evidence_id: str, payload: object, **metadata_values: object) -> Path:
        """Write one evidence payload and manifest under ``evidence/<evidence_id>``."""

        return self._write_scoped(
            "evidence", self.evidence_dir, evidence_id, payload, metadata_values
        )

    def _write_scoped(
        self,
        artifact_kind: str,
        parent: Path,
        artifact_id: str,
        payload: object,
        metadata_values: Mapping[str, object],
    ) -> Path:
        normalized_id = _artifact_id(artifact_id)
        target = parent / normalized_id
        target.mkdir(parents=True, exist_ok=True)
        sanitized_payload = _sanitize(_json_value(payload))
        atomic_write_json(sanitized_payload, target / "artifact.json")
        allowed = {
            "data_paths",
            "seed",
            "tolerances",
            "wall_time_s",
            "accelerator",
            "provenance",
            "environment",
        }
        unknown = sorted(set(metadata_values) - allowed)
        if unknown:
            raise TypeError(f"unsupported artifact metadata field(s): {', '.join(unknown)}")
        return self.write_manifest(
            artifact_kind,
            normalized_id,
            input_payload=sanitized_payload,
            output_dir=target,
            data_paths=cast(Any, metadata_values.get("data_paths", ())),
            seed=cast(int | None, metadata_values.get("seed")),
            tolerances=cast(Mapping[str, object] | None, metadata_values.get("tolerances")),
            wall_time_s=cast(float | None, metadata_values.get("wall_time_s")),
            accelerator=cast(Mapping[str, object] | str | None, metadata_values.get("accelerator")),
            provenance=cast(Mapping[str, object] | None, metadata_values.get("provenance")),
            environment=cast(Mapping[str, object] | None, metadata_values.get("environment")),
        )

    def write_manifest(
        self,
        artifact_kind: str,
        artifact_id: str,
        *,
        input_payload: object,
        output_dir: str | Path | None = None,
        data_paths: Mapping[str, str | Path] | Sequence[str | Path] = (),
        seed: int | None = None,
        tolerances: Mapping[str, object] | None = None,
        wall_time_s: float | None = None,
        accelerator: Mapping[str, object] | str | None = None,
        provenance: Mapping[str, object] | None = None,
        environment: Mapping[str, object] | None = None,
    ) -> Path:
        """Build and atomically write a complete artifact manifest."""

        manifest = build_study_manifest(
            artifact_kind,
            artifact_id,
            input_payload=input_payload,
            data_paths=data_paths,
            seed=seed,
            tolerances=tolerances,
            wall_time_s=wall_time_s,
            accelerator=accelerator,
            provenance=provenance,
            environment=environment,
        )
        destination = self.root if output_dir is None else Path(output_dir)
        return atomic_write_json(manifest.to_mapping(), destination / "manifest.json")


def build_study_manifest(
    artifact_kind: str,
    artifact_id: str,
    *,
    input_payload: object,
    data_paths: Mapping[str, str | Path] | Sequence[str | Path] = (),
    seed: int | None = None,
    tolerances: Mapping[str, object] | None = None,
    wall_time_s: float | None = None,
    accelerator: Mapping[str, object] | str | None = None,
    provenance: Mapping[str, object] | None = None,
    environment: Mapping[str, object] | None = None,
) -> StudyArtifactManifest:
    """Build a complete artifact manifest without writing it."""

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("artifact seed must be an integer")
    if wall_time_s is not None and wall_time_s < 0.0:
        raise ValueError("artifact wall_time_s must be non-negative")
    return StudyArtifactManifest(
        artifact_kind=_artifact_id(artifact_kind),
        artifact_id=_artifact_id(artifact_id),
        schema_version=STUDY_SCHEMA_VERSION,
        package_version=_package_version(),
        git_commit=_git_commit(),
        python_version=platform.python_version(),
        operating_system=f"{platform.system()} {platform.release()}",
        jax_version=_jax_version(),
        input_hash=hash_payload(input_payload),
        data_hashes=hash_data_paths(data_paths),
        seed=seed,
        tolerances={} if tolerances is None else dict(tolerances),
        wall_time_s=None if wall_time_s is None else float(wall_time_s),
        accelerator=_accelerator_mapping(accelerator),
        provenance={} if provenance is None else dict(provenance),
        environment={} if environment is None else dict(environment),
    )


def write_study_artifacts(
    study: StudyDefinition | Mapping[str, object],
    output_dir: str | Path,
    **metadata_values: object,
) -> Path:
    """Convenience wrapper for writing the root study snapshot and manifest."""

    return StudyArtifactWriter(output_dir).write_study(study, **cast(Any, metadata_values))


def write_study_manifest(
    study: StudyDefinition | Mapping[str, object],
    output_dir: str | Path,
    **metadata_values: object,
) -> Path:
    """Backward-readable alias for :func:`write_study_artifacts`."""

    return write_study_artifacts(study, output_dir, **metadata_values)


def hash_payload(payload: object) -> str:
    """Hash a sanitized payload using canonical JSON encoding."""

    normalized = _sanitize(_json_value(payload))
    encoded = json.dumps(
        normalized,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_data_paths(
    data_paths: Mapping[str, str | Path] | Sequence[str | Path],
) -> dict[str, str]:
    """Hash data files/directories without recording absolute local paths."""

    if isinstance(data_paths, Mapping):
        items = [(str(name), Path(path)) for name, path in data_paths.items()]
    else:
        items = [(Path(path).name, Path(path)) for path in data_paths]
    hashes: dict[str, str] = {}
    for name, path in sorted(items, key=lambda item: item[0]):
        safe_name = _artifact_id(name)
        if any(part in _LOCAL_ONLY_PARTS for part in path.parts):
            raise ValueError(f"refusing to fingerprint local-only data path {path.name!r}")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        elif path.is_dir():
            digest = _hash_directory(path)
        else:
            raise FileNotFoundError(f"artifact data path does not exist: {path.name}")
        hashes[safe_name] = digest
    return hashes


def atomic_write_json(payload: object, path: str | Path) -> Path:
    """Write JSON through a same-directory temporary file and atomic replace."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            _sanitize(_json_value(payload)),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def _hash_directory(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file() or any(part in _LOCAL_ONLY_PARTS | {".git"} for part in item.parts):
            continue
        relative = item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _json_value(value: object) -> object:
    if isinstance(value, StudyDefinition):
        return study_to_mapping(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sanitize(value: object, *, key: str = "") -> Any:
    if isinstance(value, Mapping):
        sanitized: dict[str, object] = {}
        for raw_key, item in value.items():
            name = str(raw_key)
            normalized = name.lower().replace("-", "_")
            if any(part in normalized for part in _SECRET_KEY_PARTS):
                continue
            sanitized[name] = _sanitize(item, key=normalized)
        return sanitized
    if isinstance(value, (tuple, list)):
        return [_sanitize(item, key=key) for item in value]
    if isinstance(value, str):
        expanded = _expand_home(value)
        path = Path(expanded)
        if _is_absolute_path(expanded):
            return path.name or "<absolute-path-redacted>"
        if any(part in _LOCAL_ONLY_PARTS for part in path.parts):
            return path.name or "<local-only-path-redacted>"
        return value
    return value


def _expand_home(value: str) -> str:
    if not value.startswith("~"):
        return value
    try:
        return str(Path(value).expanduser())
    except RuntimeError:
        # No home directory can be resolved; keep the literal string for the checks below.
        return value


def _is_absolute_path(value: str) -> bool:
    """Absolute in either path flavour.

    Artifacts may record a path written on another operating system (for example a
    POSIX path ``/tmp/...`` in a configuration reused on Windows). ``Path.is_absolute``
    only recognizes the native flavour, so a foreign absolute path would be written
    unchanged.
    """

    windows = PureWindowsPath(value)
    return PurePosixPath(value).is_absolute() or windows.is_absolute() or windows.root != ""


def _artifact_id(value: str) -> str:
    normalized = str(value).strip()
    if not normalized or normalized in {".", ".."}:
        raise ValueError("artifact identifier must be non-empty")
    if Path(normalized).name != normalized:
        raise ValueError("artifact identifier must not contain path separators")
    return normalized


def _package_version() -> str:
    try:
        return metadata.version("hetkin")
    except metadata.PackageNotFoundError:
        return "unknown"


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if len(commit) == 40 else None


def _jax_version() -> str | None:
    try:
        return metadata.version("jax")
    except metadata.PackageNotFoundError:
        return None


def _accelerator_mapping(value: Mapping[str, object] | str | None) -> dict[str, object]:
    if value is None:
        platform_name = os.environ.get("JAX_PLATFORMS", "unspecified")
        return {"platform": platform_name}
    if isinstance(value, str):
        return {"platform": value}
    return dict(value)


__all__ = [
    "STUDY_ARTIFACT_MANIFEST_VERSION",
    "StudyArtifactManifest",
    "StudyArtifactWriter",
    "atomic_write_json",
    "build_study_manifest",
    "hash_data_paths",
    "hash_payload",
    "write_study_artifacts",
    "write_study_manifest",
]
