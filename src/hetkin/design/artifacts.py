"""Serializable prospective next-experiment artifact payloads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path


def _stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class NextExperimentArtifact:
    """Ranked candidates and provenance needed for prospective execution."""

    candidates: tuple[Mapping[str, object], ...]
    seed: int
    model_hash: str = ""
    posterior_hash: str = ""
    prospective: bool = True
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidates", tuple(dict(candidate) for candidate in self.candidates)
        )
        object.__setattr__(self, "metadata", dict(self.metadata))
        if not self.model_hash:
            object.__setattr__(self, "model_hash", _stable_hash(self.metadata.get("model", {})))
        if not self.posterior_hash:
            object.__setattr__(
                self, "posterior_hash", _stable_hash(self.metadata.get("posterior", {}))
            )

    @classmethod
    def from_ranked(
        cls,
        ranked: Sequence[Mapping[str, object]],
        *,
        seed: int,
        model: object | None = None,
        posterior: object | None = None,
        prospective: bool = True,
        metadata: Mapping[str, object] | None = None,
    ) -> NextExperimentArtifact:
        model_hash = _stable_hash(model if model is not None else {})
        posterior_hash = _stable_hash(posterior if posterior is not None else {})
        return cls(tuple(ranked), seed, model_hash, posterior_hash, prospective, metadata or {})

    def as_dict(self) -> dict[str, object]:
        return {
            "artifact_type": "next_experiment",
            "version": "1",
            "seed": self.seed,
            "prospective": self.prospective,
            "model_hash": self.model_hash,
            "posterior_hash": self.posterior_hash,
            "candidates": [dict(candidate) for candidate in self.candidates],
            "metadata": dict(self.metadata),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent, sort_keys=True, default=str)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> None:
        Path(path).write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> NextExperimentArtifact:
        raw_candidates = payload.get("candidates", [])
        if not isinstance(raw_candidates, (list, tuple)):
            raise ValueError("candidates must be a sequence")
        raw_seed = payload.get("seed", 0)
        if not isinstance(raw_seed, (int, str, float)):
            raise ValueError("seed must be numeric")
        raw_metadata = payload.get("metadata", {}) or {}
        if not isinstance(raw_metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        candidates = []
        for candidate in raw_candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("each candidate must be a mapping")
            candidates.append(dict(candidate))
        return cls(
            tuple(candidates),
            int(raw_seed),
            str(payload.get("model_hash", "")),
            str(payload.get("posterior_hash", "")),
            bool(payload.get("prospective", True)),
            dict(raw_metadata),
        )

    @classmethod
    def read_json(cls, path: str | Path) -> NextExperimentArtifact:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


NextExperimentPayload = NextExperimentArtifact

__all__ = ["NextExperimentArtifact", "NextExperimentPayload"]
