"""Experimental data and observation-channel schema definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .observation import ObservationChannelSpec, observation_channel_from_mapping
from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_non_empty_name,
    ensure_unique_names,
)


@dataclass(frozen=True, slots=True)
class ExperimentDefinition:
    """Experimental context paired with a physical problem in a study."""

    name: str
    channels: tuple[ObservationChannelSpec, ...] = ()
    protocol_refs: tuple[str, ...] = ()
    raw_data_path: str | None = None
    calibration_path: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("experiment", self.name))
        channels = tuple(self.channels)
        ensure_unique_names("observation channel", (channel.name for channel in channels))
        object.__setattr__(self, "channels", channels)
        refs = tuple(
            ensure_non_empty_name("experiment protocol reference", value)
            for value in self.protocol_refs
        )
        if len(set(refs)) != len(refs):
            raise SchemaValidationError("experiment protocol_refs must be unique")
        object.__setattr__(self, "protocol_refs", refs)
        for field_name in ("raw_data_path", "calibration_path"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    ensure_non_empty_name(f"experiment {field_name}", value),
                )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="experiment metadata")
        )

    @property
    def observations(self) -> tuple[ObservationChannelSpec, ...]:
        """Compatibility alias for callers using observation terminology."""

        return self.channels


def experiment_from_mapping(payload: Mapping[str, object]) -> ExperimentDefinition:
    raw_channels = payload.get("channels", payload.get("observations", ()))
    if not isinstance(raw_channels, (list, tuple)):
        raise TypeError("experiment channels must be a sequence")
    channels: list[ObservationChannelSpec] = []
    for index, item in enumerate(raw_channels):
        if not isinstance(item, Mapping):
            raise TypeError(f"experiment.channels[{index}] must be a mapping")
        channels.append(observation_channel_from_mapping(item))
    raw_refs = payload.get("protocol_refs", ())
    if not isinstance(raw_refs, (list, tuple)):
        raise TypeError("experiment protocol_refs must be a sequence")
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_metadata, Mapping):
        raise TypeError("experiment metadata must be a mapping")
    return ExperimentDefinition(
        name=str(payload.get("name", "")),
        channels=tuple(channels),
        protocol_refs=tuple(str(value) for value in raw_refs),
        raw_data_path=(
            None if payload.get("raw_data_path") is None else str(payload["raw_data_path"])
        ),
        calibration_path=(
            None if payload.get("calibration_path") is None else str(payload["calibration_path"])
        ),
        metadata=dict(raw_metadata),
    )


__all__ = ["ExperimentDefinition", "experiment_from_mapping"]
