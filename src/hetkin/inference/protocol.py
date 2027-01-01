"""First-class experimental protocol for inference.

An :class:`ExperimentProtocol` is a *first-class object* describing the
conditions under which data were (or will be) collected: temperature, gas
partial pressures, and -- for electrochemical systems -- the applied potential.
It is the unit of the ``hetkin fit`` / ``hetkin infer`` / ``hetkin design-next``
workflow: a protocol plus a :class:`~hetkin.observations.channels.ChannelObservationModel`
plus observed data defines an :class:`~hetkin.inference.problem.InferenceProblem`.

Keeping the protocol explicit (rather than burying conditions in a problem file)
is what lets the same model be fit to many experiments, and lets optimal
experiment design propose *new* protocols (a new pulse length, potential, or
isotope switch) to maximize information gain.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, cast


@dataclass(frozen=True)
class ExperimentProtocol:
    """A single experimental condition (steady-state or transient).

    Parameters
    ----------
    temperature_k:
        Temperature in kelvin.
    gas_partial_pressures:
        Gas partial pressures in bar, keyed by gas species name.
    potential_v:
        Applied electrochemical potential (V vs RHE) for electrochemical
        systems; ``None`` for non-electrochemical (thermal catalysis).
    label:
        Human-readable label (provenance only).
    """

    temperature_k: float
    gas_partial_pressures: Mapping[str, float] = field(default_factory=dict)
    potential_v: float | None = None
    label: str = "experiment"

    def __post_init__(self) -> None:
        if self.temperature_k <= 0.0:
            raise ValueError(f"temperature_k must be positive, got {self.temperature_k}")
        object.__setattr__(self, "gas_partial_pressures", dict(self.gas_partial_pressures))

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ExperimentProtocol:
        raw_pressures = data.get("gas_partial_pressures", {}) or {}
        pressures = (
            {str(k): float(v) for k, v in raw_pressures.items()}
            if isinstance(raw_pressures, Mapping)
            else {}
        )
        raw_potential = data.get("potential_v")
        return cls(
            temperature_k=float(cast(Any, data["temperature_k"])),
            gas_partial_pressures=pressures,
            potential_v=(None if raw_potential is None else float(cast(Any, raw_potential))),
            label=str(data.get("label", "experiment")),
        )
