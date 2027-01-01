"""Active-experiment and protocol-design request schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import cast

from .validation import (
    SchemaValidationError,
    copy_metadata,
    ensure_finite,
    ensure_integer,
    ensure_non_empty_name,
)


class DesignObjective(str, Enum):
    INFORMATION_GAIN = "information_gain"
    MECHANISM_DISCRIMINATION = "mechanism_discrimination"
    TARGET_PARTIAL_CURRENT = "target_partial_current"
    PERFORMANCE = "performance"
    BATCH_BAYESIAN_OPTIMIZATION = "batch_bayesian_optimization"


@dataclass(frozen=True, slots=True)
class DesignVariableSpec:
    """One bounded scalar field exposed to a design optimizer."""

    name: str
    path: str
    bounds: tuple[float, float]
    unit: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", ensure_non_empty_name("design variable", self.name))
        object.__setattr__(self, "path", ensure_non_empty_name("design variable path", self.path))
        if len(self.bounds) != 2:
            raise SchemaValidationError("design variable bounds must contain lower and upper")
        lower = ensure_finite(self.bounds[0], field_name=f"design variable {self.name} lower bound")
        upper = ensure_finite(self.bounds[1], field_name=f"design variable {self.name} upper bound")
        if lower >= upper:
            raise SchemaValidationError(
                f"design variable {self.name!r} lower bound must be less than upper bound"
            )
        object.__setattr__(self, "bounds", (lower, upper))
        if self.unit is not None:
            object.__setattr__(
                self, "unit", ensure_non_empty_name("design variable unit", self.unit)
            )


@dataclass(frozen=True, slots=True)
class DesignDefinition:
    """Objective and bounded variables for an experiment-design request."""

    objective: DesignObjective = DesignObjective.INFORMATION_GAIN
    variables: tuple[DesignVariableSpec, ...] = ()
    protocol_refs: tuple[str, ...] = ()
    n_experiments: int = 1
    constraints: tuple[str, ...] = ()
    waveform_constraints: dict[str, object] = field(default_factory=dict)
    batch_bo: bool = False
    seed: int | None = None
    options: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    experimental: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.objective, DesignObjective):
            raw_objective = str(self.objective).strip().lower().replace("-", "_")
            aliases = {
                "eig": DesignObjective.INFORMATION_GAIN,
                "information_gain": DesignObjective.INFORMATION_GAIN,
                "mechanism": DesignObjective.MECHANISM_DISCRIMINATION,
                "mechanism_discrimination": DesignObjective.MECHANISM_DISCRIMINATION,
                "performance": DesignObjective.PERFORMANCE,
                "target_partial_current": DesignObjective.TARGET_PARTIAL_CURRENT,
                "batch_bo": DesignObjective.BATCH_BAYESIAN_OPTIMIZATION,
                "batch_bayesian_optimization": DesignObjective.BATCH_BAYESIAN_OPTIMIZATION,
            }
            try:
                object.__setattr__(self, "objective", aliases[raw_objective])
            except KeyError as exc:
                raise SchemaValidationError(
                    f"unsupported design objective {self.objective!r}; supported objectives are "
                    f"{tuple(item.value for item in DesignObjective)}"
                ) from exc
        variables = tuple(self.variables)
        names = [value.name for value in variables]
        if len(set(names)) != len(names):
            raise SchemaValidationError("design variable names must be unique")
        object.__setattr__(self, "variables", variables)
        refs = tuple(
            ensure_non_empty_name("design protocol reference", value)
            for value in self.protocol_refs
        )
        if len(set(refs)) != len(refs):
            raise SchemaValidationError("design protocol_refs must be unique")
        object.__setattr__(self, "protocol_refs", refs)
        count = ensure_integer(self.n_experiments, field_name="design n_experiments")
        if count <= 0:
            raise SchemaValidationError("design n_experiments must be > 0")
        object.__setattr__(self, "n_experiments", count)
        object.__setattr__(
            self,
            "constraints",
            tuple(ensure_non_empty_name("design constraint", value) for value in self.constraints),
        )
        raw_waveform_constraints = self.waveform_constraints
        if not isinstance(raw_waveform_constraints, Mapping):
            raise TypeError("design waveform_constraints must be a mapping")
        object.__setattr__(
            self,
            "waveform_constraints",
            {str(key): value for key, value in raw_waveform_constraints.items()},
        )
        if not isinstance(self.batch_bo, bool):
            raise SchemaValidationError("design batch_bo must be a boolean")
        if self.objective is DesignObjective.BATCH_BAYESIAN_OPTIMIZATION:
            object.__setattr__(self, "batch_bo", True)
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise SchemaValidationError("design seed must be an integer")
        object.__setattr__(
            self, "options", copy_metadata(self.options, field_name="design options")
        )
        object.__setattr__(
            self, "metadata", copy_metadata(self.metadata, field_name="design metadata")
        )


def design_from_mapping(payload: Mapping[str, object]) -> DesignDefinition:
    raw_variables = payload.get("variables", ())
    if not isinstance(raw_variables, (list, tuple)):
        raise TypeError("design variables must be a sequence")
    variables: list[DesignVariableSpec] = []
    for index, raw_variable in enumerate(raw_variables):
        if not isinstance(raw_variable, Mapping):
            raise TypeError(f"design.variables[{index}] must be a mapping")
        raw_bounds = raw_variable.get("bounds")
        if not isinstance(raw_bounds, (list, tuple)) or len(raw_bounds) != 2:
            raise TypeError(f"design.variables[{index}].bounds must be a two-item sequence")
        variables.append(
            DesignVariableSpec(
                name=str(raw_variable.get("name", "")),
                path=str(raw_variable.get("path", "")),
                bounds=(raw_bounds[0], raw_bounds[1]),
                unit=(None if raw_variable.get("unit") is None else str(raw_variable["unit"])),
            )
        )
    raw_refs = payload.get("protocol_refs", ())
    raw_constraints = payload.get("constraints", ())
    if not isinstance(raw_refs, (list, tuple)) or not isinstance(raw_constraints, (list, tuple)):
        raise TypeError("design protocol_refs and constraints must be sequences")
    raw_options = payload.get("options", {})
    raw_metadata = payload.get("metadata", {})
    if not isinstance(raw_options, Mapping) or not isinstance(raw_metadata, Mapping):
        raise TypeError("design options and metadata must be mappings")
    raw_seed = payload.get("seed")
    raw_waveform_constraints = payload.get("waveform_constraints", payload.get("waveform", {}))
    if not isinstance(raw_waveform_constraints, Mapping):
        raise TypeError("design waveform_constraints must be a mapping")
    return DesignDefinition(
        objective=cast(DesignObjective, str(payload.get("objective", "information_gain"))),
        variables=tuple(variables),
        protocol_refs=tuple(str(value) for value in raw_refs),
        n_experiments=cast(int, payload.get("n_experiments", 1)),
        constraints=tuple(str(value) for value in raw_constraints),
        waveform_constraints=dict(raw_waveform_constraints),
        batch_bo=bool(payload.get("batch_bo", payload.get("batch_bayesian_optimization", False))),
        seed=None if raw_seed is None else cast(int, raw_seed),
        options=dict(raw_options),
        metadata=dict(raw_metadata),
        experimental=bool(payload.get("experimental", True)),
    )


__all__ = [
    "DesignDefinition",
    "DesignObjective",
    "DesignVariableSpec",
    "design_from_mapping",
]
