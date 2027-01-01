#!/usr/bin/env python3
"""Generate the public JSON Schema documents for canonical HetKin payloads."""

from __future__ import annotations

from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Literal, Union, cast, get_args, get_origin, get_type_hints

from .validation import CURRENT_SCHEMA_VERSION

_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


def problem_json_schema() -> dict[str, object]:
    """Return the canonical ``ProblemDefinition`` JSON Schema."""

    from . import ProblemDefinition

    builder = _SchemaBuilder()
    root = builder.schema_for(ProblemDefinition)
    return {
        "$schema": _JSON_SCHEMA_DRAFT,
        "$id": f"https://hetkin.dev/schemas/problem-v{CURRENT_SCHEMA_VERSION}.schema.json",
        "title": f"HetKin canonical problem v{CURRENT_SCHEMA_VERSION}",
        **root,
        "$defs": builder.definitions,
    }


def canonical_output_json_schema() -> dict[str, object]:
    """Return a schema accepting every canonical physical output family."""

    from .outputs import (
        KMCSteadyStateResult,
        KMCTrajectoryResult,
        PolarizationCurveResult,
        ReactorProfileResult,
        SteadyStateResult,
        TransientResult,
    )

    builder = _SchemaBuilder()
    output_types = (
        SteadyStateResult,
        TransientResult,
        ReactorProfileResult,
        PolarizationCurveResult,
        KMCSteadyStateResult,
        KMCTrajectoryResult,
    )
    return {
        "$schema": _JSON_SCHEMA_DRAFT,
        "$id": f"https://hetkin.dev/schemas/result-v{CURRENT_SCHEMA_VERSION}.schema.json",
        "title": f"HetKin canonical physical output v{CURRENT_SCHEMA_VERSION}",
        "oneOf": [builder.schema_for(item) for item in output_types],
        "$defs": builder.definitions,
    }


def runtime_json_schema() -> dict[str, object]:
    """Return the strict ``runtime.yaml`` override JSON Schema."""

    solver_methods = [
        "auto",
        "newton",
        "log_newton",
        "numbers_squared",
        "numbers_exponential",
    ]
    finite_number: dict[str, object] = {"type": "number"}
    integer: dict[str, object] = {"type": "integer"}
    return {
        "$schema": _JSON_SCHEMA_DRAFT,
        "$id": f"https://hetkin.dev/schemas/runtime-v{CURRENT_SCHEMA_VERSION}.schema.json",
        "title": f"HetKin runtime overrides v{CURRENT_SCHEMA_VERSION}",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "conditions": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "temperature_k": {**finite_number, "exclusiveMinimum": 0},
                    "total_pressure_bar": {**finite_number, "exclusiveMinimum": 0},
                    "potential_v": finite_number,
                    "ph": finite_number,
                    "gas_mole_fractions": {
                        "type": "object",
                        "additionalProperties": finite_number,
                    },
                    "species_activities": {
                        "type": "object",
                        "additionalProperties": finite_number,
                    },
                },
            },
            "solver": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "family": {"enum": ["meanfield", "lattice_kmc"]},
                    "mode": {
                        "enum": [
                            "steady_state",
                            "transient",
                            "reactor_profile",
                            "polarization",
                            "trajectory",
                            "kmc_steady_state",
                        ]
                    },
                    "meanfield": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "steady_state_tolerance": {
                                **finite_number,
                                "exclusiveMinimum": 0,
                            },
                            "max_newton_iterations": {**integer, "minimum": 1},
                            "transient_end_time_s": {
                                **finite_number,
                                "exclusiveMinimum": 0,
                            },
                            "transient_time_points": {**integer, "minimum": 1},
                            "solver_method": {"enum": solver_methods},
                        },
                    },
                    "lattice": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "max_events": {**integer, "minimum": 1},
                            "random_seed": integer,
                            "sampling_interval": {**integer, "minimum": 1},
                            "warmup_events": {**integer, "minimum": 0},
                            "backend": {"enum": ["python_baseline", "numba"]},
                        },
                    },
                },
            },
            "sample_steps": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "integer", "minimum": 0},
            },
            "output": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "write_canonical_output": {"type": "boolean"},
                    "write_summary": {"type": "boolean"},
                    "write_artifacts": {"type": "boolean"},
                    "output_format": {"enum": ["json", "yaml"]},
                },
            },
        },
    }


def write_public_json_schemas(directory: str | Path) -> tuple[Path, ...]:
    """Write problem/runtime/result JSON Schemas to ``directory``."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    payloads = {
        f"problem-v{CURRENT_SCHEMA_VERSION}.schema.json": problem_json_schema(),
        f"runtime-v{CURRENT_SCHEMA_VERSION}.schema.json": runtime_json_schema(),
        f"result-v{CURRENT_SCHEMA_VERSION}.schema.json": canonical_output_json_schema(),
    }
    written: list[Path] = []
    for name, payload in payloads.items():
        path = target / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        written.append(path)
    return tuple(written)


class _SchemaBuilder:
    def __init__(self) -> None:
        self.definitions: dict[str, object] = {}
        self._building: set[str] = set()

    def schema_for(self, annotation: Any) -> dict[str, object]:
        if annotation in {Any, object}:
            return {}
        origin = get_origin(annotation)
        if origin in {UnionType, Union}:
            branches = get_args(annotation)
            return {"anyOf": [self.schema_for(branch) for branch in branches]}
        if origin is Literal:
            return {"enum": list(get_args(annotation))}
        if annotation is NoneType:
            return {"type": "null"}
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return {"type": "string", "enum": [item.value for item in annotation]}
        if isinstance(annotation, type) and is_dataclass(annotation):
            return self._dataclass_ref(annotation)
        if origin in {list, tuple}:
            args = get_args(annotation)
            item_type = args[0] if args else Any
            schema: dict[str, object] = {"type": "array", "items": self.schema_for(item_type)}
            if origin is tuple and len(args) > 1 and args[1] is not Ellipsis:
                schema = {
                    "type": "array",
                    "prefixItems": [self.schema_for(item) for item in args],
                    "minItems": len(args),
                    "maxItems": len(args),
                }
            return schema
        if origin is dict:
            args = get_args(annotation)
            value_type = args[1] if len(args) == 2 else Any
            return {"type": "object", "additionalProperties": self.schema_for(value_type)}
        if annotation is str:
            return {"type": "string"}
        if annotation is bool:
            return {"type": "boolean"}
        if annotation is int:
            return {"type": "integer"}
        if annotation is float:
            return {"type": "number"}
        return {}

    def _dataclass_ref(self, annotation: type[object]) -> dict[str, object]:
        name = annotation.__name__
        if name not in self.definitions and name not in self._building:
            self._building.add(name)
            type_hints = get_type_hints(annotation)
            properties: dict[str, object] = {}
            required: list[str] = []
            for item in fields(cast(Any, annotation)):
                field_schema = self.schema_for(type_hints.get(item.name, item.type))
                field_schema = _apply_field_constraints(name, item.name, field_schema)
                if item.name == "schema_version":
                    field_schema = {"type": "string", "const": CURRENT_SCHEMA_VERSION}
                properties[item.name] = field_schema
                if (
                    item.default is MISSING
                    and item.default_factory is MISSING
                    or name == "ProblemDefinition"
                    and item.name == "schema_version"
                ):
                    required.append(item.name)
            definition: dict[str, object] = {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
            }
            if required:
                definition["required"] = required
            _apply_dataclass_constraints(name, definition)
            self.definitions[name] = definition
            self._building.remove(name)
        return {"$ref": f"#/$defs/{name}"}


def _apply_field_constraints(
    owner: str,
    field_name: str,
    schema: dict[str, object],
) -> dict[str, object]:
    constrained = dict(schema)
    if field_name in {"name", "species", "reaction", "label", "coordinate_name", "formula"}:
        constrained.setdefault("minLength", 1)

    exclusive_positive = {
        ("ConditionSet", "temperature_k"),
        ("ConditionSet", "total_pressure_bar"),
        ("MeanfieldNumerics", "steady_state_tolerance"),
        ("MeanfieldNumerics", "transient_end_time_s"),
        ("KMCSteadyStateOptions", "tolerance"),
        ("KmcAccelerationDef", "equilibration_threshold"),
        ("KmcAccelerationDef", "max_rescale_factor"),
        ("KmcAccelerationDef", "tau_epsilon"),
        ("ReactionKinetics", "prefactor"),
        ("ReactionKinetics", "reverse_prefactor"),
        ("ReactorContractDef", "volume_m3"),
        ("ReactorContractDef", "residence_time_s"),
    }
    nonnegative = {
        ("LatticeNumerics", "warmup_events"),
        ("KMCSteadyStateOptions", "min_warmup_events"),
    }
    positive_integer = {
        ("MeanfieldNumerics", "max_newton_iterations"),
        ("MeanfieldNumerics", "transient_time_points"),
        ("LatticeNumerics", "max_events"),
        ("LatticeNumerics", "sampling_interval"),
        ("KMCSteadyStateOptions", "window_events"),
        ("KMCSteadyStateOptions", "max_total_events"),
        ("KMCSteadyStateOptions", "production_events"),
        ("KMCSteadyStateOptions", "production_samples"),
        ("KmcAccelerationDef", "detection_window"),
        ("KmcAccelerationDef", "min_events_per_step"),
        ("SpeciesDef", "site_occupancy"),
    }
    if (owner, field_name) in exclusive_positive:
        constrained["exclusiveMinimum"] = 0
    if (owner, field_name) in nonnegative:
        constrained["minimum"] = 0
    if (owner, field_name) in positive_integer:
        constrained["minimum"] = 1
    if owner == "KMCSteadyStateOptions" and field_name == "n_windows":
        constrained["minimum"] = 2
        constrained["multipleOf"] = 2
    if owner == "KmcAccelerationDef" and field_name == "strategy":
        constrained.clear()
        constrained.update(
            {
                "type": "string",
                "enum": ["none", "superbasin", "rate_rescaling", "tau_leaping"],
            }
        )
    if owner == "KmcAccelerationDef" and field_name == "equilibration_threshold":
        constrained["exclusiveMaximum"] = 1
    if owner == "KmcAccelerationDef" and field_name == "max_rescale_factor":
        constrained["minimum"] = 1
    if owner == "MechanismDef" and field_name in {"species", "reactions"}:
        constrained["minItems"] = 1
    return constrained


def _apply_dataclass_constraints(name: str, definition: dict[str, object]) -> None:
    if name != "ProblemDefinition":
        return
    definition["allOf"] = [
        {
            "if": {
                "properties": {
                    "solver": {
                        "properties": {"mode": {"const": "polarization"}},
                        "required": ["mode"],
                    }
                }
            },
            "then": {
                "required": ["polarization"],
                "properties": {"polarization": {"not": {"type": "null"}}},
            },
        },
        {
            "if": {
                "properties": {
                    "solver": {
                        "properties": {"family": {"const": "lattice_kmc"}},
                        "required": ["family"],
                    }
                }
            },
            "then": {
                "required": ["lattice"],
                "properties": {
                    "lattice": {"not": {"type": "null"}},
                    "solver": {
                        "properties": {"mode": {"enum": ["trajectory", "kmc_steady_state"]}},
                    },
                },
            },
        },
        {
            "if": {
                "properties": {
                    "solver": {
                        "properties": {"mode": {"const": "kmc_steady_state"}},
                        "required": ["mode"],
                    }
                }
            },
            "then": {
                "properties": {
                    "solver": {
                        "required": ["kmc_steady_state"],
                        "properties": {"kmc_steady_state": {"not": {"type": "null"}}},
                    }
                }
            },
        },
        {
            "if": {
                "properties": {
                    "solver": {
                        "required": ["acceleration"],
                        "properties": {"acceleration": {"not": {"type": "null"}}},
                    }
                }
            },
            "then": {
                "properties": {
                    "solver": {
                        "properties": {
                            "family": {"const": "lattice_kmc"},
                            "mode": {"const": "trajectory"},
                        }
                    }
                }
            },
        },
        {
            "if": {
                "properties": {
                    "solver": {
                        "properties": {"mode": {"const": "reactor_profile"}},
                        "required": ["mode"],
                    }
                }
            },
            "then": {
                "anyOf": [
                    {
                        "required": ["reactor"],
                        "properties": {"reactor": {"not": {"type": "null"}}},
                    },
                    {
                        "required": ["reactor_network"],
                        "properties": {"reactor_network": {"not": {"type": "null"}}},
                    },
                ]
            },
        },
    ]


__all__ = [
    "canonical_output_json_schema",
    "problem_json_schema",
    "runtime_json_schema",
    "write_public_json_schemas",
]
