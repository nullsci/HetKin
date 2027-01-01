#!/usr/bin/env python3
"""Schema-to-runtime compilation helpers."""

from __future__ import annotations

# Import side effect: enforce JAX float64 before any JAX-backed module is imported.
from hetkin.core import precision as _precision  # noqa: F401

from .compiler import (
    CompiledLatticeProblem,
    CompiledLatticeState,
    CompiledMeanfieldProblem,
    CompiledMeanfieldState,
    LatticeRuntimeOptions,
    MeanfieldReactorContract,
    MeanfieldRuntimeContract,
    MeanfieldRuntimeOptions,
    compile_lattice_problem,
    compile_meanfield_problem,
    compile_problem,
    serialize_meanfield_reactor_contract,
)
from .diagnostics import (
    CompileDiagnostic,
    ReactionBalanceWarning,
    list_compile_status_codes,
    remediation_for_status_code,
)
from .runtime_graph import CompiledRuntimeGraph, RuntimeGraphDiagnostics
from .state_layout import StateLayout, StateSlice
from .study_compiler import (
    CompiledDesignRequest,
    CompiledInferenceParameter,
    CompiledInferenceRequest,
    CompiledMeanfieldPhysicsComponent,
    CompiledObservationChannel,
    CompiledPhysicalProblem,
    CompiledStudy,
    compile_study,
)
from .study_inference import (
    StudyLikelihood,
    StudySlotBinding,
    compile_study_likelihood,
    set_study_protocol_value,
    study_controls_with_overrides,
)

__all__ = [
    "CompiledLatticeState",
    "CompiledLatticeProblem",
    "CompiledMeanfieldState",
    "CompiledMeanfieldProblem",
    "CompiledMeanfieldPhysicsComponent",
    "CompiledObservationChannel",
    "CompiledInferenceParameter",
    "CompiledInferenceRequest",
    "CompiledDesignRequest",
    "CompiledPhysicalProblem",
    "CompiledRuntimeGraph",
    "CompiledStudy",
    "CompileDiagnostic",
    "ReactionBalanceWarning",
    "LatticeRuntimeOptions",
    "MeanfieldReactorContract",
    "MeanfieldRuntimeContract",
    "MeanfieldRuntimeOptions",
    "RuntimeGraphDiagnostics",
    "StateLayout",
    "StateSlice",
    "StudyLikelihood",
    "StudySlotBinding",
    "compile_study_likelihood",
    "set_study_protocol_value",
    "study_controls_with_overrides",
    "list_compile_status_codes",
    "remediation_for_status_code",
    "compile_lattice_problem",
    "compile_meanfield_problem",
    "compile_problem",
    "compile_study",
    "serialize_meanfield_reactor_contract",
]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
