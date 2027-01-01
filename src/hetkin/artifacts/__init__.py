#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Artifact writers and figure contracts for release-facing outputs.
"""

from importlib import import_module
from typing import Any

from .data_exports import (
    write_reactor_profile_data,
    write_surface_data,
    write_surface_matrix_data,
    write_surface_panel_data,
)
from .mechanism_graph import (
    MechanismGraph,
    MechanismGraphEdge,
    MechanismGraphNode,
    build_mechanism_graph,
    latex_model_summary,
    mechanism_graph_dot,
    validate_dot_text,
    write_latex_model_summary,
    write_mechanism_graph_artifact,
)
from .reference_manifest import (
    ALLOWED_BLOCKERS,
    ALLOWED_STATUSES,
    BLOCKED_NUMERIC_VALIDATION_FAILED,
    BLOCKED_UPSTREAM_BUILD_FAILED,
    BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING,
    REFERENCE_MANIFEST_NAME,
    REFERENCE_MANIFEST_VERSION,
    ReferenceManifestEntry,
    infer_reference_status,
    write_reference_manifest,
)
from .resume_log import (
    FORMAT_NAME,
    FORMAT_VERSION,
    ResumeLogEntry,
    ResumeLogFormatError,
    ResumeLogSample,
    append_sampling_line,
    header_line,
    parse_sampling_line,
    read_resume_log,
    resume_log_to_initial_state,
    sampling_line,
    write_resume_log,
)
from .study import (
    STUDY_ARTIFACT_MANIFEST_VERSION,
    StudyArtifactManifest,
    StudyArtifactWriter,
    atomic_write_json,
    build_study_manifest,
    hash_data_paths,
    hash_payload,
    write_study_artifacts,
    write_study_manifest,
)
from .types import (
    DataArtifactKind,
    DescriptorFigureFamily,
    FigureKind,
    SurfaceAnnotation,
    SurfaceFigureSpec,
    SurfacePanel,
    SurfaceScale,
)

__all__ = [
    "ALLOWED_BLOCKERS",
    "ALLOWED_STATUSES",
    "BLOCKED_NUMERIC_VALIDATION_FAILED",
    "BLOCKED_UPSTREAM_BUILD_FAILED",
    "BLOCKED_UPSTREAM_NUMERIC_REFERENCE_MISSING",
    "DataArtifactKind",
    "DescriptorFigureFamily",
    "FigureKind",
    "FIGURE_PALETTES",
    "FigurePaletteSpec",
    "FigureStyleSpec",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "MechanismGraph",
    "MechanismGraphEdge",
    "MechanismGraphNode",
    "REFERENCE_MANIFEST_NAME",
    "REFERENCE_MANIFEST_VERSION",
    "REPORT_SCHEMA_VERSION",
    "ReferenceManifestEntry",
    "ReportBundleRef",
    "ReportBundleSpec",
    "ReportChartSpec",
    "ResumeLogEntry",
    "ResumeLogFormatError",
    "ResumeLogSample",
    "SurfaceAnnotation",
    "SurfaceFigureSpec",
    "SurfacePanel",
    "SurfaceScale",
    "STUDY_ARTIFACT_MANIFEST_VERSION",
    "StudyArtifactManifest",
    "StudyArtifactWriter",
    "atomic_write_json",
    "append_sampling_line",
    "build_mechanism_graph",
    "build_study_manifest",
    "build_study_report",
    "get_figure_palette",
    "hash_data_paths",
    "hash_payload",
    "header_line",
    "infer_reference_status",
    "latex_model_summary",
    "list_report_chart_specs",
    "mechanism_graph_dot",
    "parse_sampling_line",
    "read_resume_log",
    "resume_log_to_initial_state",
    "sampling_line",
    "validate_dot_text",
    "write_canonical_figures",
    "write_canonical_report_bundle",
    "write_descriptor_surface_figures",
    "write_execution_figures",
    "write_figure_report_bundle",
    "write_latex_model_summary",
    "write_mechanism_graph_artifact",
    "write_reactor_profile_data",
    "write_reference_manifest",
    "write_resume_log",
    "write_surface_data",
    "write_surface_figures",
    "write_surface_matrix_data",
    "write_surface_matrix_figures",
    "write_surface_panel_data",
    "write_surface_panel_figures",
    "write_study_artifacts",
    "write_study_manifest",
]

_LAZY_EXPORTS = {
    "FIGURE_PALETTES": (".figures", "FIGURE_PALETTES"),
    "FigurePaletteSpec": (".figures", "FigurePaletteSpec"),
    "FigureStyleSpec": (".figures", "FigureStyleSpec"),
    "get_figure_palette": (".figures", "get_figure_palette"),
    "write_canonical_figures": (".figures", "write_canonical_figures"),
    "write_descriptor_surface_figures": (".figures", "write_descriptor_surface_figures"),
    "write_execution_figures": (".figures", "write_execution_figures"),
    "write_surface_figures": (".figures", "write_surface_figures"),
    "write_surface_matrix_figures": (".figures", "write_surface_matrix_figures"),
    "write_surface_panel_figures": (".figures", "write_surface_panel_figures"),
    "REPORT_SCHEMA_VERSION": (".report", "REPORT_SCHEMA_VERSION"),
    "ReportBundleRef": (".report", "ReportBundleRef"),
    "ReportBundleSpec": (".report", "ReportBundleSpec"),
    "ReportChartSpec": (".report", "ReportChartSpec"),
    "build_study_report": (".report", "build_study_report"),
    "list_report_chart_specs": (".report", "list_report_chart_specs"),
    "write_canonical_report_bundle": (".report", "write_canonical_report_bundle"),
    "write_figure_report_bundle": (".report", "write_figure_report_bundle"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
