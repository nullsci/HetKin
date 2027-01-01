#!/usr/bin/env python3
"""Deterministic report surfaces.

Two independent report families live here:

- HTML/manifest report bundles for canonical and analysis figures
  (:func:`write_figure_report_bundle`, :func:`write_canonical_report_bundle`).
- Auditable study evidence reports assembled from existing run/inference/design
  artifacts (:func:`build_study_report`), which only reference and hash what
  already exists on disk and never execute physics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, Any, Literal

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.execution import OutputArtifactRef
from hetkin.plots.style import finalize_figure
from hetkin.schema import (
    StudyDefinition,
    load_study,
    study_to_mapping,
    validate_study,
)

from .figures import FigureStyleSpec, write_canonical_figures
from .study import atomic_write_json, build_study_manifest, hash_data_paths, hash_payload
from .types import FigureKind

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="HTML report figure generation")


@dataclass(frozen=True, slots=True)
class ReportBundleSpec:
    formats: tuple[str, ...] = ("png", "svg", "pdf")
    title: str = "HetKin scientific report"
    palette: str = "nature"
    dpi: int = 300
    requested_chart_ids: tuple[str, ...] | None = None
    error_policy: Literal["raise", "record"] = "raise"

    def __post_init__(self) -> None:
        if self.error_policy not in {"raise", "record"}:
            raise ValueError("ReportBundleSpec.error_policy must be 'raise' or 'record'")
        if int(self.dpi) <= 0:
            raise ValueError("ReportBundleSpec.dpi must be > 0")
        object.__setattr__(self, "dpi", int(self.dpi))


@dataclass(frozen=True, slots=True)
class ReportBundleRef:
    output_dir: str
    manifest_path: str
    index_path: str
    artifacts: tuple[OutputArtifactRef, ...]


@dataclass(frozen=True, slots=True)
class ReportChartSpec:
    """One canonical chart family tracked by report manifests."""

    chart_id: str
    family: str
    role: str
    description: str


_CANONICAL_CHART_SPECS = (
    ReportChartSpec(
        FigureKind.STEADY_STATE_COVERAGES.value, "steady_state", "state", "Final surface coverages."
    ),
    ReportChartSpec(
        FigureKind.STEADY_STATE_NET_RATES.value,
        "steady_state",
        "kinetics",
        "Final net reaction rates.",
    ),
    ReportChartSpec(
        FigureKind.STEADY_STATE_CONVERGENCE.value,
        "steady_state",
        "diagnostics",
        "Solver convergence and effort.",
    ),
    ReportChartSpec(
        FigureKind.STEADY_STATE_TURNOVER_FREQUENCIES.value,
        "steady_state",
        "performance",
        "Turnover frequencies.",
    ),
    ReportChartSpec(
        FigureKind.STEADY_STATE_PRODUCT_SELECTIVITY.value,
        "steady_state",
        "performance",
        "Product selectivity.",
    ),
    ReportChartSpec(
        FigureKind.TRANSIENT_SURFACE_COVERAGES.value,
        "transient",
        "state",
        "Transient surface coverages.",
    ),
    ReportChartSpec(
        FigureKind.TRANSIENT_NET_RATES.value, "transient", "kinetics", "Transient net rates."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_SURFACE_COVERAGES.value, "reactor", "state", "Reactor surface coverages."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_GAS_MOLE_FRACTIONS.value, "reactor", "state", "Reactor gas composition."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_MOLAR_FLOWS.value, "reactor", "flow", "Reactor molar flows."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_MOLAR_AMOUNTS.value, "reactor", "inventory", "Reactor molar amounts."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_GAS_TEMPERATURE.value, "reactor", "thermal", "Reactor gas temperature."
    ),
    ReportChartSpec(
        FigureKind.REACTOR_MASS_TRANSFER_PROFILE.value,
        "reactor",
        "transport",
        "Coupled bulk/interfacial pressures and dimensionless transport diagnostics.",
    ),
    ReportChartSpec(
        FigureKind.WASHCOAT_EFFECTIVENESS.value,
        "reactor",
        "transport",
        "Intra-particle washcoat radial pressure and effectiveness profile.",
    ),
    ReportChartSpec(
        FigureKind.POLARIZATION_IV_CURVE.value,
        "polarization",
        "electrochem",
        "Current-potential response.",
    ),
    ReportChartSpec(
        FigureKind.POLARIZATION_COVERAGES.value,
        "polarization",
        "state",
        "Coverage-potential response.",
    ),
    ReportChartSpec(
        FigureKind.LATTICE_STEADY_STATE_SUMMARY.value,
        "kmc_steady_state",
        "diagnostics",
        "KMC steady-state summary.",
    ),
    ReportChartSpec(
        FigureKind.LATTICE_STEADY_STATE_TOFS.value,
        "kmc_steady_state",
        "performance",
        "KMC process TOFs.",
    ),
    ReportChartSpec(
        FigureKind.LATTICE_TRAJECTORY_COVERAGES.value,
        "kmc_trajectory",
        "state",
        "KMC coverage by sampled step.",
    ),
    ReportChartSpec(
        FigureKind.LATTICE_TRAJECTORY_TIME_COVERAGES.value,
        "kmc_trajectory",
        "state",
        "KMC coverage by physical time.",
    ),
    ReportChartSpec(
        FigureKind.LATTICE_EVENT_COUNTS.value,
        "kmc_trajectory",
        "events",
        "KMC cumulative event counts.",
    ),
)


def list_report_chart_specs(*, family: str | None = None) -> tuple[ReportChartSpec, ...]:
    """Return the deterministic catalog of canonical report chart families."""

    if family is None:
        return _CANONICAL_CHART_SPECS
    return tuple(spec for spec in _CANONICAL_CHART_SPECS if spec.family == family)


def _payload_family(payload: Any) -> str:
    from hetkin.schema import (
        KMCSteadyStateResult,
        KMCTrajectoryResult,
        PolarizationCurveResult,
        ReactorProfileResult,
        SteadyStateResult,
        TransientResult,
    )

    if isinstance(payload, SteadyStateResult):
        return "steady_state"
    if isinstance(payload, TransientResult):
        return "transient"
    if isinstance(payload, ReactorProfileResult):
        return "reactor"
    if isinstance(payload, PolarizationCurveResult):
        return "polarization"
    if isinstance(payload, KMCSteadyStateResult):
        return "kmc_steady_state"
    if isinstance(payload, KMCTrajectoryResult):
        return "kmc_trajectory"
    raise TypeError(f"unsupported canonical report payload type: {type(payload).__name__}")


_MIME_TYPES = {
    "png": "image/png",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
}


def _safe_stem(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()).strip("._")
    if not stem:
        raise ValueError("report chart name must contain a safe filename character")
    return stem


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chart_file(path: Path, root: Path) -> dict[str, object]:
    fmt = path.suffix.lower().lstrip(".")
    return {
        "path": path.relative_to(root).as_posix(),
        "format": fmt,
        "mime_type": _MIME_TYPES.get(fmt, "application/octet-stream"),
        "size_bytes": path.stat().st_size,
        "sha256": _digest(path),
    }


def _report_summary(charts: list[dict[str, object]]) -> dict[str, int]:
    return {
        status: sum(1 for chart in charts if chart.get("status") == status)
        for status in ("generated", "not_requested", "not_applicable", "unsupported", "failed")
    }


def _create_staging_root(root: Path) -> Path:
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(f"report output path already exists: {root}")
    return Path(tempfile.mkdtemp(prefix=f".{root.name}.report-", dir=root.parent))


def _publish_staging(staging: Path, root: Path) -> None:
    """Atomically publish a sibling staging directory without cross-device fallback."""

    if root.exists():
        raise FileExistsError(f"report output path already exists: {root}")
    os.replace(staging, root)


def _render_html(payload: Mapping[str, Any]) -> str:
    title = html.escape(str(payload["title"]))
    sections = []
    for chart in payload["charts"]:
        files = chart["files"]
        preview = next((item for item in files if item["format"] in {"png", "svg"}), None)
        links = " ".join(
            f'<a href="{html.escape(str(item["path"]))}">{html.escape(str(item["format"]).upper())}</a>'
            for item in files
        )
        image = (
            f'<img loading="lazy" src="{html.escape(str(preview["path"]))}" alt="{html.escape(str(chart["title"]))}">'
            if preview is not None
            else ""
        )
        status = html.escape(str(chart["status"]))
        reason = html.escape(str(chart.get("reason") or ""))
        status_detail = f'<span class="status status-{status}">{status.replace("_", " ")}</span>'
        if reason:
            status_detail += f'<p class="reason">{reason}</p>'
        sections.append(
            '<section class="chart">'
            f'<h2>{html.escape(str(chart["title"]))}</h2>'
            f'<p><span class="badge">{html.escape(str(chart["role"]))}</span> {status_detail} {links}</p>'
            f"{image}</section>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><style>
body{{font-family:system-ui,sans-serif;max-width:1280px;margin:auto;padding:2rem;color:#17212b;background:#f6f8fa}}
h1{{border-bottom:2px solid #0072B2;padding-bottom:.5rem}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:1.2rem}}
.chart{{background:white;border:1px solid #d9e0e6;border-radius:10px;padding:1rem;box-shadow:0 2px 8px #0001}}img{{width:100%;height:auto}}
.badge{{background:#e5f2fb;color:#005a8d;border-radius:999px;padding:.15rem .55rem;font-size:.82rem}}
.status{{border-radius:999px;padding:.15rem .55rem;font-size:.78rem;margin-left:.35rem}}.status-generated{{background:#e8f5e9;color:#1b5e20}}
.status-not_requested{{background:#fff8e1;color:#795548}}.status-not_applicable{{background:#eceff1;color:#455a64}}
.status-unsupported{{background:#ffebee;color:#b71c1c}}.status-failed{{background:#ffebee;color:#b71c1c}}.reason{{color:#52606d;font-size:.9rem}}
a{{color:#006ca6;margin-right:.5rem}}
</style></head><body><h1>{title}</h1><p>Figures are derived visualizations; JSON/numeric results remain authoritative.</p>
<div class="grid">{''.join(sections)}</div></body></html>"""


def write_figure_report_bundle(
    figures: Mapping[str, Figure],
    output_dir: str | Path,
    *,
    spec: ReportBundleSpec | None = None,
    descriptions: Mapping[str, str] | None = None,
) -> ReportBundleRef:
    """Save caller-provided figures once per format and write manifest plus HTML."""
    resolved = ReportBundleSpec() if spec is None else spec
    final_root = Path(output_dir)
    root: Path | None = None
    artifacts: list[OutputArtifactRef] = []
    chart_entries: list[dict[str, object]] = []
    seen_stems: dict[str, str] = {}
    try:
        root = _create_staging_root(final_root)
        figures_dir = root / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        for chart_name in sorted(figures, key=str.casefold):
            figure = figures[chart_name]
            stem = _safe_stem(chart_name)
            previous = seen_stems.get(stem.casefold())
            if previous is not None:
                raise ValueError(
                    f"report chart names {previous!r} and {chart_name!r} collide at safe stem {stem!r}"
                )
            seen_stems[stem.casefold()] = chart_name
            files: list[dict[str, object]] = []
            chart_artifacts: list[OutputArtifactRef] = []
            try:
                _plt().rcParams.update(
                    {
                        "pdf.fonttype": 42,
                        "ps.fonttype": 42,
                        "svg.fonttype": "none",
                        "savefig.dpi": resolved.dpi,
                    }
                )
                finalize_figure(figure)
                for fmt in resolved.formats:
                    normalized = fmt.lower().lstrip(".")
                    if normalized not in {"png", "svg", "pdf"}:
                        raise ValueError(f"unsupported report format {fmt!r}")
                    path = figures_dir / f"{stem}.{normalized}"
                    save_kwargs: dict[str, Any] = {
                        "bbox_inches": "tight",
                        "pad_inches": 0.06,
                        "facecolor": figure.get_facecolor(),
                    }
                    if normalized == "png":
                        save_kwargs["dpi"] = resolved.dpi
                    figure.savefig(path, **save_kwargs)
                    files.append(_chart_file(path, root))
                    chart_artifacts.append(
                        OutputArtifactRef(
                            kind=f"report:{stem}",
                            path=path.relative_to(root).as_posix(),
                            format=normalized,
                            description=(descriptions or {}).get(chart_name, chart_name),
                        )
                    )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                for path in figures_dir.glob(f"{stem}.*"):
                    path.unlink(missing_ok=True)
                if resolved.error_policy == "raise":
                    raise
                chart_entries.append(
                    {
                        "chart_id": stem,
                        "title": chart_name,
                        "role": "derived_analysis",
                        "description": (descriptions or {}).get(chart_name, chart_name),
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "files": [],
                    }
                )
                continue
            artifacts.extend(chart_artifacts)
            chart_entries.append(
                {
                    "chart_id": stem,
                    "title": chart_name,
                    "role": "derived_analysis",
                    "description": (descriptions or {}).get(chart_name, chart_name),
                    "status": "generated",
                    "reason": "",
                    "files": files,
                }
            )
        manifest: dict[str, Any] = {
            "format_name": "hetkin-figure-report",
            "format_version": 1,
            "title": resolved.title,
            "policy": {"formats": list(resolved.formats), "palette": resolved.palette},
            "charts": chart_entries,
            "summary": _report_summary(chart_entries),
        }
        manifest_path = root / "report-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        index_path = root / "index.html"
        index_path.write_text(_render_html(manifest), encoding="utf-8")
        _publish_staging(root, final_root)
        return ReportBundleRef(
            output_dir=final_root.as_posix(),
            manifest_path=(final_root / "report-manifest.json").as_posix(),
            index_path=(final_root / "index.html").as_posix(),
            artifacts=tuple(artifacts),
        )
    except Exception:
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        raise
    finally:
        for figure in figures.values():
            _plt().close(figure)


def write_canonical_report_bundle(
    payload: Any,
    output_dir: str | Path,
    *,
    spec: ReportBundleSpec | None = None,
) -> ReportBundleRef:
    """Organize canonical writers into the same manifest/HTML report layout."""
    resolved = ReportBundleSpec() if spec is None else spec
    final_root = Path(output_dir)
    root = _create_staging_root(final_root)
    figures_dir = root / "figures"
    style = FigureStyleSpec.from_palette(
        resolved.palette, formats=resolved.formats, dpi=resolved.dpi
    )
    try:
        artifacts = write_canonical_figures(payload, figures_dir, style=style)
        charts: dict[str, list[OutputArtifactRef]] = {}
        for artifact in artifacts:
            charts.setdefault(artifact.kind, []).append(artifact)
        payload_family = _payload_family(payload)
        generated_kinds = set(charts)
        entries: list[dict[str, object]] = []
        requested = set(resolved.requested_chart_ids or ())
        for chart_spec in _CANONICAL_CHART_SPECS:
            refs = charts.get(chart_spec.chart_id)
            if refs:
                files = [_chart_file(Path(ref.path), root) for ref in refs]
                entries.append(
                    {
                        "chart_id": chart_spec.chart_id,
                        "title": refs[0].description or chart_spec.description,
                        "role": chart_spec.role,
                        "description": refs[0].description or chart_spec.description,
                        "status": "generated",
                        "reason": "",
                        "files": files,
                    }
                )
                continue
            if chart_spec.family == payload_family:
                status = "not_applicable"
                reason = "The canonical payload does not contain the data required for this chart."
            elif chart_spec.chart_id in requested:
                status = "unsupported"
                reason = (
                    f"This requested chart requires a {chart_spec.family} payload, "
                    f"not {payload_family}."
                )
            else:
                status = "not_requested"
                reason = f"This chart belongs to the {chart_spec.family} canonical family."
            entries.append(
                {
                    "chart_id": chart_spec.chart_id,
                    "title": chart_spec.description,
                    "role": chart_spec.role,
                    "description": chart_spec.description,
                    "status": status,
                    "reason": reason,
                    "files": [],
                }
            )
        unexpected = generated_kinds - {item.chart_id for item in _CANONICAL_CHART_SPECS}
        for chart_id in sorted(unexpected):
            refs = charts[chart_id]
            entries.append(
                {
                    "chart_id": chart_id,
                    "title": refs[0].description or chart_id,
                    "role": "canonical_output_visualization",
                    "description": refs[0].description or chart_id,
                    "status": "generated",
                    "reason": "",
                    "files": [_chart_file(Path(ref.path), root) for ref in refs],
                }
            )
        manifest: dict[str, Any] = {
            "format_name": "hetkin-figure-report",
            "format_version": 1,
            "title": resolved.title,
            "policy": {"formats": list(resolved.formats), "palette": resolved.palette},
            "charts": entries,
            "summary": _report_summary(entries),
        }
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "report-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        index_path = root / "index.html"
        index_path.write_text(_render_html(manifest), encoding="utf-8")
        report_artifacts = tuple(
            OutputArtifactRef(
                kind=artifact.kind,
                path=Path(artifact.path).relative_to(root).as_posix(),
                format=artifact.format,
                description=artifact.description,
            )
            for artifact in artifacts
        )
        _publish_staging(root, final_root)
        return ReportBundleRef(
            final_root.as_posix(),
            (final_root / "report-manifest.json").as_posix(),
            (final_root / "index.html").as_posix(),
            report_artifacts,
        )
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# Study evidence reports
# ---------------------------------------------------------------------------

REPORT_SCHEMA_VERSION = 1

_REPORT_ROLES = ("run", "fit", "design")
# Bounded per-artifact summary keys copied into the report. Larger payloads
# stay out; their integrity is covered by the recorded content hash.
_REPORT_SUMMARY_KEYS = (
    "kind",
    "status",
    "converged",
    "method",
    "log_likelihood",
    "physical_execution",
    "experimental",
    "dry_run",
)


def build_study_report(
    study_path: str | Path,
    output_dir: str | Path,
    *,
    run: str | Path | None = None,
    fit: str | Path | None = None,
    design: str | Path | None = None,
    seed: int | None = None,
) -> dict[str, object]:
    """Build a ``report.json`` evidence report for a study plus referenced artifacts.

    ``run``, ``fit``, and ``design`` accept an artifact directory (containing
    ``artifact.json`` written by :class:`StudyArtifactWriter`) or a JSON file
    written by a study CLI command. The study must validate cleanly; otherwise
    :class:`ValueError` is raised and no report is written.
    """

    study_path = Path(study_path)
    study = load_study(study_path)
    validation = validate_study(study_path)
    if not validation.is_valid:
        messages = "; ".join(issue.message for issue in validation.errors)
        raise ValueError(f"study is invalid: {messages}")

    referenced = [
        _referenced_artifact(role, path)
        for role, path in (("run", run), ("fit", fit), ("design", design))
        if path is not None
    ]

    payload: dict[str, object] = {
        "kind": "study_report",
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "status": "assembled",
        "study_name": study.name,
        "study_schema_version": study.schema_version,
        "study_input_hash": hash_payload(study_to_mapping(study)),
        "study_valid": True,
        "study_issues": [
            {
                "code": issue.code,
                "severity": issue.severity.value,
                "path": issue.path,
                "message": issue.message,
                "hint": issue.hint,
            }
            for issue in validation.issues
        ],
        "referenced_artifacts": referenced,
        "physical_execution": False,
        "physics_consistency": _physics_consistency_block(study),
        "note": (
            "evidence assembly only; the report references and hashes existing "
            "artifacts and does not execute physics or create results"
        ),
    }

    output = Path(output_dir)
    atomic_write_json(payload, output / "report.json")
    data_paths: dict[str, str | Path] = {"study": study_path}
    for entry in referenced:
        role = str(entry["role"])
        data_paths[role] = Path(str(entry["source_path"]))
    manifest = build_study_manifest(
        "report",
        "report",
        input_payload=payload,
        data_paths=data_paths,
        seed=seed,
        provenance={
            "source": "hetkin.artifacts.report",
            "command": "report_build",
            "physical_execution": False,
        },
    )
    atomic_write_json(manifest.to_mapping(), output / "manifest.json")
    return payload


def _physics_consistency_block(study: StudyDefinition) -> dict[str, object] | None:
    """Compile-only detailed-balance summary for the study's inline problem.

    Diagnostics, not execution: compilation builds the kinetic parameters and
    the report records either the residual summary or the failure honestly.
    """
    from hetkin.compile.diagnostics import detailed_balance_report
    from hetkin.schema import ProblemDefinition as _Problem

    problem = study.problem
    if not isinstance(problem, _Problem):
        return None
    try:
        report = detailed_balance_report(problem)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return {"status": "unavailable", "detail": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "ok",
        "temperature_k": report.temperature_k,
        "n_reactions_checked": len(report.entries),
        "n_violated": report.n_violated,
        "max_residual": report.max_residual,
        "violated_reactions": list(report.violated_reactions),
    }


def _referenced_artifact(role: str, path: str | Path) -> dict[str, object]:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"{role} artifact path does not exist: {resolved}")
    if resolved.is_dir():
        artifact_file = resolved / "artifact.json"
        manifest_file = resolved / "manifest.json"
        if not artifact_file.is_file():
            raise ValueError(f"{role} artifact directory must contain artifact.json: {resolved}")
        payload = _load_json(artifact_file)
        manifest = _load_json(manifest_file) if manifest_file.is_file() else {}
    elif resolved.suffix.lower() == ".json":
        artifact_file = resolved
        payload = _load_json(resolved)
        manifest = {}
    else:
        raise ValueError(f"{role} artifact must be a directory or a .json file: {resolved}")
    if not isinstance(payload, Mapping):
        raise ValueError(f"{role} artifact payload must be a JSON mapping: {resolved}")

    summary: dict[str, object] = {
        "role": role,
        "name": resolved.name,
        "source_path": str(resolved),
        "sha256": hash_data_paths({role: resolved})[role],
    }
    artifact_kind = manifest.get("artifact_kind")
    if isinstance(artifact_kind, str) and artifact_kind:
        summary["artifact_kind"] = artifact_kind
    input_hash = manifest.get("input_hash")
    if isinstance(input_hash, str) and input_hash:
        summary["manifest_input_hash"] = input_hash
    summary.update(_bounded_summary(payload))
    return summary


def _bounded_summary(payload: Mapping[str, Any]) -> dict[str, object]:
    selected: dict[str, object] = {}
    for key in _REPORT_SUMMARY_KEYS:
        value = payload.get(key)
        if isinstance(value, (str, bool, int, float)):
            selected[key] = value
        elif isinstance(value, Mapping):
            selected[key] = _scalar_mapping(value)
    parameters = payload.get("parameters")
    if isinstance(parameters, Mapping):
        selected["parameters"] = _scalar_mapping(parameters)
    return selected


def _scalar_mapping(payload: Mapping[str, Any]) -> dict[str, object]:
    return {
        str(name): item
        for name, item in payload.items()
        if isinstance(item, (str, bool, int, float))
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "ReportBundleRef",
    "ReportBundleSpec",
    "ReportChartSpec",
    "build_study_report",
    "list_report_chart_specs",
    "write_canonical_report_bundle",
    "write_figure_report_bundle",
]
