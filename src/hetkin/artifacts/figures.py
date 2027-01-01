#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Programmatic figure writers for canonical outputs and descriptor surfaces.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.execution import (
    ExecutionResult,
    OutputArtifactRef,
    to_canonical_output,
)
from hetkin.plots.style import configure_matplotlib
from hetkin.schema import (
    KMCSteadyStateResult,
    KMCTrajectoryResult,
    PolarizationCurveResult,
    ReactorProfileResult,
    SteadyStateResult,
    TransientResult,
)

from ._figure_styles import (
    FIGURE_PALETTES as FIGURE_PALETTES,
    STATIC_FIGURE_FORMATS as STATIC_FIGURE_FORMATS,
    CanonicalFigurePayload as CanonicalFigurePayload,
    FigurePaletteSpec as FigurePaletteSpec,
    FigureStyleSpec as FigureStyleSpec,
    _annotate_bars as _annotate_bars,
    _compose_plot_title as _compose_plot_title,
    _configure_scalar_formatter as _configure_scalar_formatter,
    _emphasize_small_bars as _emphasize_small_bars,
    _join_axis_notes as _join_axis_notes,
    _max_finite_abs as _max_finite_abs,
    _max_finite_value as _max_finite_value,
    _maybe_add_axis_note as _maybe_add_axis_note,
    _metadata_for_format as _metadata_for_format,
    _nice_axis_limit as _nice_axis_limit,
    _normalize_figure_formats as _normalize_figure_formats,
    _resolve_bar_orientation as _resolve_bar_orientation,
    _resolve_display_scale as _resolve_display_scale,
    _resolve_stem as _resolve_stem,
    _save_figure_bundle as _save_figure_bundle,
    _scaled_axis_label as _scaled_axis_label,
    _set_nonnegative_bar_limits as _set_nonnegative_bar_limits,
    _set_series_coverage_limits as _set_series_coverage_limits,
    _set_series_value_limits as _set_series_value_limits,
    _set_signed_bar_limits as _set_signed_bar_limits,
    _should_force_bar_value_labels as _should_force_bar_value_labels,
    _style_quantitative_axis as _style_quantitative_axis,
    get_figure_palette as get_figure_palette,
)
from ._surface_plots import (
    write_descriptor_surface_figures as write_descriptor_surface_figures,
    write_ellipse_overlay_figure as write_ellipse_overlay_figure,
    write_surface_figures as write_surface_figures,
    write_surface_matrix_figures as write_surface_matrix_figures,
    write_surface_panel_figures as write_surface_panel_figures,
)
from .types import FigureKind


def _plt() -> Any:
    return require_matplotlib_pyplot(feature="canonical artifact figures")


def write_execution_figures(
    result: ExecutionResult,
    output_dir: str | Path,
    *,
    stem: str | None = None,
    style: FigureStyleSpec | None = None,
    attach_to_result: bool = False,
) -> tuple[OutputArtifactRef, ...]:
    """Write the default figure bundle for one execution result."""

    payload = to_canonical_output(result)
    artifacts = write_canonical_figures(payload, output_dir, stem=stem, style=style)
    if attach_to_result:
        result.artifacts = tuple(result.artifacts) + artifacts
    return artifacts


def _write_mapping_bar_artifact(
    values_by_label: Mapping[str, float | int],
    *,
    output_dir: Path,
    stem: str,
    title: str,
    y_label: str,
    kind: FigureKind,
    description: str,
    style: FigureStyleSpec,
) -> tuple[OutputArtifactRef, ...]:
    if not values_by_label:
        return ()
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    labels = list(values_by_label)
    values = [float(values_by_label[label]) for label in labels]
    numerical_zero = np.asarray([abs(value) < 1.0e-300 for value in values], dtype=bool)
    figure, axis = _plt().subplots(figsize=style.steady_state_figsize, layout="constrained")
    if bool(numerical_zero.all()):
        axis.text(
            0.5,
            0.5,
            "All values are numerical zero / underflow",
            ha="center",
            va="center",
            transform=axis.transAxes,
            color=style.surface_spine_color,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "none",
                "edgecolor": style.surface_spine_color,
            },
        )
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        try:
            return _save_figure_bundle(
                figure,
                output_dir=output_dir,
                stem=stem,
                style=style,
                kind=kind,
                description=description + " Values were below the numerical display floor.",
            )
        finally:
            _plt().close(figure)
    display_values = [
        0.0 if is_zero else value for value, is_zero in zip(values, numerical_zero, strict=True)
    ]
    orientation = _resolve_bar_orientation(labels, style)
    colors = [
        style.positive_rate_color if value >= 0.0 else style.negative_rate_color for value in values
    ]
    if orientation == "horizontal":
        axis.barh(
            labels,
            display_values,
            color=colors,
            edgecolor=style.surface_spine_color,
            linewidth=0.7,
        )
        axis.axvline(0.0, color=style.surface_spine_color, linewidth=0.8)
        axis.set_xlabel(y_label)
    else:
        axis.bar(
            labels,
            display_values,
            color=colors,
            edgecolor=style.surface_spine_color,
            linewidth=0.7,
        )
        axis.axhline(0.0, color=style.surface_spine_color, linewidth=0.8)
        axis.set_ylabel(y_label)
        _plt().setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    axis.set_title(title)
    _style_quantitative_axis(axis, style=style, grid_axis="both")
    try:
        return _save_figure_bundle(
            figure,
            output_dir=output_dir,
            stem=stem,
            style=style,
            kind=kind,
            description=description,
        )
    finally:
        _plt().close(figure)


def _write_convergence_artifact(
    *,
    converged: bool,
    residual_norm: float | None,
    iterations: int | None,
    output_dir: Path,
    stem: str,
    title: str,
    style: FigureStyleSpec,
    count_label: str = "Iterations",
    event_counts: Mapping[str, int] | None = None,
    durations_s: Mapping[str, float] | None = None,
) -> tuple[OutputArtifactRef, ...]:
    """Render dimensionally separate residual, count, event, and time diagnostics."""

    theme = configure_matplotlib(
        font_size=style.font_size,
        dpi=style.dpi,
        theme=style.theme,
    )
    panels: list[tuple[str, str, Mapping[str, float], bool]] = []
    if residual_norm is not None:
        panels.append(("Residual", "Residual norm", {"final": float(residual_norm)}, True))
    if iterations is not None:
        panels.append((count_label, "Count", {count_label.lower(): float(iterations)}, False))
    if event_counts:
        panels.append(
            (
                "Simulation events",
                "Event count",
                {str(key): float(value) for key, value in event_counts.items()},
                False,
            )
        )
    if durations_s:
        panels.append(
            (
                "Simulation time",
                "Duration (s)",
                {str(key): float(value) for key, value in durations_s.items()},
                False,
            )
        )
    if not panels:
        return ()
    figure, axes = _plt().subplots(
        1,
        len(panels),
        figsize=(max(5.2, 4.4 * len(panels)), 4.2),
        layout="constrained",
        squeeze=False,
    )
    for axis, (panel_title, x_label, metrics, logarithmic) in zip(
        axes.ravel(), panels, strict=True
    ):
        labels = list(metrics)
        values = np.asarray([metrics[label] for label in labels], dtype=float)
        if logarithmic:
            positive = values[np.isfinite(values) & (values > 0.0)]
            if positive.size:
                axis.barh(
                    labels,
                    values,
                    color=style.positive_rate_color if converged else style.negative_rate_color,
                    edgecolor=style.surface_spine_color,
                )
                axis.set_xscale("log")
            else:
                axis.text(
                    0.5,
                    0.5,
                    "Numerical zero / underflow",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                    color=theme.text_color,
                )
                axis.set_xticks([])
                axis.set_yticks([])
        else:
            axis.barh(
                labels,
                values,
                color=style.positive_rate_color if converged else style.negative_rate_color,
                edgecolor=style.surface_spine_color,
            )
        axis.set_xlabel(x_label)
        axis.set_title(panel_title)
        _style_quantitative_axis(axis, style=style, grid_axis="x")
    figure.suptitle(title + (" — converged" if converged else " — not converged"))
    try:
        return _save_figure_bundle(
            figure,
            output_dir=output_dir,
            stem=stem,
            style=style,
            kind=FigureKind.STEADY_STATE_CONVERGENCE,
            description="Solver convergence and dimensionally separated effort summary.",
        )
    finally:
        _plt().close(figure)


def write_canonical_figures(
    payload: CanonicalFigurePayload,
    output_dir: str | Path,
    *,
    stem: str | None = None,
    style: FigureStyleSpec | None = None,
) -> tuple[OutputArtifactRef, ...]:
    """Write the complete standard figure bundle for a canonical output payload."""

    resolved_style = FigureStyleSpec() if style is None else style
    resolved_dir = Path(output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_stem = _resolve_stem(stem, payload.metadata.problem_name)

    if isinstance(payload, SteadyStateResult):
        artifacts = _write_steady_state_coverages(
            payload, resolved_dir, resolved_stem, resolved_style
        ) + _write_steady_state_net_rates(payload, resolved_dir, resolved_stem, resolved_style)
        artifacts += _write_convergence_artifact(
            converged=payload.converged,
            residual_norm=payload.residual_norm,
            iterations=payload.iterations,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_convergence",
            title=_compose_plot_title(payload.metadata.problem_name, "solver convergence"),
            style=resolved_style,
        )
        if payload.turnover_frequencies:
            artifacts += _write_mapping_bar_artifact(
                payload.turnover_frequencies,
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_turnover_frequencies",
                title=_compose_plot_title(payload.metadata.problem_name, "turnover frequencies"),
                y_label="Turnover frequency",
                kind=FigureKind.STEADY_STATE_TURNOVER_FREQUENCIES,
                description="Steady-state turnover-frequency bars.",
                style=resolved_style,
            )
        if payload.product_selectivity:
            artifacts += _write_mapping_bar_artifact(
                payload.product_selectivity,
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_product_selectivity",
                title=_compose_plot_title(payload.metadata.problem_name, "product selectivity"),
                y_label="Selectivity",
                kind=FigureKind.STEADY_STATE_PRODUCT_SELECTIVITY,
                description="Steady-state product-selectivity bars.",
                style=resolved_style,
            )
        return artifacts

    if isinstance(payload, TransientResult):
        return _write_series_figure(
            x_values=payload.times_s,
            series=payload.surface_coverages,
            x_label="Time / s",
            y_label="Coverage",
            title=_compose_plot_title(payload.metadata.problem_name, "transient coverages"),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_surface_coverages",
            style=resolved_style,
            kind=FigureKind.TRANSIENT_SURFACE_COVERAGES,
            description="Transient surface coverage trajectories.",
        ) + _write_series_figure(
            x_values=payload.times_s,
            series=payload.net_rates,
            x_label="Time / s",
            y_label="Net rate",
            title=_compose_plot_title(payload.metadata.problem_name, "transient net rates"),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_net_rates",
            style=resolved_style,
            kind=FigureKind.TRANSIENT_NET_RATES,
            description="Transient net reaction-rate trajectories.",
        )

    if isinstance(payload, ReactorProfileResult):
        coordinate_label = payload.coordinate_name.replace("_", " ")
        arts: tuple[OutputArtifactRef, ...] = _write_series_figure(
            x_values=payload.coordinate_values,
            series=payload.surface_coverages,
            x_label=coordinate_label,
            y_label="Coverage",
            title=_compose_plot_title(payload.metadata.problem_name, "reactor surface coverages"),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_reactor_surface_coverages",
            style=resolved_style,
            kind=FigureKind.REACTOR_SURFACE_COVERAGES,
            description="Reactor-profile surface coverage traces.",
        )
        if payload.gas_mole_fractions:
            arts += _write_series_figure(
                x_values=payload.coordinate_values,
                series=payload.gas_mole_fractions,
                x_label=coordinate_label,
                y_label="Gas mole fraction",
                title=_compose_plot_title(payload.metadata.problem_name, "reactor gas fractions"),
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_reactor_gas_mole_fractions",
                style=resolved_style,
                kind=FigureKind.REACTOR_GAS_MOLE_FRACTIONS,
                description="Reactor-profile gas mole-fraction traces.",
            )
        if payload.molar_flows:
            arts += _write_series_figure(
                x_values=payload.coordinate_values,
                series=payload.molar_flows,
                x_label=coordinate_label,
                y_label="Molar flow / (mol s^-1)",
                title=_compose_plot_title(payload.metadata.problem_name, "reactor molar flows"),
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_reactor_molar_flows",
                style=resolved_style,
                kind=FigureKind.REACTOR_MOLAR_FLOWS,
                description="Reactor-profile species molar-flow traces.",
            )
        if payload.molar_amounts:
            arts += _write_series_figure(
                x_values=payload.coordinate_values,
                series=payload.molar_amounts,
                x_label=coordinate_label,
                y_label="Molar amount / mol",
                title=_compose_plot_title(payload.metadata.problem_name, "reactor molar amounts"),
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_reactor_molar_amounts",
                style=resolved_style,
                kind=FigureKind.REACTOR_MOLAR_AMOUNTS,
                description="Reactor-profile species molar-amount traces.",
            )
        if payload.gas_temperatures_k is not None:
            arts += _write_series_figure(
                x_values=payload.coordinate_values,
                series={"gas_temperature_K": payload.gas_temperatures_k},
                x_label=coordinate_label,
                y_label="Temperature / K",
                title=_compose_plot_title(payload.metadata.problem_name, "reactor gas temperature"),
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_reactor_gas_temperature",
                style=resolved_style,
                kind=FigureKind.REACTOR_GAS_TEMPERATURE,
                description="Reactor-profile gas temperature trace.",
            )
        arts += _write_reactor_transport_figures(
            payload=payload,
            coordinate_label=coordinate_label,
            output_dir=resolved_dir,
            stem=resolved_stem,
            style=resolved_style,
        )
        return arts

    if isinstance(payload, PolarizationCurveResult):
        iv = _write_series_figure(
            x_values=payload.potentials_V,
            series={"j": payload.current_densities_A_per_cm2},
            x_label="Potential / V",
            y_label="Current density / (A cm^-2)",
            title=_compose_plot_title(payload.metadata.problem_name, "polarization curve"),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_polarization_iv",
            style=resolved_style,
            kind=FigureKind.POLARIZATION_IV_CURVE,
            description="Electrochemical polarization curve (current vs potential).",
        )
        if not payload.coverages:
            return iv
        return iv + _write_series_figure(
            x_values=payload.potentials_V,
            series=payload.coverages,
            x_label="Potential / V",
            y_label="Coverage",
            title=_compose_plot_title(
                payload.metadata.problem_name, "polarization surface coverages"
            ),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_polarization_coverages",
            style=resolved_style,
            kind=FigureKind.POLARIZATION_COVERAGES,
            description="Surface coverages along the polarization sweep.",
        )

    if isinstance(payload, KMCSteadyStateResult):
        artifacts = _write_mapping_bar_artifact(
            payload.mean_coverages,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_kmc_mean_coverages",
            title=_compose_plot_title(payload.metadata.problem_name, "KMC mean coverages"),
            y_label="Mean coverage",
            kind=FigureKind.LATTICE_STEADY_STATE_SUMMARY,
            description="KMC steady-state mean coverages.",
            style=resolved_style,
        )
        if payload.process_tofs:
            artifacts += _write_mapping_bar_artifact(
                payload.process_tofs,
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_kmc_process_tofs",
                title=_compose_plot_title(payload.metadata.problem_name, "KMC process TOFs"),
                y_label="TOF",
                kind=FigureKind.LATTICE_STEADY_STATE_TOFS,
                description="KMC steady-state process turnover frequencies.",
                style=resolved_style,
            )
        artifacts += _write_convergence_artifact(
            converged=payload.converged,
            residual_norm=None,
            iterations=None,
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_kmc_phase_summary",
            title=_compose_plot_title(payload.metadata.problem_name, "KMC phase summary"),
            style=resolved_style,
            event_counts={
                "warmup": payload.warmup_events,
                "production": payload.production_events,
            },
            durations_s={
                "warmup": payload.warmup_time_s,
                "production": payload.production_time_s,
            },
        )
        return artifacts

    if isinstance(payload, KMCTrajectoryResult):
        steps = tuple(int(frame.step) for frame in payload.frames)
        coverage_series: dict[str, tuple[float, ...]] = {}
        for species_name in payload.frames[0].coverages:
            coverage_series[species_name] = tuple(
                float(frame.coverages[species_name]) for frame in payload.frames
            )
        step_artifacts = _write_series_figure(
            x_values=steps,
            series=coverage_series,
            x_label="KMC step",
            y_label="Coverage",
            title=_compose_plot_title(payload.metadata.problem_name, "trajectory coverages"),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_trajectory_coverages",
            style=resolved_style,
            kind=FigureKind.LATTICE_TRAJECTORY_COVERAGES,
            description="Sampled lattice trajectory coverage traces.",
        )
        times = tuple(float(frame.time_s) for frame in payload.frames)
        time_artifacts = _write_series_figure(
            x_values=times,
            series=coverage_series,
            x_label="Physical time / s",
            y_label="Coverage",
            title=_compose_plot_title(
                payload.metadata.problem_name, "trajectory coverages vs time"
            ),
            output_dir=resolved_dir,
            stem=f"{resolved_stem}_trajectory_time_coverages",
            style=resolved_style,
            kind=FigureKind.LATTICE_TRAJECTORY_TIME_COVERAGES,
            description="Sampled lattice coverage traces versus physical time.",
        )
        event_artifacts: tuple[OutputArtifactRef, ...] = ()
        if payload.final_event_counts:
            event_artifacts = _write_mapping_bar_artifact(
                payload.final_event_counts,
                output_dir=resolved_dir,
                stem=f"{resolved_stem}_event_counts",
                title=_compose_plot_title(payload.metadata.problem_name, "final event counts"),
                y_label="Event count",
                kind=FigureKind.LATTICE_EVENT_COUNTS,
                description="Final cumulative KMC event counts.",
                style=resolved_style,
            )
        return step_artifacts + time_artifacts + event_artifacts

    raise TypeError(f"unsupported canonical figure payload type: {type(payload).__name__}")


def _write_steady_state_coverages(
    payload: SteadyStateResult,
    output_dir: Path,
    stem: str,
    style: FigureStyleSpec,
) -> tuple[OutputArtifactRef, ...]:
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    labels = list(payload.surface_coverages)
    values = [float(payload.surface_coverages[label]) for label in labels]
    orientation = _resolve_bar_orientation(labels, style)
    figure, axis = _plt().subplots(figsize=style.steady_state_figsize, layout="constrained")
    if orientation == "horizontal":
        bars = axis.barh(
            labels,
            values,
            color=style.coverage_color,
            edgecolor=style.surface_spine_color,
            linewidth=0.8,
        )
        axis.set_xlabel("Coverage")
        axis.set_ylabel("Surface species")
        note = _set_nonnegative_bar_limits(axis, values, orientation=orientation, style=style)
        grid_axis: Literal["x", "y"] = "x"
    else:
        bars = axis.bar(
            labels,
            values,
            color=style.coverage_color,
            edgecolor=style.surface_spine_color,
            linewidth=0.8,
        )
        axis.set_xlabel("Surface species")
        axis.set_ylabel("Coverage")
        note = _set_nonnegative_bar_limits(axis, values, orientation=orientation, style=style)
        if len(labels) > 4 or max((len(str(lbl)) for lbl in labels), default=0) > 10:
            _plt().setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        grid_axis = "y"
    axis.set_title(_compose_plot_title(payload.metadata.problem_name, "steady-state coverages"))
    _emphasize_small_bars(
        axis,
        bars,
        values,
        orientation=orientation,
        colors=[style.coverage_color] * len(values),
    )
    if style.show_bar_values or _should_force_bar_value_labels(values, nonnegative=True):
        _annotate_bars(axis, bars, values, orientation=orientation, style=style)
    _maybe_add_axis_note(axis, note, style=style)
    _style_quantitative_axis(axis, style=style, grid_axis=grid_axis)
    try:
        return _save_figure_bundle(
            figure,
            output_dir=output_dir,
            stem=f"{stem}_surface_coverages",
            style=style,
            kind=FigureKind.STEADY_STATE_COVERAGES,
            description="Steady-state surface coverage bar chart.",
        )
    finally:
        _plt().close(figure)


def _write_steady_state_net_rates(
    payload: SteadyStateResult,
    output_dir: Path,
    stem: str,
    style: FigureStyleSpec,
) -> tuple[OutputArtifactRef, ...]:
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    labels = list(payload.net_rates)
    values = [float(payload.net_rates[label]) for label in labels]
    numerical_zero = np.asarray([abs(value) < 1.0e-300 for value in values], dtype=bool)
    if values and bool(numerical_zero.all()):
        figure, axis = _plt().subplots(figsize=style.steady_state_figsize, layout="constrained")
        axis.text(
            0.5,
            0.5,
            "All net rates are numerical zero / underflow",
            ha="center",
            va="center",
            transform=axis.transAxes,
            color=style.surface_spine_color,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "none",
                "edgecolor": style.surface_spine_color,
            },
        )
        axis.set_title(_compose_plot_title(payload.metadata.problem_name, "steady-state net rates"))
        axis.set_xticks([])
        axis.set_yticks([])
        try:
            return _save_figure_bundle(
                figure,
                output_dir=output_dir,
                stem=f"{stem}_net_rates",
                style=style,
                kind=FigureKind.STEADY_STATE_NET_RATES,
                description=(
                    "Steady-state net reaction rates; all values were below the numerical "
                    "display floor."
                ),
            )
        finally:
            _plt().close(figure)
    values = [
        0.0 if is_zero else value for value, is_zero in zip(values, numerical_zero, strict=True)
    ]
    display_scale = _resolve_display_scale(values)
    display_values = [value / display_scale for value in values]
    colors = [
        style.positive_rate_color if value >= 0.0 else style.negative_rate_color for value in values
    ]
    orientation = _resolve_bar_orientation(labels, style)
    figure, axis = _plt().subplots(figsize=style.steady_state_figsize, layout="constrained")
    if orientation == "horizontal":
        bars = axis.barh(
            labels,
            display_values,
            color=colors,
            edgecolor=style.surface_spine_color,
            linewidth=0.8,
        )
        axis.axvline(0.0, color=style.surface_spine_color, linewidth=0.9)
        axis.set_xlabel(_scaled_axis_label("Net rate", display_scale))
        axis.set_ylabel("Reaction")
        note = _set_signed_bar_limits(axis, display_values, orientation=orientation)
        grid_axis: Literal["x", "y"] = "x"
    else:
        bars = axis.bar(
            labels,
            display_values,
            color=colors,
            edgecolor=style.surface_spine_color,
            linewidth=0.8,
        )
        axis.axhline(0.0, color=style.surface_spine_color, linewidth=0.9)
        axis.set_xlabel("Reaction")
        axis.set_ylabel(_scaled_axis_label("Net rate", display_scale))
        note = _set_signed_bar_limits(axis, display_values, orientation=orientation)
        if len(labels) > 4 or max((len(str(lbl)) for lbl in labels), default=0) > 10:
            _plt().setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        grid_axis = "y"
    axis.set_title(_compose_plot_title(payload.metadata.problem_name, "steady-state net rates"))
    _emphasize_small_bars(axis, bars, display_values, orientation=orientation, colors=colors)
    if style.show_bar_values or _should_force_bar_value_labels(values, nonnegative=False):
        _annotate_bars(
            axis,
            bars,
            display_values,
            orientation=orientation,
            style=style,
            label_values=values,
        )
    if display_scale != 1.0:
        note = _join_axis_notes(note, f"Display values are scaled by {display_scale:.2e}.")
    _maybe_add_axis_note(axis, note, style=style)
    _style_quantitative_axis(axis, style=style, grid_axis=grid_axis)
    try:
        return _save_figure_bundle(
            figure,
            output_dir=output_dir,
            stem=f"{stem}_net_rates",
            style=style,
            kind=FigureKind.STEADY_STATE_NET_RATES,
            description="Steady-state net reaction-rate bar chart.",
        )
    finally:
        _plt().close(figure)


def _write_series_figure(
    *,
    x_values: tuple[float, ...] | tuple[int, ...],
    series: dict[str, tuple[float, ...]],
    x_label: str,
    y_label: str,
    title: str,
    output_dir: Path,
    stem: str,
    style: FigureStyleSpec,
    kind: FigureKind,
    description: str,
) -> tuple[OutputArtifactRef, ...]:
    if not series:
        return ()
    configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
    x_array = np.asarray(x_values, dtype=float)
    figure, axis = _plt().subplots(figsize=style.time_series_figsize, layout="constrained")
    normalized_y_label = y_label.strip().lower()
    bounded_fraction_axis = any(
        token in normalized_y_label for token in ("coverage", "fraction", "selectivity", "yield")
    )
    raw_series_arrays = [np.asarray(values, dtype=float) for values in series.values()]
    display_scale = (
        1.0 if bounded_fraction_axis else _resolve_display_scale(np.concatenate(raw_series_arrays))
    )
    series_arrays: list[np.ndarray] = []
    for label, raw_array in zip(series.keys(), raw_series_arrays, strict=True):
        y_array = raw_array if bounded_fraction_axis else raw_array / display_scale
        series_arrays.append(y_array)
        plot_kwargs = {
            "linewidth": style.line_width,
            "label": label,
        }
        if kind is FigureKind.LATTICE_TRAJECTORY_COVERAGES or x_array.size <= 24:
            plot_kwargs["marker"] = style.trajectory_marker
            plot_kwargs["markersize"] = style.trajectory_marker_size
        if style.series_mode == "step":
            axis.step(x_array, y_array, where="post", **cast(Any, plot_kwargs))
        else:
            axis.plot(x_array, y_array, **cast(Any, plot_kwargs))
        if style.fill_series_area:
            axis.fill_between(x_array, y_array, alpha=style.series_area_alpha)
    axis.set_xlabel(x_label)
    axis.set_ylabel(_scaled_axis_label(y_label, display_scale))
    axis.set_title(title)
    if bounded_fraction_axis:
        note = _set_series_coverage_limits(axis, series_arrays, style=style)
    else:
        note = _set_series_value_limits(axis, series_arrays)
        if display_scale != 1.0:
            note = _join_axis_notes(note, f"Display values are scaled by {display_scale:.2e}.")
    _style_quantitative_axis(axis, style=style, grid_axis="both")
    if style.time_series_y_scale != "linear":
        axis.set_yscale(style.time_series_y_scale)
    axis.margins(x=0.02)
    _maybe_add_axis_note(axis, note, style=style)
    if len(series) <= 3 and sum(len(str(name)) for name in series) <= 36:
        axis.legend(frameon=False, loc="best")
    else:
        axis.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            ncol=style.legend_columns,
        )
    try:
        return _save_figure_bundle(
            figure,
            output_dir=output_dir,
            stem=stem,
            style=style,
            kind=kind,
            description=description,
        )
    finally:
        _plt().close(figure)


def _series_dict_to_matrix(
    series: Mapping[str, tuple[float, ...]],
    species: tuple[str, ...],
) -> np.ndarray:
    return np.column_stack([np.asarray(series[sp], dtype=float) for sp in species])


def _write_reactor_transport_figures(
    *,
    payload: ReactorProfileResult,
    coordinate_label: str,
    output_dir: Path,
    stem: str,
    style: FigureStyleSpec,
) -> tuple[OutputArtifactRef, ...]:
    from types import SimpleNamespace

    from hetkin.plots.reactor import plot_reactor_mass_transfer_profile
    from hetkin.plots.style import nature_figsize, place_legend

    arts: tuple[OutputArtifactRef, ...] = ()
    if payload.bulk_pressures_bar and (
        payload.surface_pressures_bar
        or payload.carberry_numbers
        or payload.effectiveness_factors
        or payload.molar_flows
    ):
        gas_species = tuple(payload.bulk_pressures_bar.keys())
        adapter = SimpleNamespace(
            coordinate=payload.coordinate_values,
            gas_species=gas_species,
            bulk_pressures_bar=_series_dict_to_matrix(payload.bulk_pressures_bar, gas_species),
            surface_pressures_bar=(
                _series_dict_to_matrix(payload.surface_pressures_bar, gas_species)
                if payload.surface_pressures_bar
                else None
            ),
            carberry_numbers=(
                _series_dict_to_matrix(payload.carberry_numbers, gas_species)
                if payload.carberry_numbers
                else None
            ),
            effectiveness_factors=(
                _series_dict_to_matrix(payload.effectiveness_factors, gas_species)
                if payload.effectiveness_factors
                else None
            ),
            molar_flows=(
                _series_dict_to_matrix(payload.molar_flows, gas_species)
                if payload.molar_flows
                else None
            ),
        )
        configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
        fig = plot_reactor_mass_transfer_profile(adapter)
        try:
            arts += _save_figure_bundle(
                fig,
                output_dir=output_dir,
                stem=f"{stem}_reactor_mass_transfer_profile",
                style=style,
                kind=FigureKind.REACTOR_MASS_TRANSFER_PROFILE,
                description="Coupled bulk vs interfacial pressures and transport resistance.",
            )
        finally:
            _plt().close(fig)

    if payload.washcoat_radius_m is not None and payload.washcoat_radial_pressures_bar:
        configure_matplotlib(font_size=style.font_size, dpi=style.dpi, theme=style.theme)
        radii = np.asarray(payload.washcoat_radius_m, dtype=float)
        r_norm = radii / max(float(np.max(radii)), 1.0e-12)
        has_eta = bool(payload.effectiveness_factors)
        ncols = 2 if has_eta else 1
        fig, axes = _plt().subplots(
            1,
            ncols,
            figsize=nature_figsize(ncols, aspect=0.45 if has_eta else 0.72),
            layout="constrained",
        )
        ax_rad = axes[0] if has_eta else axes
        for sp, vals in payload.washcoat_radial_pressures_bar.items():
            p_arr = np.asarray(vals, dtype=float)
            p_ext = max(float(p_arr[-1]), 1.0e-12)
            label = (
                f"{sp} ($\\eta$={payload.effectiveness_factors[sp][-1]:.2f})"
                if sp in payload.effectiveness_factors
                else sp
            )
            ax_rad.plot(r_norm, p_arr / p_ext, linewidth=style.line_width, label=label)
        ax_rad.set_xlabel("Normalized radial coordinate $r / R$")
        ax_rad.set_ylabel("Dimensionless pressure $p(r) / p(R)$")
        ax_rad.set_title(
            _compose_plot_title(payload.metadata.problem_name, "washcoat reaction-diffusion")
        )
        _style_quantitative_axis(ax_rad, style=style, grid_axis="both")
        place_legend(ax_rad)

        if has_eta:
            ax_eta = axes[1]
            for sp, vals in payload.effectiveness_factors.items():
                ax_eta.plot(
                    payload.coordinate_values,
                    np.asarray(vals, dtype=float),
                    linewidth=style.line_width,
                    label=sp,
                )
            ax_eta.set_xlabel(coordinate_label)
            ax_eta.set_ylabel(r"Effectiveness factor $\eta$")
            ax_eta.set_title("Intra-particle effectiveness along bed")
            _style_quantitative_axis(ax_eta, style=style, grid_axis="both")
            place_legend(ax_eta)
        try:
            arts += _save_figure_bundle(
                fig,
                output_dir=output_dir,
                stem=f"{stem}_washcoat_effectiveness",
                style=style,
                kind=FigureKind.WASHCOAT_EFFECTIVENESS,
                description="Outlet porous washcoat radial depletion and axial effectiveness.",
            )
        finally:
            _plt().close(fig)
    return arts


__all__ = [
    "CanonicalFigurePayload",
    "FIGURE_PALETTES",
    "FigurePaletteSpec",
    "FigureStyleSpec",
    "get_figure_palette",
    "write_descriptor_surface_figures",
    "write_canonical_figures",
    "write_ellipse_overlay_figure",
    "write_execution_figures",
    "write_surface_figures",
    "write_surface_matrix_figures",
    "write_surface_panel_figures",
]
