#!/usr/bin/env python3
"""Artifact helpers for optional HetKin ML workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any


def write_json_artifact(payload: dict[str, Any], path: str | Path) -> Path:
    """Write one deterministic JSON artifact."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def write_dataset_summary_figures(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    target_names: Sequence[str],
    feature_names: Sequence[str],
    split_payload: Mapping[str, object] | None = None,
) -> dict[str, Path]:
    """Write small dataset-summary figures and return their paths.

    The figures are intentionally descriptive artifacts for data QA. They do not
    make catalyst-ranking or physical-parity claims.
    """

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["target_histogram"] = _write_target_histogram(rows, output, target_names=target_names)
    paths["feature_ranges"] = _write_feature_ranges(rows, output, feature_names=feature_names)
    paths["split_distribution"] = _write_split_distribution(
        rows,
        output,
        split_payload=split_payload or {},
    )
    paths["reference_status"] = _write_reference_status_table(rows, output)
    return paths


def _write_target_histogram(
    rows: Sequence[Mapping[str, Any]],
    output: Path,
    *,
    target_names: Sequence[str],
) -> Path:
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure, place_legend

    theme = configure_matplotlib(dpi=300)
    path = output / "target_histogram.png"
    values_by_target: list[tuple[str, list[float]]] = []
    for target_name in target_names[:6]:
        values = [
            float(targets[target_name])
            for row in rows
            if isinstance((targets := row.get("targets")), Mapping)
            and isinstance(targets.get(target_name), (int, float))
            and not isinstance(targets.get(target_name), bool)
        ]
        if values:
            values_by_target.append((str(target_name), values))

    figure, axis = plt.subplots(figsize=(5.6, 3.8), layout="constrained")
    if values_by_target:
        for idx, (target_name, values) in enumerate(values_by_target):
            color = theme.categorical_colors[idx % len(theme.categorical_colors)]
            axis.hist(
                values,
                bins=min(10, max(1, len(values))),
                alpha=0.65,
                color=color,
                edgecolor=theme.spine_color,
                linewidth=0.5,
                label=target_name,
            )
        place_legend(axis)
        axis.set_ylabel("Row count")
    else:
        axis.text(0.5, 0.5, "no scalar targets", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title("HetKin ML target distribution")
    axis.set_xlabel("Target value")
    finalize_figure(figure)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    return path


def _write_feature_ranges(
    rows: Sequence[Mapping[str, Any]],
    output: Path,
    *,
    feature_names: Sequence[str],
) -> Path:
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure

    theme = configure_matplotlib(dpi=300)
    path = output / "feature_ranges.png"
    ranges: list[tuple[str, float, float]] = []
    for feature_name in feature_names:
        values = [
            float(features[feature_name])
            for row in rows
            if isinstance((features := row.get("features")), Mapping)
            and isinstance(features.get(feature_name), (int, float))
            and not isinstance(features.get(feature_name), bool)
        ]
        if values:
            ranges.append((str(feature_name), min(values), max(values)))
    ranges = ranges[:12]

    figure, axis = plt.subplots(
        figsize=(5.6, max(2.8, 0.34 * len(ranges) + 1.4)),
        layout="constrained",
    )
    if ranges:
        labels = [item[0] for item in ranges]
        lows = [item[1] for item in ranges]
        widths = [item[2] - item[1] for item in ranges]
        y_positions = list(range(len(ranges)))
        axis.barh(
            y_positions,
            widths,
            left=lows,
            color=theme.positive_color,
            edgecolor=theme.spine_color,
            linewidth=0.55,
        )
        axis.set_yticks(y_positions, labels)
        axis.set_xlabel("Feature range")
    else:
        axis.text(0.5, 0.5, "no scalar features", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title("HetKin ML feature ranges")
    finalize_figure(figure)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    return path


def _write_split_distribution(
    rows: Sequence[Mapping[str, Any]],
    output: Path,
    *,
    split_payload: Mapping[str, object],
) -> Path:
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure

    theme = configure_matplotlib(dpi=300)
    path = output / "split_distribution.png"
    counts = {
        name: len(values)
        for name in ("train", "val", "test")
        if isinstance((values := split_payload.get(name)), list)
    }
    if not counts:
        counts = {"unsplit": len(rows)}

    figure, axis = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
    bar_colors = [
        theme.categorical_colors[idx % len(theme.categorical_colors)] for idx in range(len(counts))
    ]
    axis.bar(
        list(counts),
        [counts[name] for name in counts],
        color=bar_colors,
        edgecolor=theme.spine_color,
        linewidth=0.55,
    )
    axis.set_ylabel("Case count")
    axis.set_title("HetKin ML split distribution")
    finalize_figure(figure)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    return path


def _write_reference_status_table(rows: Sequence[Mapping[str, Any]], output: Path) -> Path:
    import matplotlib.pyplot as plt

    from hetkin.plots.style import configure_matplotlib, finalize_figure

    theme = configure_matplotlib(dpi=300)
    path = output / "reference_status.png"
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("reference_status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    if not counts:
        counts = {"empty": 0}

    figure, axis = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    labels = list(sorted(counts))
    axis.bar(
        labels,
        [counts[label] for label in labels],
        color=(
            theme.categorical_colors[1]
            if len(theme.categorical_colors) > 1
            else theme.positive_color
        ),
        edgecolor=theme.spine_color,
        linewidth=0.55,
    )
    axis.set_ylabel("Row count")
    axis.set_title("HetKin ML reference-status table")
    axis.tick_params(axis="x", rotation=25)
    finalize_figure(figure)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    return path


__all__ = ["write_dataset_summary_figures", "write_json_artifact"]
