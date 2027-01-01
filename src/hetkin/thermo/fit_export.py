#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: JANAF-to-Shomate fitting and thermo override JSON export helpers.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .registry import ThermoRecord

_DEFAULT_REFERENCE_TEMPERATURE_K = 298.15
_DEFAULT_MIN_TEMPERATURE_K = 298.15


@dataclass(frozen=True, slots=True)
class ShomateFitThresholds:
    """Absolute error thresholds used to accept or reject one fit."""

    max_abs_cp_error_j_per_mol_k: float = 1.0
    max_abs_s_error_j_per_mol_k: float = 1.0
    max_abs_h_error_kj_per_mol: float = 0.25

    def __post_init__(self) -> None:
        for name, value in (
            ("max_abs_cp_error_j_per_mol_k", self.max_abs_cp_error_j_per_mol_k),
            ("max_abs_s_error_j_per_mol_k", self.max_abs_s_error_j_per_mol_k),
            ("max_abs_h_error_kj_per_mol", self.max_abs_h_error_kj_per_mol),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0")


@dataclass(frozen=True, slots=True)
class ShomateFitMetrics:
    """Error summary for one fitted Shomate segment."""

    rms_cp_error_j_per_mol_k: float
    max_abs_cp_error_j_per_mol_k: float
    rms_s_error_j_per_mol_k: float
    max_abs_s_error_j_per_mol_k: float
    rms_h_error_kj_per_mol: float
    max_abs_h_error_kj_per_mol: float
    weighted_rms_error: float

    def max_threshold_ratio(self, thresholds: ShomateFitThresholds) -> float:
        return max(
            self.max_abs_cp_error_j_per_mol_k / thresholds.max_abs_cp_error_j_per_mol_k,
            self.max_abs_s_error_j_per_mol_k / thresholds.max_abs_s_error_j_per_mol_k,
            self.max_abs_h_error_kj_per_mol / thresholds.max_abs_h_error_kj_per_mol,
        )

    def passes(self, thresholds: ShomateFitThresholds) -> bool:
        return (
            self.max_abs_cp_error_j_per_mol_k <= thresholds.max_abs_cp_error_j_per_mol_k
            and self.max_abs_s_error_j_per_mol_k <= thresholds.max_abs_s_error_j_per_mol_k
            and self.max_abs_h_error_kj_per_mol <= thresholds.max_abs_h_error_kj_per_mol
        )


@dataclass(frozen=True, slots=True)
class ShomateFitSegmentReport:
    """Structured report for one contiguous JANAF fit segment."""

    temperature_min_k: float
    temperature_max_k: float
    point_count: int
    shomate_range: dict[str, float]
    metrics: ShomateFitMetrics
    passed_thresholds: bool


@dataclass(frozen=True, slots=True)
class ThermoOverrideFitReport:
    """Result of fitting one unified `ThermoRecord` into override-ready Shomate ranges."""

    species: str
    success: bool
    thresholds: ShomateFitThresholds
    segment_reports: tuple[ShomateFitSegmentReport, ...]
    override_record: ThermoRecord | None
    failure_reason: str | None = None
    attempted_candidate_count: int = 0
    fit_min_temperature_k: float = _DEFAULT_MIN_TEMPERATURE_K
    reference_temperature_k: float = _DEFAULT_REFERENCE_TEMPERATURE_K

    def to_override_payload(self) -> dict[str, object]:
        if self.override_record is None:
            raise ValueError("fit report does not contain a successful override record")
        return build_thermo_override_payload([self.override_record])


@dataclass(frozen=True, slots=True)
class _PreparedJanafData:
    temperatures_k: np.ndarray
    cp_j_per_mol_k: np.ndarray
    s_j_per_mol_k: np.ndarray
    h_minus_h_ref_kj_per_mol: np.ndarray
    reference_enthalpy_kj_per_mol: float


def fit_thermo_record_to_shomate_override(
    record: ThermoRecord,
    *,
    thresholds: ShomateFitThresholds | None = None,
    max_segments: int = 3,
    min_rows_per_segment: int = 4,
    min_temperature_span_k: float = 300.0,
    fit_min_temperature_k: float = _DEFAULT_MIN_TEMPERATURE_K,
    reference_temperature_k: float = _DEFAULT_REFERENCE_TEMPERATURE_K,
) -> ThermoOverrideFitReport:
    """Fit JANAF tabulated thermo into one or more Shomate ranges for override export."""

    active_thresholds = thresholds or ShomateFitThresholds()
    if max_segments < 1:
        raise ValueError("max_segments must be >= 1")
    if min_rows_per_segment < 3:
        raise ValueError("min_rows_per_segment must be >= 3")
    if min_temperature_span_k <= 0.0:
        raise ValueError("min_temperature_span_k must be > 0")

    prepared, invalid_reason = _prepare_janaf_data(
        record,
        fit_min_temperature_k=fit_min_temperature_k,
        reference_temperature_k=reference_temperature_k,
    )
    if prepared is None:
        return ThermoOverrideFitReport(
            species=record.species,
            success=False,
            thresholds=active_thresholds,
            segment_reports=(),
            override_record=None,
            failure_reason=invalid_reason,
            attempted_candidate_count=0,
            fit_min_temperature_k=fit_min_temperature_k,
            reference_temperature_k=reference_temperature_k,
        )

    attempts: list[tuple[ShomateFitSegmentReport, ...]] = []
    for segment_count in range(1, max_segments + 1):
        successful_candidates: list[tuple[ShomateFitSegmentReport, ...]] = []
        for boundaries in _generate_segment_boundaries(
            temperatures_k=prepared.temperatures_k,
            segment_count=segment_count,
            min_rows_per_segment=min_rows_per_segment,
            min_temperature_span_k=min_temperature_span_k,
        ):
            reports = tuple(
                _fit_segment(
                    prepared=prepared,
                    start_index=start_index,
                    end_index=end_index,
                    thresholds=active_thresholds,
                )
                for start_index, end_index in boundaries
            )
            attempts.append(reports)
            if all(report.passed_thresholds for report in reports):
                successful_candidates.append(reports)
        if successful_candidates:
            best_success = min(successful_candidates, key=_candidate_score)
            override_record = _build_override_record(
                record=record,
                segment_reports=best_success,
                reference_temperature_k=reference_temperature_k,
            )
            return ThermoOverrideFitReport(
                species=record.species,
                success=True,
                thresholds=active_thresholds,
                segment_reports=best_success,
                override_record=override_record,
                attempted_candidate_count=len(attempts),
                fit_min_temperature_k=fit_min_temperature_k,
                reference_temperature_k=reference_temperature_k,
            )

    if attempts:
        best_attempt = min(
            attempts, key=lambda candidate: _candidate_failure_score(candidate, active_thresholds)
        )
        failure_reason = _format_failure_reason(best_attempt, active_thresholds)
    else:
        best_attempt = ()
        failure_reason = "no feasible JANAF segmentation met the minimum row-count and temperature-span constraints"

    return ThermoOverrideFitReport(
        species=record.species,
        success=False,
        thresholds=active_thresholds,
        segment_reports=tuple(best_attempt),
        override_record=None,
        failure_reason=failure_reason,
        attempted_candidate_count=len(attempts),
        fit_min_temperature_k=fit_min_temperature_k,
        reference_temperature_k=reference_temperature_k,
    )


def build_thermo_override_payload(records: Iterable[ThermoRecord]) -> dict[str, object]:
    """Build the existing thermo override JSON shape from fitted override records."""

    serialized_records: list[dict[str, object]] = []
    for record in records:
        if not record.has_shomate():
            raise ValueError(f"species {record.species!r} does not contain Shomate ranges")
        serialized_records.append(record.to_dict())
    return {"records": serialized_records}


def write_thermo_override_json(
    records: Iterable[ThermoRecord],
    output_file: str | Path,
) -> Path:
    """Write override-ready thermo records to JSON using the existing loader shape."""

    path = Path(output_file)
    payload = build_thermo_override_payload(records)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _prepare_janaf_data(
    record: ThermoRecord,
    *,
    fit_min_temperature_k: float,
    reference_temperature_k: float,
) -> tuple[_PreparedJanafData | None, str | None]:
    if record.phase is not None and record.phase.strip().casefold() != "gas":
        return None, f"species {record.species!r} is not a gas-phase thermo record"
    if not record.janaf_rows:
        return None, f"species {record.species!r} has no JANAF rows to fit"

    valid_rows: list[dict[str, float]] = []
    rows_for_reference: list[dict[str, float]] = []
    for row in record.janaf_rows:
        temperature_k = _float_or_none(row.get("temperature_k"))
        if temperature_k is None or temperature_k <= 0.0:
            continue
        delta_f_h = _float_or_none(row.get("delta_f_H"))
        if delta_f_h is not None:
            rows_for_reference.append(
                {
                    "temperature_k": temperature_k,
                    "delta_f_H": delta_f_h,
                }
            )
        if temperature_k + 1.0e-9 < fit_min_temperature_k:
            continue
        cp = _float_or_none(row.get("Cp"))
        entropy = _float_or_none(row.get("S"))
        enthalpy = _float_or_none(row.get("Hminus_H_Tr"))
        if cp is None or entropy is None or enthalpy is None:
            continue
        valid_rows.append(
            {
                "temperature_k": temperature_k,
                "Cp": cp,
                "S": entropy,
                "Hminus_H_Tr": enthalpy,
            }
        )

    valid_rows.sort(key=lambda row: row["temperature_k"])
    rows_for_reference.sort(key=lambda row: row["temperature_k"])

    if len(valid_rows) < 3:
        return None, (
            f"species {record.species!r} has fewer than 3 JANAF rows above {fit_min_temperature_k:.2f} K"
        )

    reference_enthalpy = _interpolate_reference_delta_f_h(
        rows=rows_for_reference,
        reference_temperature_k=reference_temperature_k,
    )
    if reference_enthalpy is None:
        return None, (
            f"species {record.species!r} is missing delta_f_H near {reference_temperature_k:.2f} K"
        )

    return (
        _PreparedJanafData(
            temperatures_k=np.asarray([row["temperature_k"] for row in valid_rows], dtype=float),
            cp_j_per_mol_k=np.asarray([row["Cp"] for row in valid_rows], dtype=float),
            s_j_per_mol_k=np.asarray([row["S"] for row in valid_rows], dtype=float),
            h_minus_h_ref_kj_per_mol=np.asarray(
                [row["Hminus_H_Tr"] for row in valid_rows],
                dtype=float,
            ),
            reference_enthalpy_kj_per_mol=float(reference_enthalpy),
        ),
        None,
    )


def _generate_segment_boundaries(
    *,
    temperatures_k: np.ndarray,
    segment_count: int,
    min_rows_per_segment: int,
    min_temperature_span_k: float,
) -> list[tuple[tuple[int, int], ...]]:
    row_count = int(temperatures_k.shape[0])
    boundaries: list[tuple[tuple[int, int], ...]]
    if segment_count == 1:
        boundaries = [((0, row_count - 1),)]
    else:
        boundaries = []
        for breakpoints in combinations(range(1, row_count), segment_count - 1):
            starts = (0, *breakpoints)
            ends = tuple(index - 1 for index in breakpoints) + (row_count - 1,)
            candidate = tuple((start, end) for start, end in zip(starts, ends, strict=True))
            if all((end - start + 1) >= min_rows_per_segment for start, end in candidate) and all(
                temperatures_k[end] - temperatures_k[start] >= min_temperature_span_k
                for start, end in candidate
            ):
                boundaries.append(candidate)
    return boundaries


def _fit_segment(
    *,
    prepared: _PreparedJanafData,
    start_index: int,
    end_index: int,
    thresholds: ShomateFitThresholds,
) -> ShomateFitSegmentReport:
    temperatures_k = prepared.temperatures_k[start_index : end_index + 1]
    cp_values = prepared.cp_j_per_mol_k[start_index : end_index + 1]
    s_values = prepared.s_j_per_mol_k[start_index : end_index + 1]
    h_values = prepared.h_minus_h_ref_kj_per_mol[start_index : end_index + 1]

    reduced_temperatures = temperatures_k / 1000.0
    cp_matrix = np.column_stack(
        (
            np.ones_like(reduced_temperatures),
            reduced_temperatures,
            reduced_temperatures**2,
            reduced_temperatures**3,
            1.0 / (reduced_temperatures**2),
            np.zeros_like(reduced_temperatures),
            np.zeros_like(reduced_temperatures),
        )
    )
    entropy_matrix = np.column_stack(
        (
            np.log(reduced_temperatures),
            reduced_temperatures,
            reduced_temperatures**2 / 2.0,
            reduced_temperatures**3 / 3.0,
            -1.0 / (2.0 * reduced_temperatures**2),
            np.zeros_like(reduced_temperatures),
            np.ones_like(reduced_temperatures),
        )
    )
    enthalpy_matrix = np.column_stack(
        (
            reduced_temperatures,
            reduced_temperatures**2 / 2.0,
            reduced_temperatures**3 / 3.0,
            reduced_temperatures**4 / 4.0,
            -1.0 / reduced_temperatures,
            np.ones_like(reduced_temperatures),
            np.zeros_like(reduced_temperatures),
        )
    )
    design_matrix = np.vstack((cp_matrix, entropy_matrix, enthalpy_matrix))
    observations = np.concatenate((cp_values, s_values, h_values))
    weights = np.concatenate(
        (
            np.full(cp_values.shape, 1.0 / thresholds.max_abs_cp_error_j_per_mol_k),
            np.full(s_values.shape, 1.0 / thresholds.max_abs_s_error_j_per_mol_k),
            np.full(h_values.shape, 1.0 / thresholds.max_abs_h_error_kj_per_mol),
        )
    )
    weighted_design = design_matrix * weights[:, None]
    weighted_observations = observations * weights
    coefficients, _, _, _ = np.linalg.lstsq(weighted_design, weighted_observations, rcond=None)

    cp_fit = _shomate_cp(reduced_temperatures, coefficients)
    s_fit = _shomate_s(reduced_temperatures, coefficients)
    h_fit = _shomate_h_minus_h_ref(reduced_temperatures, coefficients)
    cp_errors = cp_fit - cp_values
    s_errors = s_fit - s_values
    h_errors = h_fit - h_values
    weighted_rms = float(
        np.sqrt(
            np.mean(
                np.concatenate(
                    (
                        (cp_errors / thresholds.max_abs_cp_error_j_per_mol_k) ** 2,
                        (s_errors / thresholds.max_abs_s_error_j_per_mol_k) ** 2,
                        (h_errors / thresholds.max_abs_h_error_kj_per_mol) ** 2,
                    )
                )
            )
        )
    )
    metrics = ShomateFitMetrics(
        rms_cp_error_j_per_mol_k=float(np.sqrt(np.mean(cp_errors**2))),
        max_abs_cp_error_j_per_mol_k=float(np.max(np.abs(cp_errors))),
        rms_s_error_j_per_mol_k=float(np.sqrt(np.mean(s_errors**2))),
        max_abs_s_error_j_per_mol_k=float(np.max(np.abs(s_errors))),
        rms_h_error_kj_per_mol=float(np.sqrt(np.mean(h_errors**2))),
        max_abs_h_error_kj_per_mol=float(np.max(np.abs(h_errors))),
        weighted_rms_error=weighted_rms,
    )

    q_coefficient = float(coefficients[5])
    h_coefficient = float(prepared.reference_enthalpy_kj_per_mol)
    shomate_range = {
        "T_min": float(temperatures_k[0]),
        "T_max": float(temperatures_k[-1]),
        "A": float(coefficients[0]),
        "B": float(coefficients[1]),
        "C": float(coefficients[2]),
        "D": float(coefficients[3]),
        "E": float(coefficients[4]),
        "F": q_coefficient + h_coefficient,
        "G": float(coefficients[6]),
        "H": h_coefficient,
    }
    return ShomateFitSegmentReport(
        temperature_min_k=float(temperatures_k[0]),
        temperature_max_k=float(temperatures_k[-1]),
        point_count=int(temperatures_k.shape[0]),
        shomate_range=shomate_range,
        metrics=metrics,
        passed_thresholds=metrics.passes(thresholds),
    )


def _candidate_score(candidate: tuple[ShomateFitSegmentReport, ...]) -> tuple[float, float]:
    return (
        sum(report.metrics.weighted_rms_error for report in candidate),
        max(report.metrics.max_abs_h_error_kj_per_mol for report in candidate),
    )


def _candidate_failure_score(
    candidate: tuple[ShomateFitSegmentReport, ...],
    thresholds: ShomateFitThresholds,
) -> tuple[float, float, int]:
    return (
        max(report.metrics.max_threshold_ratio(thresholds) for report in candidate),
        sum(report.metrics.weighted_rms_error for report in candidate),
        len(candidate),
    )


def _format_failure_reason(
    candidate: tuple[ShomateFitSegmentReport, ...],
    thresholds: ShomateFitThresholds,
) -> str:
    max_cp = max(report.metrics.max_abs_cp_error_j_per_mol_k for report in candidate)
    max_s = max(report.metrics.max_abs_s_error_j_per_mol_k for report in candidate)
    max_h = max(report.metrics.max_abs_h_error_kj_per_mol for report in candidate)
    return (
        "best JANAF-to-Shomate fit exceeded thresholds: "
        f"Cp {max_cp:.4f}/{thresholds.max_abs_cp_error_j_per_mol_k:.4f} J/mol/K, "
        f"S {max_s:.4f}/{thresholds.max_abs_s_error_j_per_mol_k:.4f} J/mol/K, "
        f"H {max_h:.4f}/{thresholds.max_abs_h_error_kj_per_mol:.4f} kJ/mol"
    )


def _build_override_record(
    *,
    record: ThermoRecord,
    segment_reports: tuple[ShomateFitSegmentReport, ...],
    reference_temperature_k: float,
) -> ThermoRecord:
    source = dict(record.source or {})
    source["derived_via"] = "janaf_to_shomate_fit"
    source["fit_reference_temperature_k"] = float(reference_temperature_k)
    source["fit_segment_count"] = len(segment_reports)
    return ThermoRecord(
        species=record.species,
        formula=record.formula,
        display_name=record.display_name,
        phase=record.phase,
        common_formula=record.common_formula,
        aliases=record.aliases,
        state=record.state,
        shomate_ranges=tuple(
            dict(report.shomate_range)
            for report in sorted(segment_reports, key=lambda report: report.temperature_min_k)
        ),
        source=source or None,
        metadata=None,
    )


def _interpolate_reference_delta_f_h(
    *,
    rows: list[dict[str, float]],
    reference_temperature_k: float,
) -> float | None:
    for row in rows:
        if abs(row["temperature_k"] - reference_temperature_k) <= 1.0e-6:
            return float(row["delta_f_H"])
    for lower, upper in zip(rows, rows[1:], strict=False):
        if lower["temperature_k"] <= reference_temperature_k <= upper["temperature_k"]:
            span = upper["temperature_k"] - lower["temperature_k"]
            if span <= 0.0:
                return float(lower["delta_f_H"])
            fraction = (reference_temperature_k - lower["temperature_k"]) / span
            return float(lower["delta_f_H"] + fraction * (upper["delta_f_H"] - lower["delta_f_H"]))
    if rows:
        nearest = min(rows, key=lambda row: abs(row["temperature_k"] - reference_temperature_k))
        if abs(nearest["temperature_k"] - reference_temperature_k) <= 5.0:
            return float(nearest["delta_f_H"])
    return None


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        return value
    if isinstance(value, int):
        return value + 0.0
    if not isinstance(value, str):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _shomate_cp(reduced_temperatures: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    result = (
        coefficients[0]
        + coefficients[1] * reduced_temperatures
        + coefficients[2] * reduced_temperatures**2
        + coefficients[3] * reduced_temperatures**3
        + coefficients[4] / (reduced_temperatures**2)
    )
    return np.asarray(result, dtype=float)


def _shomate_s(reduced_temperatures: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    result = (
        coefficients[0] * np.log(reduced_temperatures)
        + coefficients[1] * reduced_temperatures
        + coefficients[2] * reduced_temperatures**2 / 2.0
        + coefficients[3] * reduced_temperatures**3 / 3.0
        - coefficients[4] / (2.0 * reduced_temperatures**2)
        + coefficients[6]
    )
    return np.asarray(result, dtype=float)


def _shomate_h_minus_h_ref(
    reduced_temperatures: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    result = (
        coefficients[0] * reduced_temperatures
        + coefficients[1] * reduced_temperatures**2 / 2.0
        + coefficients[2] * reduced_temperatures**3 / 3.0
        + coefficients[3] * reduced_temperatures**4 / 4.0
        - coefficients[4] / reduced_temperatures
        + coefficients[5]
    )
    return np.asarray(result, dtype=float)


__all__ = [
    "ShomateFitMetrics",
    "ShomateFitSegmentReport",
    "ShomateFitThresholds",
    "ThermoOverrideFitReport",
    "build_thermo_override_payload",
    "fit_thermo_record_to_shomate_override",
    "write_thermo_override_json",
]
