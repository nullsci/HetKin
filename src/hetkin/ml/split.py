#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Deterministic split helpers for HetKin ML datasets.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Any

SUPPORTED_SPLIT_STRATEGIES = (
    "random",
    "leave-surface-out",
    "leave-mechanism-out",
    "leave-temperature-range-out",
    "leave-descriptor-region-out",
    "time-split",
)


def split_case_ids(
    records: Sequence[Mapping[str, object]],
    *,
    strategy: str = "random",
    seed: int = 0,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    holdout_value: str | None = None,
) -> dict[str, Any]:
    """Split dataset case ids and attach deterministic split warnings."""

    if strategy not in SUPPORTED_SPLIT_STRATEGIES:
        supported = ", ".join(SUPPORTED_SPLIT_STRATEGIES)
        raise ValueError(f"unsupported split strategy {strategy!r}; expected one of: {supported}")
    if not records:
        return {
            "train": [],
            "val": [],
            "test": [],
            "strategy": strategy,
            "seed": seed,
            "warnings": ["dataset has no rows"],
            "leakage_checks": _empty_leakage_checks(strategy),
        }
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("val_fraction and test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")

    if strategy == "random":
        payload = _random_split(
            records, seed=seed, val_fraction=val_fraction, test_fraction=test_fraction
        )
    elif strategy == "leave-temperature-range-out":
        payload = _leave_temperature_range_out(records)
    elif strategy == "time-split":
        payload = _time_split(records, val_fraction=val_fraction, test_fraction=test_fraction)
    else:
        payload = _metadata_holdout_split(records, strategy=strategy, holdout_value=holdout_value)

    payload["strategy"] = strategy
    payload["seed"] = seed
    payload["val_fraction"] = float(val_fraction)
    payload["test_fraction"] = float(test_fraction)
    if holdout_value is not None:
        payload["holdout_value"] = holdout_value
    payload["split_counts"] = {
        name: len(payload.get(name, [])) for name in ("train", "val", "test")
    }
    payload["leakage_checks"] = check_split_leakage(records, payload, strategy=strategy)
    if payload.get("fallback_strategy") == "random" and strategy != "random":
        payload["leakage_checks"]["ranking_claim_allowed"] = False
    payload["warnings"] = split_warnings(records, payload, strategy=strategy)
    return payload


def check_split_leakage(
    records: Sequence[Mapping[str, object]],
    split_payload: Mapping[str, object],
    *,
    strategy: str,
) -> dict[str, Any]:
    """Return metadata-overlap diagnostics for one split."""

    record_by_case_id = _records_by_case_id(records)
    checks: dict[str, Any] = {
        "strategy": strategy,
        "case_overlap": _case_overlap(split_payload),
        "metadata_overlap": {},
        "ranking_claim_allowed": strategy != "random",
    }
    split_ids: dict[str, list[str]] = {}
    for name in ("train", "val", "test"):
        raw_ids = split_payload.get(name)
        if isinstance(raw_ids, list):
            split_ids[name] = [str(case_id) for case_id in raw_ids]
    for field_name in (
        "surface_id",
        "mechanism_id",
        "descriptor_region",
        "temperature_range",
    ):
        values_by_split: dict[str, set[str]] = {}
        for split_name, case_ids in split_ids.items():
            values = {
                _metadata_value(record_by_case_id.get(case_id, {}), field_name)
                for case_id in case_ids
            }
            values_by_split[split_name] = {value for value in values if value is not None}
        train_values = values_by_split.get("train", set())
        test_values = values_by_split.get("test", set())
        val_values = values_by_split.get("val", set())
        checks["metadata_overlap"][field_name] = {
            "train_count": len(train_values),
            "val_count": len(val_values),
            "test_count": len(test_values),
            "train_test_overlap": sorted(train_values & test_values),
            "train_val_overlap": sorted(train_values & val_values),
        }
    return checks


def split_warnings(
    records: Sequence[Mapping[str, object]],
    split_payload: Mapping[str, object],
    *,
    strategy: str,
) -> list[str]:
    """Return scientific-claim and split-integrity warnings."""

    warnings: list[str] = []
    checks = split_payload.get("leakage_checks")
    if not isinstance(checks, Mapping):
        checks = check_split_leakage(records, split_payload, strategy=strategy)
    case_overlap = checks.get("case_overlap")
    if isinstance(case_overlap, list) and case_overlap:
        warnings.append(f"case ids appear in multiple splits: {', '.join(case_overlap)}")

    if strategy == "random":
        warnings.append(
            "random split is an interpolation sanity check; do not use it for catalyst-ranking "
            "or extrapolation claims"
        )
        metadata_overlap = checks.get("metadata_overlap")
        if isinstance(metadata_overlap, Mapping):
            for field_name in ("surface_id", "mechanism_id", "descriptor_region"):
                payload = metadata_overlap.get(field_name)
                if not isinstance(payload, Mapping):
                    continue
                overlap = payload.get("train_test_overlap")
                if isinstance(overlap, list) and overlap:
                    warnings.append(
                        f"random split shares {field_name} values between train and test: "
                        + ", ".join(str(value) for value in overlap)
                    )
    else:
        split_counts = split_payload.get("split_counts")
        raw_test_count = split_counts.get("test", 0) if isinstance(split_counts, Mapping) else 0
        test_count = raw_test_count if isinstance(raw_test_count, int) else 0
        if test_count == 0:
            warnings.append(f"{strategy} produced an empty test split")
        if split_payload.get("fallback_strategy") == "random":
            warnings.append(
                f"{strategy} fell back to a random split; treat it as interpolation-only "
                "and do not use it for catalyst-ranking or extrapolation claims"
            )
        strategy_notes = split_payload.get("strategy_note")
        if isinstance(strategy_notes, list):
            for note in strategy_notes:
                warnings.append(str(note))
    return _dedupe_preserve_order(warnings)


def _random_split(
    records: Sequence[Mapping[str, object]],
    *,
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, Any]:
    ordered = sorted(_case_id(record, index) for index, record in enumerate(records))
    ranked = sorted(ordered, key=lambda case_id: _stable_unit_interval(f"{seed}:{case_id}"))
    total = len(ranked)
    test_count = int(round(total * test_fraction))
    val_count = int(round(total * val_fraction))
    if total >= 3:
        if test_fraction > 0:
            test_count = max(1, test_count)
        if val_fraction > 0:
            val_count = max(1, val_count)
    if test_count + val_count >= total and total >= 2:
        overflow = test_count + val_count - total + 1
        val_count = max(0, val_count - overflow)
    test_ids = ranked[:test_count]
    val_ids = ranked[test_count : test_count + val_count]
    train_ids = ranked[test_count + val_count :]
    if total >= 3 and not train_ids:
        train_ids = val_ids[-1:]
        val_ids = val_ids[:-1]
    return {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)}


def _metadata_holdout_split(
    records: Sequence[Mapping[str, object]],
    *,
    strategy: str,
    holdout_value: str | None,
) -> dict[str, Any]:
    field_by_strategy = {
        "leave-surface-out": "surface_id",
        "leave-mechanism-out": "mechanism_id",
        "leave-descriptor-region-out": "descriptor_region",
    }
    field_name = field_by_strategy[strategy]
    values = [
        str(value)
        for record in records
        if (value := _metadata_value(record, field_name)) is not None and str(value).strip()
    ]
    if not values:
        fallback = _random_split(records, seed=0, val_fraction=0.2, test_fraction=0.2)
        fallback["strategy_note"] = [
            f"{strategy} requested but no {field_name!r} metadata was present; used random split"
        ]
        fallback["fallback_strategy"] = "random"
        fallback["holdout_field"] = field_name
        return fallback
    counts = Counter(values)
    selected_value = holdout_value if holdout_value is not None else _select_holdout_value(counts)
    train_ids: list[str] = []
    test_ids: list[str] = []
    for index, record in enumerate(records):
        case_id = _case_id(record, index)
        if _metadata_value(record, field_name) == selected_value:
            test_ids.append(case_id)
        else:
            train_ids.append(case_id)
    return {
        "train": sorted(train_ids),
        "val": [],
        "test": sorted(test_ids),
        "holdout_field": field_name,
        "holdout_value": selected_value,
    }


def _leave_temperature_range_out(
    records: Sequence[Mapping[str, object]],
) -> dict[str, Any]:
    numeric = [
        (_case_id(record, index), float(value))
        for index, record in enumerate(records)
        if (value := _temperature_value(record)) is not None
    ]
    if len(numeric) < 3:
        fallback = _random_split(list(records), seed=0, val_fraction=0.2, test_fraction=0.2)
        fallback["strategy_note"] = [
            "leave-temperature-range-out requested but fewer than three temperature values "
            "were present; used random split"
        ]
        fallback["fallback_strategy"] = "random"
        return fallback
    ordered = sorted(numeric, key=lambda item: item[1])
    holdout_count = max(1, len(ordered) // 5)
    test_items = ordered[-holdout_count:]
    val_items = ordered[:holdout_count]
    train_items = ordered[holdout_count:-holdout_count]
    if not train_items and len(ordered) >= 3:
        train_items = [val_items.pop()]
    return {
        "train": sorted(case_id for case_id, _ in train_items),
        "val": sorted(case_id for case_id, _ in val_items),
        "test": sorted(case_id for case_id, _ in test_items),
        "holdout_field": "temperature_k",
        "holdout_range": {
            "val": _range_payload([value for _, value in val_items]),
            "test": _range_payload([value for _, value in test_items]),
            "train": _range_payload([value for _, value in train_items]),
        },
    }


def _time_split(
    records: Sequence[Mapping[str, object]],
    *,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, Any]:
    ordered_records = sorted(
        enumerate(records),
        key=lambda item: (
            _time_key(item[1], fallback_index=item[0]),
            _case_id(item[1], item[0]),
        ),
    )
    ordered = [_case_id(record, index) for index, record in ordered_records]
    total = len(ordered)
    test_count = int(round(total * test_fraction))
    val_count = int(round(total * val_fraction))
    if total >= 3:
        if test_fraction > 0:
            test_count = max(1, test_count)
        if val_fraction > 0:
            val_count = max(1, val_count)
    if test_count + val_count >= total and total >= 2:
        overflow = test_count + val_count - total + 1
        val_count = max(0, val_count - overflow)
    train_end = max(0, total - test_count - val_count)
    val_end = max(train_end, total - test_count)
    return {
        "train": ordered[:train_end],
        "val": ordered[train_end:val_end],
        "test": ordered[val_end:],
        "holdout_field": "generated_at",
    }


def _records_by_case_id(
    records: Sequence[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    return {_case_id(record, index): record for index, record in enumerate(records)}


def _case_overlap(split_payload: Mapping[str, object]) -> list[str]:
    seen: set[str] = set()
    overlap: set[str] = set()
    for split_name in ("train", "val", "test"):
        case_ids = split_payload.get(split_name, [])
        if not isinstance(case_ids, list):
            continue
        for case_id in case_ids:
            case_id_text = str(case_id)
            if case_id_text in seen:
                overlap.add(case_id_text)
            seen.add(case_id_text)
    return sorted(overlap)


def _case_id(record: Mapping[str, object], index: int) -> str:
    return str(record.get("case_id", f"case_{index:04d}"))


def _temperature_value(record: Mapping[str, object]) -> float | None:
    direct = record.get("temperature_k")
    if isinstance(direct, (int, float)) and not isinstance(direct, bool):
        return float(direct)
    features = record.get("features")
    if isinstance(features, Mapping):
        value = features.get("temperature_k")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _metadata_value(record: Mapping[str, object], field_name: str) -> str | None:
    if field_name == "temperature_range":
        value = _temperature_value(record)
        return None if value is None else _temperature_bin(value)
    direct = record.get(field_name)
    if isinstance(direct, str) and direct.strip():
        return direct
    features = record.get("features")
    if isinstance(features, Mapping):
        value = features.get(field_name)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _temperature_bin(value: float) -> str:
    if not math.isfinite(value):
        return "unknown"
    lower = math.floor(value / 100.0) * 100
    upper = lower + 100
    return f"{int(lower)}-{int(upper)}K"


def _time_key(record: Mapping[str, object], *, fallback_index: int) -> str:
    for field_name in ("generated_at", "timestamp", "created_at"):
        value = record.get(field_name)
        if isinstance(value, str) and value:
            return value
    return f"{fallback_index:016d}"


def _select_holdout_value(counts: Counter[str]) -> str:
    return sorted(counts, key=lambda value: (counts[value], value))[0]


def _range_payload(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "max": max(values)}


def _empty_leakage_checks(strategy: str) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "case_overlap": [],
        "metadata_overlap": {},
        "ranking_claim_allowed": strategy != "random",
    }


def _stable_unit_interval(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(16**16 - 1)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


__all__ = [
    "SUPPORTED_SPLIT_STRATEGIES",
    "check_split_leakage",
    "split_case_ids",
    "split_warnings",
]
