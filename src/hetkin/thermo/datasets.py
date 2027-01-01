#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Thermo dataset normalization and audit helpers around the unified thermo record schema.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import zlib

from .registry import ThermoRecord, _merge_records

_SHOMATE_NUMERIC_FIELDS = ("T_min", "T_max", "A", "B", "C", "D", "E", "F", "G", "H")


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_json_value(item)
            for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, str):
        return value.strip()
    return value


def _normalize_json_mapping(value: Mapping[str, object] | None) -> dict[str, object] | None:
    if not value:
        return None
    normalized = _normalize_json_value(value)
    assert isinstance(normalized, dict)
    return normalized


def _coerce_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def _coerce_optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return _coerce_float(value)
    except (TypeError, ValueError):
        return None


def _normalize_shomate_range(range_mapping: Mapping[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {
        field_name: _coerce_float(range_mapping[field_name])
        for field_name in _SHOMATE_NUMERIC_FIELDS
    }
    for key, value in sorted(range_mapping.items(), key=lambda entry: str(entry[0])):
        field_name = str(key)
        if field_name in normalized:
            continue
        normalized[field_name] = _normalize_json_value(value)
    return normalized


def _normalize_janaf_row(row_mapping: Mapping[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    if "temperature_k" in row_mapping:
        normalized["temperature_k"] = _coerce_float(row_mapping["temperature_k"])
    for key, value in sorted(row_mapping.items(), key=lambda entry: str(entry[0])):
        field_name = str(key)
        if field_name == "temperature_k":
            continue
        coerced = _coerce_optional_float(value)
        normalized[field_name] = coerced if coerced is not None else _normalize_json_value(value)
    return normalized


def normalize_thermo_record(record: ThermoRecord | Mapping[str, object]) -> ThermoRecord:
    """Normalize one thermo record into the unified in-memory schema."""

    active_record = (
        record if isinstance(record, ThermoRecord) else ThermoRecord.from_mapping(dict(record))
    )
    phase = _optional_text(active_record.phase)
    aliases = tuple(
        sorted(
            {
                alias.strip()
                for alias in active_record.aliases
                if alias is not None and alias.strip() and alias.strip() != active_record.species
            }
        )
    )
    shomate_ranges = tuple(
        _normalize_shomate_range(item)
        for item in sorted(
            active_record.shomate_ranges,
            key=lambda entry: (_coerce_float(entry["T_min"]), _coerce_float(entry["T_max"])),
        )
    )
    janaf_rows = tuple(
        _normalize_janaf_row(item)
        for item in sorted(
            active_record.janaf_rows,
            key=lambda row: _coerce_float(row.get("temperature_k", 0.0)),
        )
    )
    return ThermoRecord(
        species=active_record.species.strip(),
        formula=_optional_text(active_record.formula),
        display_name=_optional_text(active_record.display_name),
        phase=phase.lower() if phase else None,
        common_formula=_optional_text(active_record.common_formula),
        aliases=aliases,
        state=_optional_text(active_record.state),
        shomate_ranges=shomate_ranges,
        janaf_rows=janaf_rows,
        source=_normalize_json_mapping(active_record.source),
        metadata=_normalize_json_mapping(active_record.metadata),
    )


@dataclass(frozen=True, slots=True)
class ThermoDataset:
    """Dataset envelope for one thermo record collection."""

    dataset: str | None = None
    generated_at: str | None = None
    generator: str | None = None
    records: tuple[ThermoRecord, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> ThermoDataset:
        raw_records = payload.get("records", [])
        if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
            raise ValueError("thermo dataset payload must contain a top-level 'records' list")
        records: list[ThermoRecord] = []
        for index, item in enumerate(raw_records):
            if not isinstance(item, Mapping):
                raise ValueError(f"thermo dataset record at index {index} must be a mapping")
            records.append(normalize_thermo_record(item))
        metadata = {
            str(key): _normalize_json_value(value)
            for key, value in payload.items()
            if key not in {"dataset", "generated_at", "generator", "records"}
        }
        return cls(
            dataset=_optional_text(payload.get("dataset")),
            generated_at=_optional_text(payload.get("generated_at")),
            generator=_optional_text(payload.get("generator")),
            records=tuple(records),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        if self.dataset is not None:
            payload["dataset"] = self.dataset
        if self.generated_at is not None:
            payload["generated_at"] = self.generated_at
        if self.generator is not None:
            payload["generator"] = self.generator
        payload["records"] = [record.to_dict() for record in self.records]
        if self.metadata:
            payload.update(self.metadata)
        return payload


def normalize_thermo_dataset(dataset: ThermoDataset | Mapping[str, object]) -> ThermoDataset:
    """Normalize a thermo dataset payload and sort records by canonical species key."""

    active_dataset = (
        dataset if isinstance(dataset, ThermoDataset) else ThermoDataset.from_mapping(dataset)
    )
    ordered_records = tuple(
        sorted(active_dataset.records, key=lambda record: record.species.casefold())
    )
    return ThermoDataset(
        dataset=active_dataset.dataset,
        generated_at=active_dataset.generated_at,
        generator=active_dataset.generator,
        records=ordered_records,
        metadata=dict(active_dataset.metadata),
    )


def normalize_thermo_dataset_payload(
    dataset: ThermoDataset | Mapping[str, object],
) -> dict[str, object]:
    """Return the normalized JSON payload shape for one thermo dataset."""

    return normalize_thermo_dataset(dataset).to_dict()


@dataclass(frozen=True, slots=True)
class ThermoAuditIssue:
    """One dataset-audit finding."""

    code: str
    message: str
    level: str = "error"
    species: str | None = None
    field_path: str | None = None

    def __post_init__(self) -> None:
        normalized_level = self.level.strip().lower()
        if normalized_level not in {"error", "warning"}:
            raise ValueError("thermo audit issue level must be 'error' or 'warning'")
        object.__setattr__(self, "level", normalized_level)
        object.__setattr__(self, "code", self.code.strip())
        object.__setattr__(self, "message", self.message.strip())
        object.__setattr__(self, "species", _optional_text(self.species))
        object.__setattr__(self, "field_path", _optional_text(self.field_path))

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "code": self.code,
            "level": self.level,
            "message": self.message,
        }
        if self.species is not None:
            payload["species"] = self.species
        if self.field_path is not None:
            payload["field_path"] = self.field_path
        return payload


@dataclass(frozen=True, slots=True)
class ThermoDatasetAudit:
    """Structured audit report for one normalized thermo dataset."""

    dataset: str | None
    record_count: int
    shomate_record_count: int
    janaf_record_count: int
    mixed_record_count: int
    records_without_thermo_count: int
    issues: tuple[ThermoAuditIssue, ...] = ()
    generator: str | None = None
    generated_at: str | None = None
    source_path: str | None = None

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "warning")

    @property
    def has_errors(self) -> bool:
        return self.error_count > 0

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "dataset": self.dataset,
            "record_count": self.record_count,
            "shomate_record_count": self.shomate_record_count,
            "janaf_record_count": self.janaf_record_count,
            "mixed_record_count": self.mixed_record_count,
            "records_without_thermo_count": self.records_without_thermo_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [issue.to_dict() for issue in self.issues],
        }
        if self.generator is not None:
            payload["generator"] = self.generator
        if self.generated_at is not None:
            payload["generated_at"] = self.generated_at
        if self.source_path is not None:
            payload["source_path"] = self.source_path
        return payload


def audit_thermo_dataset(
    dataset: ThermoDataset | Mapping[str, object],
    *,
    source_path: str | None = None,
) -> ThermoDatasetAudit:
    """Audit one thermo dataset after normalization."""

    active_dataset = normalize_thermo_dataset(dataset)
    issues: list[ThermoAuditIssue] = []
    species_counter = Counter(record.species for record in active_dataset.records)
    explicit_alias_owner: dict[str, str] = {}
    shomate_record_count = 0
    janaf_record_count = 0
    mixed_record_count = 0
    records_without_thermo_count = 0

    for species, count in species_counter.items():
        if count > 1:
            issues.append(
                ThermoAuditIssue(
                    code="duplicate_species",
                    level="error",
                    species=species,
                    field_path="species",
                    message=f"species {species!r} appears {count} times in the dataset",
                )
            )

    for record in active_dataset.records:
        has_shomate = record.has_shomate()
        has_janaf = record.has_janaf()
        if has_shomate:
            shomate_record_count += 1
            issues.extend(_audit_shomate_ranges(record))
        if has_janaf:
            janaf_record_count += 1
            issues.extend(_audit_janaf_rows(record))
        if has_shomate and has_janaf:
            mixed_record_count += 1
        if not has_shomate and not has_janaf:
            records_without_thermo_count += 1
            issues.append(
                ThermoAuditIssue(
                    code="missing_thermo_content",
                    level="error",
                    species=record.species,
                    message=f"species {record.species!r} has neither shomate_ranges nor janaf_rows",
                )
            )
        if record.source is None:
            issues.append(
                ThermoAuditIssue(
                    code="missing_source",
                    level="warning",
                    species=record.species,
                    field_path="source",
                    message=f"species {record.species!r} is missing source metadata",
                )
            )
        for alias in record.aliases:
            folded = alias.casefold()
            owner = explicit_alias_owner.get(folded)
            if owner is not None and owner != record.species:
                issues.append(
                    ThermoAuditIssue(
                        code="duplicate_alias",
                        level="warning",
                        species=record.species,
                        field_path="aliases",
                        message=(
                            f"explicit alias {alias!r} is shared by species {owner!r} "
                            f"and {record.species!r}"
                        ),
                    )
                )
                continue
            explicit_alias_owner[folded] = record.species

    return ThermoDatasetAudit(
        dataset=active_dataset.dataset,
        record_count=len(active_dataset.records),
        shomate_record_count=shomate_record_count,
        janaf_record_count=janaf_record_count,
        mixed_record_count=mixed_record_count,
        records_without_thermo_count=records_without_thermo_count,
        issues=tuple(issues),
        generator=active_dataset.generator,
        generated_at=active_dataset.generated_at,
        source_path=source_path,
    )


def _audit_shomate_ranges(record: ThermoRecord) -> list[ThermoAuditIssue]:
    issues: list[ThermoAuditIssue] = []
    previous_t_max: float | None = None
    for index, shomate_range in enumerate(record.shomate_ranges):
        t_min = _coerce_float(shomate_range["T_min"])
        t_max = _coerce_float(shomate_range["T_max"])
        if t_min >= t_max:
            issues.append(
                ThermoAuditIssue(
                    code="invalid_shomate_range",
                    level="error",
                    species=record.species,
                    field_path=f"shomate_ranges[{index}]",
                    message=f"species {record.species!r} has non-increasing Shomate range {t_min}..{t_max}",
                )
            )
        if previous_t_max is not None:
            if t_min < previous_t_max:
                issues.append(
                    ThermoAuditIssue(
                        code="overlapping_shomate_ranges",
                        level="warning",
                        species=record.species,
                        field_path=f"shomate_ranges[{index}]",
                        message=(
                            f"species {record.species!r} has overlapping Shomate ranges "
                            f"at {previous_t_max} K and {t_min} K"
                        ),
                    )
                )
            elif t_min > previous_t_max:
                issues.append(
                    ThermoAuditIssue(
                        code="gapped_shomate_ranges",
                        level="warning",
                        species=record.species,
                        field_path=f"shomate_ranges[{index}]",
                        message=(
                            f"species {record.species!r} has a Shomate temperature gap "
                            f"between {previous_t_max} K and {t_min} K"
                        ),
                    )
                )
        previous_t_max = t_max
    return issues


def _audit_janaf_rows(record: ThermoRecord) -> list[ThermoAuditIssue]:
    issues: list[ThermoAuditIssue] = []
    previous_temperature: float | None = None
    for index, row in enumerate(record.janaf_rows):
        temperature = _coerce_optional_float(row.get("temperature_k"))
        if temperature is None:
            issues.append(
                ThermoAuditIssue(
                    code="missing_janaf_temperature",
                    level="error",
                    species=record.species,
                    field_path=f"janaf_rows[{index}].temperature_k",
                    message=f"species {record.species!r} is missing a numeric JANAF temperature",
                )
            )
            continue
        if previous_temperature is not None and temperature <= previous_temperature:
            issues.append(
                ThermoAuditIssue(
                    code="non_monotonic_janaf_temperature",
                    level="error",
                    species=record.species,
                    field_path=f"janaf_rows[{index}].temperature_k",
                    message=(
                        f"species {record.species!r} has non-monotonic JANAF temperatures "
                        f"{previous_temperature} K then {temperature} K"
                    ),
                )
            )
        previous_temperature = temperature
    return issues


def _is_sqlite_thermo_file(path: Path) -> bool:
    if path.suffix.lower() in {".sqlite", ".db", ".sqlite3"}:
        return True
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _load_thermo_dataset_from_sqlite(path: Path) -> ThermoDataset:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        meta = dict(conn.execute("SELECT key, value FROM dataset_meta").fetchall())
        metadata_raw = json.loads(meta.get("metadata_json") or "{}")
        records: list[ThermoRecord] = []
        for (payload_blob,) in conn.execute(
            "SELECT payload_zlib FROM records ORDER BY species"
        ).fetchall():
            raw_record = json.loads(zlib.decompress(payload_blob).decode("utf-8"))
            records.append(normalize_thermo_record(raw_record))
        return ThermoDataset(
            dataset=_optional_text(meta.get("dataset")),
            generated_at=_optional_text(meta.get("generated_at")),
            generator=_optional_text(meta.get("generator")),
            records=tuple(records),
            metadata=_normalize_json_mapping(metadata_raw) or {},
        )
    finally:
        conn.close()


def load_thermo_dataset(
    path: str | Path,
    *,
    normalize: bool = True,
) -> ThermoDataset:
    """Load one thermo dataset from JSON, gzipped JSON (``.json.gz``), or SQLite index."""

    resolved = Path(path)
    if _is_sqlite_thermo_file(resolved):
        dataset = _load_thermo_dataset_from_sqlite(resolved)
        return normalize_thermo_dataset(dataset) if normalize else dataset
    if resolved.suffix.lower() == ".gz":
        with gzip.open(resolved, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    dataset = ThermoDataset.from_mapping(payload)
    return normalize_thermo_dataset(dataset) if normalize else dataset


def write_thermo_dataset_json(
    dataset: ThermoDataset | Mapping[str, object],
    output_file: str | Path,
) -> Path:
    """Write one normalized thermo dataset JSON (or ``.json.gz``) file."""

    path = Path(output_file)
    payload = normalize_thermo_dataset_payload(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as handle:
            handle.write(encoded)
    else:
        path.write_text(encoded, encoding="utf-8")
    return path


def write_thermo_dataset_sqlite(
    dataset: ThermoDataset | Mapping[str, object],
    output_file: str | Path,
) -> Path:
    """Write one compressed read-only SQLite thermo registry index for on-demand lookup."""

    normalized = normalize_thermo_dataset(dataset)
    merged: dict[str, ThermoRecord] = {}
    for rec in normalized.records:
        merged[rec.species] = _merge_records(merged.get(rec.species), rec)

    ordered_records = tuple(merged[key] for key in sorted(merged))
    exact_aliases: dict[str, str] = {}
    folded_aliases: dict[str, str] = {}
    for rec in ordered_records:
        runtime_rec = ThermoRecord.from_mapping(rec.to_dict())
        for alias in sorted(runtime_rec.alias_keys()):
            exact_aliases[alias] = runtime_rec.species
            folded_aliases[alias.strip().casefold()] = runtime_rec.species

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".hetkin-thermo-", suffix=".sqlite", dir=str(path.parent)
    )
    os_close_needed = True
    tmp_path = Path(tmp_name)
    try:
        import os

        os.close(fd)
        os_close_needed = False
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.executescript(
                """
                PRAGMA page_size = 4096;
                CREATE TABLE dataset_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE records (
                    species TEXT PRIMARY KEY,
                    formula TEXT,
                    display_name TEXT,
                    phase TEXT,
                    has_shomate INTEGER NOT NULL,
                    has_janaf INTEGER NOT NULL,
                    has_nasa7 INTEGER NOT NULL,
                    payload_zlib BLOB NOT NULL
                );
                CREATE TABLE aliases (
                    alias_key TEXT NOT NULL,
                    folded INTEGER NOT NULL,
                    species TEXT NOT NULL,
                    PRIMARY KEY (alias_key, folded)
                ) WITHOUT ROWID;
                """
            )
            meta_rows = [
                ("format_version", "1"),
                ("dataset", normalized.dataset or ""),
                ("generated_at", normalized.generated_at or ""),
                ("generator", normalized.generator or ""),
                ("metadata_json", json.dumps(normalized.metadata or {}, sort_keys=True)),
                ("record_count", str(len(ordered_records))),
            ]
            conn.executemany("INSERT INTO dataset_meta (key, value) VALUES (?, ?)", meta_rows)

            rec_rows = []
            for rec in ordered_records:
                payload_dict = rec.to_dict()
                compressed = zlib.compress(
                    json.dumps(payload_dict, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                    level=9,
                )
                rec_rows.append(
                    (
                        rec.species,
                        rec.formula,
                        rec.display_name,
                        rec.phase,
                        int(rec.has_shomate()),
                        int(rec.has_janaf()),
                        int(rec.has_nasa7()),
                        compressed,
                    )
                )
            conn.executemany(
                """
                INSERT INTO records (
                    species, formula, display_name, phase,
                    has_shomate, has_janaf, has_nasa7, payload_zlib
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rec_rows,
            )

            alias_rows = [(k, 0, v) for k, v in exact_aliases.items()]
            alias_rows.extend((k, 1, v) for k, v in folded_aliases.items())
            conn.executemany(
                "INSERT INTO aliases (alias_key, folded, species) VALUES (?, ?, ?)",
                alias_rows,
            )
            conn.commit()
        finally:
            conn.close()
        conn_ro = sqlite3.connect(str(tmp_path))
        try:
            conn_ro.execute("VACUUM")
        finally:
            conn_ro.close()
        tmp_path.replace(path)
    finally:
        if os_close_needed:
            import os

            os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def write_thermo_audit_json(
    audit: ThermoDatasetAudit,
    output_file: str | Path,
) -> Path:
    """Write one thermo dataset audit report to JSON."""

    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


__all__ = [
    "ThermoAuditIssue",
    "ThermoDataset",
    "ThermoDatasetAudit",
    "audit_thermo_dataset",
    "load_thermo_dataset",
    "normalize_thermo_dataset",
    "normalize_thermo_dataset_payload",
    "normalize_thermo_record",
    "write_thermo_audit_json",
    "write_thermo_dataset_json",
    "write_thermo_dataset_sqlite",
]
