#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Unified built-in thermo registry with strict typed normalization and user overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import warnings
import zlib

from .models import JanafGasThermo, NasaGasThermo, ShomateGasThermo

ShomateRange = tuple[float, float, float, float, float, float, float, float, float, float]
Nasa7Segment = tuple[float, float, tuple[float, ...]]

_DEFAULT_OVERRIDE_ENV = "HETKIN_THERMO_OVERRIDE_FILE"
_FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")


def _normalize_alias(value: str) -> str:
    return value.strip().casefold()


def _formula_aliases(formula: str) -> set[str]:
    aliases = {formula}
    parts = _FORMULA_PATTERN.findall(formula)
    if parts:
        condensed = "".join(
            element if count in {"", "1"} else f"{element}{count}" for element, count in parts
        )
        aliases.add(condensed)
        sorted_formula = "".join(
            element if count in {"", "1"} else f"{element}{count}"
            for element, count in sorted(parts, key=lambda item: item[0])
        )
        aliases.add(sorted_formula)
    return {alias for alias in aliases if alias}


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _required_float(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{field_name} must be a finite number, got {value!r}")
    try:
        normalized = float(value)
    except ValueError as exc:
        raise TypeError(f"{field_name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return normalized


def _string_tuple(value: object, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a list of strings")
    return tuple(text for item in value if (text := str(item).strip()))


def _copy_jsonable_mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return {str(key): item for key, item in value.items()}


def _copy_jsonable_list(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    rows: list[dict[str, object]] = []
    for item in value:
        if isinstance(item, dict):
            rows.append({str(key): inner for key, inner in item.items()})
    return rows


def _normalize_shomate_ranges(value: object) -> list[dict[str, object]]:
    rows = _copy_jsonable_list(value)
    normalized: list[dict[str, object]] = []
    for row in rows:
        normalized.append(
            {
                "T_min": _required_float(row.get("T_min"), field_name="Shomate T_min"),
                "T_max": _required_float(row.get("T_max"), field_name="Shomate T_max"),
                "A": _required_float(row.get("A"), field_name="Shomate A"),
                "B": _required_float(row.get("B"), field_name="Shomate B"),
                "C": _required_float(row.get("C"), field_name="Shomate C"),
                "D": _required_float(row.get("D"), field_name="Shomate D"),
                "E": _required_float(row.get("E"), field_name="Shomate E"),
                "F": _required_float(row.get("F"), field_name="Shomate F"),
                "G": _required_float(row.get("G"), field_name="Shomate G"),
                "H": _required_float(row.get("H"), field_name="Shomate H"),
                **{
                    str(key): item
                    for key, item in row.items()
                    if key not in {"T_min", "T_max", "A", "B", "C", "D", "E", "F", "G", "H"}
                },
            }
        )
    return normalized


def _normalize_nasa7_coeffs(value: object) -> tuple[Nasa7Segment, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError("nasa7_coeffs must be a list of segments")

    normalized: list[Nasa7Segment] = []
    for index, segment in enumerate(value):
        field_name = f"nasa7_coeffs segment {index}"
        if not isinstance(segment, (list, tuple)) or len(segment) != 3:
            raise TypeError(f"{field_name} must contain T_min, T_max, and 7 coefficients")
        t_min = _required_float(segment[0], field_name=f"{field_name} T_min")
        t_max = _required_float(segment[1], field_name=f"{field_name} T_max")
        if t_min >= t_max:
            raise ValueError(f"{field_name} requires T_min < T_max")

        raw_coeffs = segment[2]
        if not isinstance(raw_coeffs, (list, tuple)) or len(raw_coeffs) != 7:
            raise TypeError(f"{field_name} coefficients must contain exactly 7 values")
        coeffs = tuple(
            _required_float(coefficient, field_name=f"{field_name} coefficient {coefficient_index}")
            for coefficient_index, coefficient in enumerate(raw_coeffs)
        )
        normalized.append((t_min, t_max, coeffs))
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class ThermoRecord:
    """Unified thermo record for built-in and user-supplied sources."""

    species: str
    formula: str | None = None
    display_name: str | None = None
    phase: str | None = None
    common_formula: str | None = None
    aliases: tuple[str, ...] = ()
    state: str | None = None
    shomate_ranges: tuple[dict[str, object], ...] = ()
    janaf_rows: tuple[dict[str, object], ...] = ()
    nasa7_coeffs: tuple[Nasa7Segment, ...] = ()
    source: dict[str, object] | None = None
    metadata: dict[str, object] | None = None

    @classmethod
    def from_mapping(cls, record: dict[str, object]) -> ThermoRecord:
        source = _copy_jsonable_mapping(record.get("source")) or None
        metadata = {
            key: value
            for key, value in record.items()
            if key
            not in {
                "species",
                "formula",
                "display_name",
                "phase",
                "common_formula",
                "aliases",
                "state",
                "shomate_ranges",
                "janaf_rows",
                "nasa7_coeffs",
                "source",
            }
        } or None
        return cls(
            species=str(record["species"]).strip(),
            formula=_optional_string(record.get("formula")),
            display_name=_optional_string(record.get("display_name")),
            phase=_optional_string(record.get("phase")),
            common_formula=_optional_string(record.get("common_formula")),
            aliases=_string_tuple(record.get("aliases"), field_name="thermo aliases"),
            state=_optional_string(record.get("state")),
            shomate_ranges=tuple(_normalize_shomate_ranges(record.get("shomate_ranges"))),
            janaf_rows=tuple(_copy_jsonable_list(record.get("janaf_rows"))),
            nasa7_coeffs=_normalize_nasa7_coeffs(record.get("nasa7_coeffs")),
            source=source,
            metadata=metadata,
        )

    def alias_keys(self) -> set[str]:
        candidate_aliases = {self.species}
        if self.formula:
            candidate_aliases.add(self.formula)
            candidate_aliases.update(_formula_aliases(self.formula))
        if self.common_formula:
            candidate_aliases.add(self.common_formula)
            candidate_aliases.update(_formula_aliases(self.common_formula))
        if self.display_name:
            candidate_aliases.add(self.display_name)
            candidate_aliases.add(self.display_name.replace(" ", "_"))
        candidate_aliases.update(self.aliases)
        return {alias for alias in candidate_aliases if alias}

    def has_shomate(self) -> bool:
        return bool(self.shomate_ranges)

    def has_janaf(self) -> bool:
        return bool(self.janaf_rows)

    def has_nasa7(self) -> bool:
        return bool(self.nasa7_coeffs)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"species": self.species}
        if self.formula is not None:
            payload["formula"] = self.formula
        if self.display_name is not None:
            payload["display_name"] = self.display_name
        if self.phase is not None:
            payload["phase"] = self.phase
        if self.common_formula is not None:
            payload["common_formula"] = self.common_formula
        if self.aliases:
            payload["aliases"] = list(self.aliases)
        if self.state is not None:
            payload["state"] = self.state
        if self.shomate_ranges:
            payload["shomate_ranges"] = [dict(item) for item in self.shomate_ranges]
        if self.janaf_rows:
            payload["janaf_rows"] = [dict(item) for item in self.janaf_rows]
        if self.nasa7_coeffs:
            payload["nasa7_coeffs"] = [
                [t_min, t_max, list(coeffs)] for t_min, t_max, coeffs in self.nasa7_coeffs
            ]
        if self.source:
            payload["source"] = dict(self.source)
        if self.metadata:
            payload.update(self.metadata)
        return payload

    def to_shomate_gas_thermo(self, *, temperature: float = 500.0) -> ShomateGasThermo:
        if not self.shomate_ranges:
            raise KeyError(f"species {self.species!r} has no bundled Shomate ranges")
        best = self._select_shomate_range(temperature)
        return ShomateGasThermo(
            A=_required_float(best.get("A"), field_name="Shomate A"),
            B=_required_float(best.get("B"), field_name="Shomate B"),
            C=_required_float(best.get("C"), field_name="Shomate C"),
            D=_required_float(best.get("D"), field_name="Shomate D"),
            E=_required_float(best.get("E"), field_name="Shomate E"),
            F=_required_float(best.get("F"), field_name="Shomate F"),
            G=_required_float(best.get("G"), field_name="Shomate G"),
            H=_required_float(best.get("H"), field_name="Shomate H"),
            T_min=_required_float(best.get("T_min"), field_name="Shomate T_min"),
            T_max=_required_float(best.get("T_max"), field_name="Shomate T_max"),
        )

    def to_janaf_gas_thermo(self, *, temperature: float = 500.0) -> JanafGasThermo:
        if not self.janaf_rows:
            raise KeyError(f"species {self.species!r} has no bundled JANAF rows")
        thermo = JanafGasThermo.from_rows(self.janaf_rows)
        thermo.g_correction_ev(temperature)
        return thermo

    def to_nasa_gas_thermo(self) -> NasaGasThermo:
        if not self.nasa7_coeffs:
            raise KeyError(f"species {self.species!r} has no NASA-7 coefficients in the registry")
        return NasaGasThermo(segments=self.nasa7_coeffs)

    def _select_shomate_range(self, temperature: float) -> dict[str, object]:
        assert self.shomate_ranges
        if len(self.shomate_ranges) == 1:
            entry = dict(self.shomate_ranges[0])
            t_min = _required_float(entry.get("T_min"), field_name="Shomate T_min")
            t_max = _required_float(entry.get("T_max"), field_name="Shomate T_max")
            if not (t_min <= temperature <= t_max):
                self._warn_shomate_extrapolation(temperature)
            return entry
        best = dict(self.shomate_ranges[0])
        best_t_min = _required_float(best.get("T_min"), field_name="Shomate T_min")
        best_t_max = _required_float(best.get("T_max"), field_name="Shomate T_max")
        best_dist = abs(temperature - 0.5 * (best_t_min + best_t_max))
        for entry in self.shomate_ranges:
            t_min = _required_float(entry.get("T_min"), field_name="Shomate T_min")
            t_max = _required_float(entry.get("T_max"), field_name="Shomate T_max")
            if t_min <= temperature <= t_max:
                return dict(entry)
            dist = abs(temperature - 0.5 * (t_min + t_max))
            if dist < best_dist:
                best = dict(entry)
                best_dist = dist
        self._warn_shomate_extrapolation(temperature)
        return best

    def _warn_shomate_extrapolation(self, temperature: float) -> None:
        warnings.warn(
            f"temperature {temperature} K outside all Shomate ranges for species "
            f"{self.species!r}; extrapolating nearest segment",
            stacklevel=3,
        )


@dataclass(frozen=True, slots=True)
class ThermoRecordResolution:
    """Resolved thermo registry record and selected runtime source kind."""

    record: ThermoRecord
    source_kind: str


def _load_shomate_builtin_map() -> dict[str, ThermoRecord]:
    return _cached_shomate_builtin_map()


@lru_cache(maxsize=1)
def _cached_shomate_builtin_map() -> dict[str, ThermoRecord]:
    resource = Path(__file__).with_name("data") / "shomate_webbook.json"
    if not resource.is_file():
        return {}
    try:
        dataset = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("failed to load bundled thermo dataset 'shomate_webbook.json'") from exc
    if not isinstance(dataset, dict):
        raise RuntimeError(
            "bundled thermo dataset 'shomate_webbook.json' must contain a JSON object"
        )
    records: dict[str, ThermoRecord] = {}
    for raw_record in dataset.get("records", []):
        record = ThermoRecord.from_mapping(raw_record)
        records[record.species] = _merge_records(records.get(record.species), record)
    return records


def _janaf_sqlite_path() -> Path:
    return Path(__file__).with_name("data") / "janaf_gas_public.sqlite"


def _connect_janaf_sqlite(path: Path) -> sqlite3.Connection:
    try:
        return sqlite3.connect(f"file:{path.as_posix()}?mode=ro&immutable=1", uri=True)
    except sqlite3.OperationalError:
        return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


@lru_cache(maxsize=1)
def _cached_janaf_json_map() -> dict[str, ThermoRecord]:
    data_dir = Path(__file__).with_name("data")
    for filename in ("janaf_gas_public.json.gz", "janaf_gas_public.json"):
        resource = data_dir / filename
        if not resource.is_file():
            continue
        try:
            if filename.endswith(".gz"):
                with gzip.open(resource, "rt", encoding="utf-8") as handle:
                    dataset = json.load(handle)
            else:
                dataset = json.loads(resource.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"failed to load bundled thermo dataset {filename!r}") from exc
        if not isinstance(dataset, dict):
            raise RuntimeError(f"bundled thermo dataset {filename!r} must contain a JSON object")
        records: dict[str, ThermoRecord] = {}
        for raw_record in dataset.get("records", []):
            record = ThermoRecord.from_mapping(raw_record)
            records[record.species] = _merge_records(records.get(record.species), record)
        return records
    return {}


@lru_cache(maxsize=256)
def _fetch_builtin_janaf_record(species_name: str) -> ThermoRecord | None:
    sqlite_path = _janaf_sqlite_path()
    if sqlite_path.is_file():
        conn = _connect_janaf_sqlite(sqlite_path)
        try:
            row = conn.execute(
                "SELECT payload_zlib FROM records WHERE species = ?",
                (species_name,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        payload = json.loads(zlib.decompress(row[0]).decode("utf-8"))
        return ThermoRecord.from_mapping(payload)
    return _cached_janaf_json_map().get(species_name)


@lru_cache(maxsize=512)
def _lookup_builtin_janaf_species(query_key: str, *, folded: bool) -> str | None:
    sqlite_path = _janaf_sqlite_path()
    if sqlite_path.is_file():
        conn = _connect_janaf_sqlite(sqlite_path)
        try:
            row = conn.execute(
                "SELECT species FROM aliases WHERE alias_key = ? AND folded = ?",
                (query_key, int(folded)),
            ).fetchone()
        finally:
            conn.close()
        return str(row[0]) if row is not None else None
    janaf_map = _cached_janaf_json_map()
    winning: str | None = None
    for species in sorted(janaf_map):
        rec = janaf_map[species]
        keys = rec.alias_keys()
        if not folded:
            if query_key in keys:
                winning = species
        elif any(_normalize_alias(item) == query_key for item in keys):
            winning = species
    return winning


@lru_cache(maxsize=1)
def _janaf_species_flags() -> dict[str, tuple[bool, bool, bool]]:
    sqlite_path = _janaf_sqlite_path()
    if sqlite_path.is_file():
        conn = _connect_janaf_sqlite(sqlite_path)
        try:
            rows = conn.execute(
                "SELECT species, has_shomate, has_janaf, has_nasa7 FROM records"
            ).fetchall()
        finally:
            conn.close()
        return {
            str(species): (bool(has_s), bool(has_j), bool(has_n))
            for species, has_s, has_j, has_n in rows
        }
    return {
        species: (rec.has_shomate(), rec.has_janaf(), rec.has_nasa7())
        for species, rec in _cached_janaf_json_map().items()
    }


@lru_cache(maxsize=1)
def _shomate_alias_species_maps() -> tuple[dict[str, str], dict[str, str]]:
    shomate_map = _load_shomate_builtin_map()
    exact: dict[str, str] = {}
    folded: dict[str, str] = {}
    for species in sorted(shomate_map):
        for alias in shomate_map[species].alias_keys():
            exact[alias] = species
            folded[_normalize_alias(alias)] = species
    return exact, folded


def _resolve_alias_species(
    query_key: str,
    shomate_species: str | None,
    janaf_species: str | None,
) -> ThermoRecord | None:
    """Pick the canonical species behind an alias matched in the built-in sources.

    When both sources resolve the alias to the *same* canonical name, their
    records are merged via :func:`_get_builtin_record_for_species`.  When the
    two sources resolve it to *different* canonical names, the Shomate name
    wins because ``resolve_thermo_record(source_kind="auto")`` prefers
    Shomate, and a ``UserWarning`` asks the caller to pass the canonical
    species name explicitly.  (The previous ``max(candidates)`` tie-break
    silently picked the lexicographically larger name, which was arbitrary.)
    """
    if shomate_species is not None and janaf_species is not None:
        if shomate_species != janaf_species:
            warnings.warn(
                f"thermo alias {query_key!r} resolves to Shomate species "
                f"{shomate_species!r} and JANAF species {janaf_species!r}; using the "
                "Shomate record ('auto' source precedence). Pass the canonical "
                "species name to avoid this ambiguity.",
                stacklevel=3,
            )
        return _get_builtin_record_for_species(shomate_species)
    if shomate_species is not None:
        return _get_builtin_record_for_species(shomate_species)
    if janaf_species is not None:
        return _get_builtin_record_for_species(janaf_species)
    return None


def _get_builtin_record_for_species(species: str) -> ThermoRecord | None:
    shomate_rec = _load_shomate_builtin_map().get(species)
    janaf_rec = _fetch_builtin_janaf_record(species)
    if shomate_rec is None:
        return janaf_rec
    if janaf_rec is None:
        return shomate_rec
    return _merge_records(shomate_rec, janaf_rec)


@lru_cache(maxsize=1)
def _load_builtin_records() -> tuple[ThermoRecord, ...]:
    all_species = sorted(set(_load_shomate_builtin_map()) | set(_janaf_species_flags()))
    merged_records: list[ThermoRecord] = []
    for species in all_species:
        rec = _get_builtin_record_for_species(species)
        if rec is not None:
            merged_records.append(rec)
    return tuple(merged_records)


def _merge_records(existing: ThermoRecord | None, incoming: ThermoRecord) -> ThermoRecord:
    if existing is None:
        return incoming
    aliases = tuple(sorted(set(existing.aliases) | set(incoming.aliases)))
    shomate_ranges = existing.shomate_ranges or incoming.shomate_ranges
    if existing.shomate_ranges and incoming.shomate_ranges:
        shomate_ranges = tuple(existing.shomate_ranges) + tuple(
            item for item in incoming.shomate_ranges if item not in existing.shomate_ranges
        )
    janaf_rows = existing.janaf_rows or incoming.janaf_rows
    if existing.janaf_rows and incoming.janaf_rows:
        janaf_rows = tuple(existing.janaf_rows) + tuple(
            item for item in incoming.janaf_rows if item not in existing.janaf_rows
        )
    nasa7_coeffs = existing.nasa7_coeffs or incoming.nasa7_coeffs
    if existing.nasa7_coeffs and incoming.nasa7_coeffs:
        nasa7_coeffs = tuple(existing.nasa7_coeffs) + tuple(
            item for item in incoming.nasa7_coeffs if item not in existing.nasa7_coeffs
        )
    metadata = dict(existing.metadata or {})
    metadata.update(incoming.metadata or {})
    source = dict(existing.source or {})
    if incoming.source:
        existing_sources = source.get("sources")
        if isinstance(existing_sources, list):
            source["sources"] = [*existing_sources, incoming.source]
        else:
            source["sources"] = [incoming.source]
    return ThermoRecord(
        species=existing.species,
        formula=existing.formula or incoming.formula,
        display_name=existing.display_name or incoming.display_name,
        phase=existing.phase or incoming.phase,
        common_formula=existing.common_formula or incoming.common_formula,
        aliases=aliases,
        state=existing.state or incoming.state,
        shomate_ranges=shomate_ranges,
        janaf_rows=janaf_rows,
        nasa7_coeffs=nasa7_coeffs,
        source=source or None,
        metadata=metadata or None,
    )


def _load_override_records(
    override_file: str | os.PathLike[str] | None,
) -> tuple[ThermoRecord, ...]:
    if override_file is None:
        env_override = os.environ.get(_DEFAULT_OVERRIDE_ENV)
        if env_override:
            override_file = env_override
    if override_file is None:
        return ()
    path = Path(override_file)
    try:
        source_text = path.read_text(encoding="utf-8")
        payload = json.loads(source_text)
    except OSError as exc:
        raise ValueError(f"failed to read thermo override file {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"thermo override file {path} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"override file {path} must contain a top-level JSON object")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"override file {path} must contain a top-level 'records' list")
    return tuple(ThermoRecord.from_mapping(item) for item in records if isinstance(item, dict))


def _override_alias_maps(
    override_file: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, ThermoRecord], dict[str, ThermoRecord]]:
    exact_mapping: dict[str, ThermoRecord] = {}
    folded_mapping: dict[str, ThermoRecord] = {}
    for record in _load_override_records(override_file):
        for alias in record.alias_keys():
            exact_mapping[alias] = record
            folded_mapping[_normalize_alias(alias)] = record
    return exact_mapping, folded_mapping


def get_thermo_record(
    species_name: str,
    *,
    override_file: str | os.PathLike[str] | None = None,
) -> ThermoRecord:
    """Return one unified thermo record from built-ins plus optional override file."""
    override_exact, override_folded = _override_alias_maps(override_file)
    exact_key = species_name.strip()
    if exact_key in override_exact:
        return override_exact[exact_key]

    shomate_exact, shomate_folded = _shomate_alias_species_maps()
    candidate_shomate = shomate_exact.get(exact_key)
    candidate_janaf = _lookup_builtin_janaf_species(exact_key, folded=False)
    resolved = _resolve_alias_species(exact_key, candidate_shomate, candidate_janaf)
    if resolved is not None:
        return resolved

    normalized = _normalize_alias(species_name)
    if normalized in override_folded:
        return override_folded[normalized]

    candidate_shomate_f = shomate_folded.get(normalized)
    candidate_janaf_f = _lookup_builtin_janaf_species(normalized, folded=True)
    resolved = _resolve_alias_species(normalized, candidate_shomate_f, candidate_janaf_f)
    if resolved is not None:
        return resolved

    available = sorted(set(_load_shomate_builtin_map()) | set(_janaf_species_flags()))
    raise KeyError(f"species {species_name!r} not in thermo registry. Available: {available[:200]}")


def list_thermo_species(
    *,
    source_kind: str | None = None,
    override_file: str | os.PathLike[str] | None = None,
) -> list[str]:
    """List canonical species names from the unified thermo registry."""
    if source_kind not in {None, "shomate", "janaf", "nasa7"}:
        raise ValueError(
            f"unsupported source_kind {source_kind!r}; "
            "expected None, 'shomate', 'janaf', or 'nasa7'"
        )
    flags: dict[str, tuple[bool, bool, bool]] = dict(_janaf_species_flags())
    for species, rec in _load_shomate_builtin_map().items():
        s_flag, j_flag, n_flag = flags.get(species, (False, False, False))
        flags[species] = (
            s_flag or rec.has_shomate(),
            j_flag or rec.has_janaf(),
            n_flag or rec.has_nasa7(),
        )
    species_set: set[str] = set()
    for species, (has_s, has_j, has_n) in flags.items():
        if (
            source_kind is None
            or source_kind == "shomate"
            and has_s
            or source_kind == "janaf"
            and has_j
            or source_kind == "nasa7"
            and has_n
        ):
            species_set.add(species)

    for record in _load_override_records(override_file):
        if (
            source_kind is None
            or source_kind == "shomate"
            and record.has_shomate()
            or source_kind == "janaf"
            and record.has_janaf()
            or source_kind == "nasa7"
            and record.has_nasa7()
        ):
            species_set.add(record.species)
    return sorted(species_set)


def resolve_thermo_record(
    species_name: str,
    *,
    source_kind: str = "auto",
    allow_fallback: bool = True,
    override_file: str | os.PathLike[str] | None = None,
) -> ThermoRecordResolution:
    """Resolve one registry record and selected runtime source kind.

    ``source_kind`` selects the preferred source among ``auto``, ``shomate``,
    ``janaf``, and ``nasa7``. ``auto`` preserves the existing Shomate/JANAF
    precedence, then falls back to NASA-7 coefficients. Explicit preferences
    require that source unless ``allow_fallback`` is true.
    """

    normalized_source_kind = _normalize_source_kind(source_kind)
    record = get_thermo_record(species_name, override_file=override_file)
    for candidate in _source_resolution_order(normalized_source_kind, allow_fallback):
        if candidate == "shomate" and record.has_shomate():
            return ThermoRecordResolution(record=record, source_kind="shomate")
        if candidate == "janaf" and record.has_janaf():
            return ThermoRecordResolution(record=record, source_kind="janaf")
        if candidate == "nasa7" and record.has_nasa7():
            return ThermoRecordResolution(record=record, source_kind="nasa7")

    available_sources = [
        source
        for source, present in (
            ("shomate", record.has_shomate()),
            ("janaf", record.has_janaf()),
            ("nasa7", record.has_nasa7()),
        )
        if present
    ]
    if not available_sources:
        raise KeyError(
            f"species {species_name!r} has no Shomate ranges, JANAF rows, or NASA-7 "
            "coefficients in the thermo registry"
        )
    raise KeyError(
        f"species {species_name!r} has no {normalized_source_kind} thermo in the registry "
        f"and fallback is disabled; available sources: {available_sources}"
    )


def get_shomate_record(
    species_name: str,
    *,
    override_file: str | os.PathLike[str] | None = None,
) -> ThermoRecord:
    """Return the unified thermo record for a species that has Shomate data."""
    record = get_thermo_record(species_name, override_file=override_file)
    if not record.has_shomate():
        raise KeyError(f"species {species_name!r} has no Shomate thermo in the registry")
    return record


def get_janaf_record(
    species_name: str,
    *,
    override_file: str | os.PathLike[str] | None = None,
) -> ThermoRecord:
    """Return the unified thermo record for a species that has JANAF tabulated data."""
    record = get_thermo_record(species_name, override_file=override_file)
    if not record.has_janaf():
        raise KeyError(f"species {species_name!r} has no JANAF thermo in the registry")
    return record


def get_shomate_thermo(
    species_name: str,
    *,
    temperature: float = 500.0,
    override_file: str | os.PathLike[str] | None = None,
) -> ShomateGasThermo:
    """Return a `ShomateGasThermo` selected from the unified registry."""
    record = get_shomate_record(species_name, override_file=override_file)
    return record.to_shomate_gas_thermo(temperature=temperature)


def get_janaf_thermo(
    species_name: str,
    *,
    temperature: float = 500.0,
    override_file: str | os.PathLike[str] | None = None,
) -> JanafGasThermo:
    """Return a `JanafGasThermo` selected from the unified registry."""
    record = get_janaf_record(species_name, override_file=override_file)
    return record.to_janaf_gas_thermo(temperature=temperature)


def load_nasa7_records_from_file(
    path: str | os.PathLike[str],
) -> list[ThermoRecord]:
    """Parse a NASA-7 fixed-format file and return ``ThermoRecord`` instances.

    Each parsed species becomes a ``ThermoRecord`` with ``nasa7_coeffs``
    populated (two segments: low-T and high-T).  These records can be fed
    into the override mechanism or merged with the built-in registry.
    """
    from .nasa_parser import parse_nasa7_fixed_format

    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    parsed = parse_nasa7_fixed_format(text)
    records: list[ThermoRecord] = []
    for rec in parsed:
        nasa7_segments: tuple[tuple[float, float, tuple[float, ...]], ...] = (
            (rec.t_low, rec.t_mid, rec.low_coeffs),
            (rec.t_mid, rec.t_high, rec.high_coeffs),
        )
        records.append(
            ThermoRecord(
                species=rec.species,
                formula=rec.species,
                phase=rec.phase,
                nasa7_coeffs=nasa7_segments,
                source={"format": "nasa7_fixed", "file": str(file_path)},
            )
        )
    return records


def _normalize_source_kind(value: object) -> str:
    normalized = str(value).strip().lower()
    if normalized.endswith("_gas"):
        normalized = normalized.removesuffix("_gas")
    if normalized not in {"auto", "shomate", "janaf", "nasa7"}:
        raise ValueError(
            f"unsupported source_kind {value!r}; " "expected 'auto', 'shomate', 'janaf', or 'nasa7'"
        )
    return normalized


def _source_resolution_order(source_kind: str, allow_fallback: bool) -> tuple[str, ...]:
    if source_kind == "auto":
        return ("shomate", "janaf", "nasa7")
    if not allow_fallback:
        return (source_kind,)
    if source_kind == "shomate":
        return ("shomate", "janaf", "nasa7")
    if source_kind == "janaf":
        return ("janaf", "shomate", "nasa7")
    return ("nasa7", "shomate", "janaf")
