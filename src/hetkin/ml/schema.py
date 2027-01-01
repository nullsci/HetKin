#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Machine-learning data and artifact contracts for HetKin.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .constraints import PhysicsConstraintReport as PhysicsConstraintReport
    from .providers import (
        RateProvider as RateProvider,
        SurrogatePredictor as SurrogatePredictor,
        ThermoProvider as ThermoProvider,
    )

ML_DATASET_SCHEMA_VERSION = "hetkin.ml.dataset.v1"
ML_MODEL_SCHEMA_VERSION = "hetkin.ml.model.v1"
ML_PREDICTION_SCHEMA_VERSION = "hetkin.ml.prediction.v1"
ML_CONSTRAINT_SCHEMA_VERSION = "hetkin.ml.constraints.v1"
ML_ACTIVE_LEARNING_SCHEMA_VERSION = "hetkin.ml.active_learning.v1"
ML_PARAMETER_PROPOSAL_SCHEMA_VERSION = "hetkin.ml.parameter_proposal.v1"
ML_MLIP_BUNDLE_SCHEMA_VERSION = "hetkin.ml.mlip_bundle.v1"
MLIP_SUPPORTED_ENGINES = (
    "dpa4",
    "dpa3",
    "uma",
    "equiformer_v2",
    "mace",
    "chgnet",
    "custom",
)
ML_TRANSIENT_SCHEMA_VERSION = "hetkin.ml.transient_residual.v1"
ML_TRANSIENT_REPORT_SCHEMA_VERSION = ML_TRANSIENT_SCHEMA_VERSION
ML_KMC_ENSEMBLE_SCHEMA_VERSION = "hetkin.ml.kmc_ensemble.v1"

ML_VALIDATION_STATUSES = (
    "ml-untrained",
    "ml-trained-local",
    "ml-validated-in-domain",
    "ml-validated-ood",
    "ml-reference-blocked",
    "ml-production-ready",
)


@dataclass(frozen=True, slots=True)
class MLFeatureSpec:
    """Ordered feature contract used by one ML dataset or model."""

    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MLTargetSpec:
    """Ordered target contract used by one supervised ML dataset or model."""

    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DomainOfApplicability:
    """Training-domain bounds for deterministic OOD checks."""

    feature_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrainingDatasetSpec:
    """Machine-readable dataset description written next to ML datasets."""

    dataset_hash: str
    schema_version: str
    row_count: int
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    source_path: str


@dataclass(frozen=True, slots=True)
class MLModelRef:
    """Pointer to one serialized ML model artifact."""

    model_id: str
    role: str
    backend: str
    artifact_uri: str
    checksum: str
    training_data_hash: str
    validation_status: str = "ml-trained-local"


@dataclass(frozen=True, slots=True)
class PredictionWithUncertainty:
    """ML prediction payload kept separate from physical result files."""

    prediction: dict[str, float]
    uncertainty: dict[str, float]
    domain_score: float
    warnings: tuple[str, ...] = ()
    source: str = "ml_prediction"


@dataclass(frozen=True, slots=True)
class DatasetCard:
    """Small human-facing dataset-card payload."""

    dataset_hash: str
    row_count: int
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    source_path: str


@dataclass(frozen=True, slots=True)
class ModelCard:
    """Small human-facing model-card payload."""

    model_id: str
    model_type: str
    training_data_hash: str
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    validation_status: str


@dataclass(frozen=True, slots=True)
class MLValidationReport:
    """Validation metrics and status for one ML model/dataset pair."""

    validation_status: str
    metrics: dict[str, float]
    row_count: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ParameterProposal:
    """Offline ML proposal for thermo/barrier edits, never direct runtime replacement."""

    proposal_id: str
    proposal_status: str
    parameter_set_patch: dict[str, object]
    uncertainty: dict[str, float]
    domain_score: float
    validation_status: str = "provisional"


@dataclass(frozen=True, slots=True)
class TransientResidualReport:
    """Contract for neural-ODE-style transient residual calibration reports."""

    report_id: str
    validation_status: str
    trajectory_count: int
    metrics: dict[str, float]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class KMCEnsembleDatasetReport:
    """Contract for KMC ensemble-summary datasets."""

    dataset_id: str
    validation_status: str
    replicate_count: int
    target_family: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MLDatasetRowContract:
    """Named dataset-row contract used by validation tools and documentation."""

    name: str
    required_fields: tuple[str, ...]
    target_family: str
    status: str = "first-class"


@dataclass(frozen=True, slots=True)
class PhysicsConstraintSummaryRecord:
    """Machine-readable schema record for bounded ML physics-constraint checks."""

    schema_version: str
    passed: bool
    checks: dict[str, bool]
    warnings: tuple[str, ...] = ()


def _coerce_finite(value: object, *, field_name: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise ValueError(f"{field_name} must be a finite number")
        return float(default)
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a float, got bool")
    numeric = float(value)  # type: ignore[arg-type]
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return numeric


def _coerce_optional_finite(value: object, *, field_name: str) -> float | None:
    if value is None:
        return None
    return _coerce_finite(value, field_name=field_name)


def _coerce_float_tuple(value: object, *, field_name: str) -> tuple[float, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a sequence of floats")
    return tuple(_coerce_finite(item, field_name=field_name) for item in value)


def _coerce_float_dict(value: object, *, field_name: str) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return {
        str(key): _coerce_finite(val, field_name=f"{field_name}[{key!r}]")
        for key, val in value.items()
    }


def _sample_std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((item - mean) ** 2 for item in values) / (n - 1)
    return math.sqrt(max(0.0, var))


@dataclass(frozen=True, slots=True)
class MLIPModelOrigin:
    """Provenance of the offline foundation MLIP checkpoint and branch."""

    engine: str
    head: str | None = None
    task_name: str | None = None
    functional_ref: str = "RPBE"
    checkpoint_sha256: str = ""
    ensemble_size: int = 1
    latent_dim: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_engine = str(self.engine).strip().lower().replace("-", "_")
        if not norm_engine:
            raise ValueError("MLIPModelOrigin.engine must be non-empty")
        if norm_engine not in MLIP_SUPPORTED_ENGINES:
            raise ValueError(
                f"unsupported MLIP engine {self.engine!r}; expected one of {MLIP_SUPPORTED_ENGINES}"
            )
        object.__setattr__(self, "engine", norm_engine)
        if self.head is not None:
            head_str = str(self.head).strip()
            object.__setattr__(self, "head", head_str or None)
        if self.task_name is not None:
            task_str = str(self.task_name).strip()
            object.__setattr__(self, "task_name", task_str or None)
        object.__setattr__(self, "functional_ref", str(self.functional_ref).strip() or "RPBE")
        object.__setattr__(self, "checkpoint_sha256", str(self.checkpoint_sha256).strip())
        if isinstance(self.ensemble_size, bool) or int(self.ensemble_size) < 1:
            raise ValueError("MLIPModelOrigin.ensemble_size must be >= 1")
        object.__setattr__(self, "ensemble_size", int(self.ensemble_size))
        if self.latent_dim is not None:
            if isinstance(self.latent_dim, bool) or int(self.latent_dim) < 1:
                raise ValueError("MLIPModelOrigin.latent_dim must be >= 1")
            object.__setattr__(self, "latent_dim", int(self.latent_dim))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class MLIPSpeciesEntry:
    """Offline MLIP adsorption energy, corrections, variance, and latent embedding."""

    species: str
    adsorption_energy_ev: float
    ensemble_std_ev: float = 0.0
    zpe_ts_correction_ev: float = 0.0
    hbond_correction_ev: float = 0.0
    site_id: str = "default"
    site_weight: float = 1.0
    composition: dict[str, float] = field(default_factory=dict)
    latent_embedding: tuple[float, ...] = ()
    ood_score: float | None = None
    member_energies_ev: tuple[float, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sp = str(self.species).strip()
        if not sp:
            raise ValueError("MLIPSpeciesEntry.species must be non-empty")
        object.__setattr__(self, "species", sp)
        members = _coerce_float_tuple(
            self.member_energies_ev, field_name=f"member_energies_ev[{sp}]"
        )
        object.__setattr__(self, "member_energies_ev", members)
        ads_e = _coerce_finite(self.adsorption_energy_ev, field_name=f"adsorption_energy_ev[{sp}]")
        object.__setattr__(self, "adsorption_energy_ev", ads_e)
        std_val = _coerce_finite(self.ensemble_std_ev, field_name=f"ensemble_std_ev[{sp}]")
        if std_val == 0.0 and len(members) >= 2:
            std_val = _sample_std(members)
        if std_val < 0.0:
            raise ValueError(f"ensemble_std_ev for {sp!r} must be >= 0")
        object.__setattr__(self, "ensemble_std_ev", std_val)
        object.__setattr__(
            self,
            "zpe_ts_correction_ev",
            _coerce_finite(self.zpe_ts_correction_ev, field_name=f"zpe_ts_correction_ev[{sp}]"),
        )
        object.__setattr__(
            self,
            "hbond_correction_ev",
            _coerce_finite(self.hbond_correction_ev, field_name=f"hbond_correction_ev[{sp}]"),
        )
        object.__setattr__(self, "site_id", str(self.site_id).strip() or "default")
        weight = _coerce_finite(self.site_weight, field_name=f"site_weight[{sp}]")
        if weight < 0.0:
            raise ValueError(f"site_weight for {sp!r} must be >= 0")
        object.__setattr__(self, "site_weight", weight)
        object.__setattr__(
            self,
            "composition",
            _coerce_float_dict(self.composition, field_name=f"composition[{sp}]"),
        )
        object.__setattr__(
            self,
            "latent_embedding",
            _coerce_float_tuple(self.latent_embedding, field_name=f"latent_embedding[{sp}]"),
        )
        ood = _coerce_optional_finite(self.ood_score, field_name=f"ood_score[{sp}]")
        if ood is not None and ood < 0.0:
            raise ValueError(f"ood_score for {sp!r} must be >= 0")
        object.__setattr__(self, "ood_score", ood)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class MLIPReactionEntry:
    """Offline MLIP reaction/NEB barrier, committee spread, and TS latent embedding."""

    reaction: str
    barrier_ev: float
    reverse_barrier_ev: float | None = None
    prefactor: float | None = None
    reorganization_energy_ev: float | None = None
    ensemble_std_ev: float = 0.0
    ts_latent_embedding: tuple[float, ...] = ()
    ood_score: float | None = None
    member_barriers_ev: tuple[float, ...] = ()
    method: str = "mlip_neb"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rxn = str(self.reaction).strip()
        if not rxn:
            raise ValueError("MLIPReactionEntry.reaction must be non-empty")
        object.__setattr__(self, "reaction", rxn)
        members = _coerce_float_tuple(
            self.member_barriers_ev, field_name=f"member_barriers_ev[{rxn}]"
        )
        object.__setattr__(self, "member_barriers_ev", members)
        object.__setattr__(
            self,
            "barrier_ev",
            _coerce_finite(self.barrier_ev, field_name=f"barrier_ev[{rxn}]"),
        )
        object.__setattr__(
            self,
            "reverse_barrier_ev",
            _coerce_optional_finite(
                self.reverse_barrier_ev, field_name=f"reverse_barrier_ev[{rxn}]"
            ),
        )
        pref = _coerce_optional_finite(self.prefactor, field_name=f"prefactor[{rxn}]")
        if pref is not None and pref <= 0.0:
            raise ValueError(f"prefactor for {rxn!r} must be > 0")
        object.__setattr__(self, "prefactor", pref)
        lam = _coerce_optional_finite(
            self.reorganization_energy_ev, field_name=f"reorganization_energy_ev[{rxn}]"
        )
        if lam is not None and lam <= 0.0:
            raise ValueError(f"reorganization_energy_ev for {rxn!r} must be > 0")
        object.__setattr__(self, "reorganization_energy_ev", lam)
        std_val = _coerce_finite(self.ensemble_std_ev, field_name=f"ensemble_std_ev[{rxn}]")
        if std_val == 0.0 and len(members) >= 2:
            std_val = _sample_std(members)
        if std_val < 0.0:
            raise ValueError(f"ensemble_std_ev for {rxn!r} must be >= 0")
        object.__setattr__(self, "ensemble_std_ev", std_val)
        object.__setattr__(
            self,
            "ts_latent_embedding",
            _coerce_float_tuple(self.ts_latent_embedding, field_name=f"ts_latent_embedding[{rxn}]"),
        )
        ood = _coerce_optional_finite(self.ood_score, field_name=f"ood_score[{rxn}]")
        if ood is not None and ood < 0.0:
            raise ValueError(f"ood_score for {rxn!r} must be >= 0")
        object.__setattr__(self, "ood_score", ood)
        object.__setattr__(self, "method", str(self.method).strip() or "mlip_neb")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class MLIPCoadsorptionSample:
    """Offline MLIP differential coadsorption energy sample for interaction fitting."""

    coverages: dict[str, float]
    differential_shifts_ev: dict[str, float]
    reaction_barrier_shifts_ev: dict[str, float] = field(default_factory=dict)
    latent_embedding: tuple[float, ...] = ()
    ensemble_std_ev: float = 0.0
    site_id: str = "default"

    def __post_init__(self) -> None:
        covs = _coerce_float_dict(self.coverages, field_name="coadsorption coverages")
        if any(value < 0.0 or value > 1.0 + 1.0e-12 for value in covs.values()):
            raise ValueError("coadsorption coverages must lie in [0, 1]")
        object.__setattr__(self, "coverages", covs)
        object.__setattr__(
            self,
            "differential_shifts_ev",
            _coerce_float_dict(self.differential_shifts_ev, field_name="differential_shifts_ev"),
        )
        object.__setattr__(
            self,
            "reaction_barrier_shifts_ev",
            _coerce_float_dict(
                self.reaction_barrier_shifts_ev, field_name="reaction_barrier_shifts_ev"
            ),
        )
        object.__setattr__(
            self,
            "latent_embedding",
            _coerce_float_tuple(self.latent_embedding, field_name="coadsorption latent_embedding"),
        )
        std_val = _coerce_finite(self.ensemble_std_ev, field_name="coadsorption ensemble_std_ev")
        if std_val < 0.0:
            raise ValueError("coadsorption ensemble_std_ev must be >= 0")
        object.__setattr__(self, "ensemble_std_ev", std_val)
        object.__setattr__(self, "site_id", str(self.site_id).strip() or "default")


@dataclass(frozen=True, slots=True)
class MLIPFieldResponseEntry:
    """Offline MLIP electric-field response E(F) for Stark/double-layer parameter fitting."""

    target: str
    fields_v_per_angstrom: tuple[float, ...]
    energies_ev: tuple[float, ...]
    target_kind: str = "species"
    pzc_v: float = 0.0
    double_layer_thickness_angstrom: float = 1.0
    ensemble_std_ev: float = 0.0

    def __post_init__(self) -> None:
        tgt = str(self.target).strip()
        if not tgt:
            raise ValueError("MLIPFieldResponseEntry.target must be non-empty")
        object.__setattr__(self, "target", tgt)
        kind = str(self.target_kind).strip().lower()
        if kind not in {"species", "reaction_ts"}:
            raise ValueError("target_kind must be 'species' or 'reaction_ts'")
        object.__setattr__(self, "target_kind", kind)
        fields_vec = _coerce_float_tuple(
            self.fields_v_per_angstrom, field_name=f"fields_v_per_angstrom[{tgt}]"
        )
        energies_vec = _coerce_float_tuple(self.energies_ev, field_name=f"energies_ev[{tgt}]")
        if len(fields_vec) < 2 or len(fields_vec) != len(energies_vec):
            raise ValueError(
                f"MLIPFieldResponseEntry[{tgt}] requires >= 2 matching fields and energies"
            )
        object.__setattr__(self, "fields_v_per_angstrom", fields_vec)
        object.__setattr__(self, "energies_ev", energies_vec)
        object.__setattr__(self, "pzc_v", _coerce_finite(self.pzc_v, field_name=f"pzc_v[{tgt}]"))
        thickness = _coerce_finite(
            self.double_layer_thickness_angstrom,
            field_name=f"double_layer_thickness_angstrom[{tgt}]",
        )
        if thickness <= 0.0:
            raise ValueError(f"double_layer_thickness_angstrom for {tgt!r} must be > 0")
        object.__setattr__(self, "double_layer_thickness_angstrom", thickness)
        std_val = _coerce_finite(self.ensemble_std_ev, field_name=f"ensemble_std_ev[{tgt}]")
        if std_val < 0.0:
            raise ValueError(f"ensemble_std_ev for {tgt!r} must be >= 0")
        object.__setattr__(self, "ensemble_std_ev", std_val)


@dataclass(frozen=True, slots=True)
class MLIPBundle:
    """Engine-agnostic offline MLIP export consumed without runtime PyTorch dependencies."""

    bundle_id: str
    origin: MLIPModelOrigin
    schema_version: str = ML_MLIP_BUNDLE_SCHEMA_VERSION
    gas_references_ev: dict[str, float] = field(default_factory=dict)
    species: tuple[MLIPSpeciesEntry, ...] = ()
    reactions: tuple[MLIPReactionEntry, ...] = ()
    coadsorption_samples: tuple[MLIPCoadsorptionSample, ...] = ()
    field_responses: tuple[MLIPFieldResponseEntry, ...] = ()
    latent_reference_stats: dict[str, object] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bid = str(self.bundle_id).strip()
        if not bid:
            raise ValueError("MLIPBundle.bundle_id must be non-empty")
        object.__setattr__(self, "bundle_id", bid)
        ver = str(self.schema_version).strip()
        if ver != ML_MLIP_BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"MLIPBundle.schema_version must be {ML_MLIP_BUNDLE_SCHEMA_VERSION!r}; got {ver!r}"
            )
        object.__setattr__(self, "schema_version", ver)
        object.__setattr__(
            self,
            "gas_references_ev",
            _coerce_float_dict(self.gas_references_ev, field_name="gas_references_ev"),
        )
        object.__setattr__(self, "species", tuple(self.species))
        object.__setattr__(self, "reactions", tuple(self.reactions))
        object.__setattr__(self, "coadsorption_samples", tuple(self.coadsorption_samples))
        object.__setattr__(self, "field_responses", tuple(self.field_responses))
        object.__setattr__(self, "latent_reference_stats", dict(self.latent_reference_stats))
        object.__setattr__(self, "metadata", dict(self.metadata))


def _resolve_npz_vector(
    entry: Mapping[str, object],
    *,
    inline_key: str,
    npz_path_key: str,
    npz_array_key: str,
    base_path: Path | None,
    npz_cache: dict[Path, Any],
) -> tuple[float, ...]:
    inline = entry.get(inline_key)
    if inline is not None:
        return _coerce_float_tuple(inline, field_name=inline_key)
    raw_npz = entry.get(npz_path_key)
    raw_arr_key = entry.get(npz_array_key)
    if raw_npz is None:
        return ()
    import numpy as np

    target = Path(str(raw_npz))
    if not target.is_absolute() and base_path is not None:
        target = (base_path / target).resolve()
    archive = npz_cache.get(target)
    if archive is None:
        archive = np.load(target, allow_pickle=False)
        npz_cache[target] = archive
    key_name = str(raw_arr_key or "embedding")
    if key_name not in archive:
        raise KeyError(f"{target} does not contain array key {key_name!r}")
    row_index = entry.get("latent_row_index")
    arr = np.asarray(archive[key_name], dtype=float)
    vec = arr[int(row_index)] if row_index is not None else arr.reshape(-1)  # type: ignore[call-overload]
    return tuple(float(x) for x in vec.tolist())


def mlip_bundle_from_mapping(
    payload: Mapping[str, object],
    *,
    base_path: Path | None = None,
) -> MLIPBundle:
    """Deserialize an :class:`MLIPBundle` from a JSON mapping (and optional .npz arrays)."""

    raw_origin = payload.get("origin") or payload.get("engine")
    if isinstance(raw_origin, Mapping):
        origin = MLIPModelOrigin(
            engine=str(raw_origin.get("engine", "custom")),
            head=None if raw_origin.get("head") is None else str(raw_origin.get("head")),
            task_name=(
                None if raw_origin.get("task_name") is None else str(raw_origin.get("task_name"))
            ),
            functional_ref=str(raw_origin.get("functional_ref", "RPBE")),
            checkpoint_sha256=str(raw_origin.get("checkpoint_sha256", "")),
            ensemble_size=int(raw_origin.get("ensemble_size", 1)),
            latent_dim=(
                None
                if raw_origin.get("latent_dim") is None
                else int(raw_origin.get("latent_dim"))  # type: ignore[arg-type]
            ),
            metadata=(
                dict(raw_origin["metadata"])
                if isinstance(raw_origin.get("metadata"), Mapping)
                else {}
            ),
        )
    elif isinstance(raw_origin, str):
        origin = MLIPModelOrigin(engine=raw_origin)
    else:
        raise ValueError("MLIPBundle requires 'origin' or 'engine'")

    npz_cache: dict[Path, Any] = {}
    species_entries: list[MLIPSpeciesEntry] = []
    raw_species = payload.get("species", ())
    if isinstance(raw_species, Mapping):
        for sp_name, item in raw_species.items():
            if not isinstance(item, Mapping):
                raise TypeError(f"species entry for {sp_name!r} must be a mapping")
            site_items = item.get("sites")
            raw_list = (
                list(site_items)
                if isinstance(site_items, Sequence) and not isinstance(site_items, (str, bytes))
                else [item]
            )
            for row in raw_list:
                if not isinstance(row, Mapping):
                    raise TypeError(f"site entry for {sp_name!r} must be a mapping")
                emb = _resolve_npz_vector(
                    row,
                    inline_key="latent_embedding",
                    npz_path_key="latent_embedding_npz",
                    npz_array_key="latent_embedding_key",
                    base_path=base_path,
                    npz_cache=npz_cache,
                )
                members = _coerce_float_tuple(
                    row.get("member_energies_ev"), field_name="member_energies_ev"
                )
                ads_e = (
                    sum(members) / len(members)
                    if row.get("adsorption_energy_ev") is None and members
                    else row.get("adsorption_energy_ev")
                )
                species_entries.append(
                    MLIPSpeciesEntry(
                        species=str(row.get("species", sp_name)),
                        adsorption_energy_ev=ads_e,  # type: ignore[arg-type]
                        ensemble_std_ev=float(row.get("ensemble_std_ev", 0.0)),
                        zpe_ts_correction_ev=float(row.get("zpe_ts_correction_ev", 0.0)),
                        hbond_correction_ev=float(row.get("hbond_correction_ev", 0.0)),
                        site_id=str(row.get("site_id", "default")),
                        site_weight=float(row.get("site_weight", 1.0)),
                        composition=(
                            dict(row["composition"])
                            if isinstance(row.get("composition"), Mapping)
                            else {}
                        ),
                        latent_embedding=emb,
                        ood_score=_coerce_optional_finite(
                            row.get("ood_score"), field_name="ood_score"
                        ),
                        member_energies_ev=members,
                        metadata=(
                            dict(row["metadata"])
                            if isinstance(row.get("metadata"), Mapping)
                            else {}
                        ),
                    )
                )
    elif isinstance(raw_species, Sequence) and not isinstance(raw_species, (str, bytes)):
        for row in raw_species:
            if not isinstance(row, Mapping):
                raise TypeError("each MLIPBundle.species row must be a mapping")
            emb = _resolve_npz_vector(
                row,
                inline_key="latent_embedding",
                npz_path_key="latent_embedding_npz",
                npz_array_key="latent_embedding_key",
                base_path=base_path,
                npz_cache=npz_cache,
            )
            members = _coerce_float_tuple(
                row.get("member_energies_ev"), field_name="member_energies_ev"
            )
            ads_e = (
                sum(members) / len(members)
                if row.get("adsorption_energy_ev") is None and members
                else row.get("adsorption_energy_ev")
            )
            species_entries.append(
                MLIPSpeciesEntry(
                    species=str(row["species"]),
                    adsorption_energy_ev=ads_e,  # type: ignore[arg-type]
                    ensemble_std_ev=float(row.get("ensemble_std_ev", 0.0)),
                    zpe_ts_correction_ev=float(row.get("zpe_ts_correction_ev", 0.0)),
                    hbond_correction_ev=float(row.get("hbond_correction_ev", 0.0)),
                    site_id=str(row.get("site_id", "default")),
                    site_weight=float(row.get("site_weight", 1.0)),
                    composition=(
                        dict(row["composition"])
                        if isinstance(row.get("composition"), Mapping)
                        else {}
                    ),
                    latent_embedding=emb,
                    ood_score=_coerce_optional_finite(row.get("ood_score"), field_name="ood_score"),
                    member_energies_ev=members,
                    metadata=(
                        dict(row["metadata"]) if isinstance(row.get("metadata"), Mapping) else {}
                    ),
                )
            )
    else:
        raise TypeError("MLIPBundle.species must be a mapping or list")

    reaction_entries: list[MLIPReactionEntry] = []
    raw_reactions = payload.get("reactions", ())
    if isinstance(raw_reactions, Mapping):
        rxn_rows = [
            {"reaction": str(k), **dict(v)}
            for k, v in raw_reactions.items()
            if isinstance(v, Mapping)
        ]
    elif isinstance(raw_reactions, Sequence) and not isinstance(raw_reactions, (str, bytes)):
        rxn_rows = [dict(v) for v in raw_reactions if isinstance(v, Mapping)]
    else:
        raise TypeError("MLIPBundle.reactions must be a mapping or list")
    for row in rxn_rows:
        ts_emb = _resolve_npz_vector(
            row,
            inline_key="ts_latent_embedding",
            npz_path_key="ts_latent_embedding_npz",
            npz_array_key="ts_latent_embedding_key",
            base_path=base_path,
            npz_cache=npz_cache,
        )
        members = _coerce_float_tuple(
            row.get("member_barriers_ev"), field_name="member_barriers_ev"
        )
        barrier_val = (
            sum(members) / len(members)
            if row.get("barrier_ev") is None and members
            else row.get("barrier_ev")
        )
        reaction_entries.append(
            MLIPReactionEntry(
                reaction=str(row["reaction"]),
                barrier_ev=barrier_val,  # type: ignore[arg-type]
                reverse_barrier_ev=_coerce_optional_finite(
                    row.get("reverse_barrier_ev"), field_name="reverse_barrier_ev"
                ),
                prefactor=_coerce_optional_finite(row.get("prefactor"), field_name="prefactor"),
                reorganization_energy_ev=_coerce_optional_finite(
                    row.get("reorganization_energy_ev"), field_name="reorganization_energy_ev"
                ),
                ensemble_std_ev=float(row.get("ensemble_std_ev", 0.0)),
                ts_latent_embedding=ts_emb,
                ood_score=_coerce_optional_finite(row.get("ood_score"), field_name="ood_score"),
                member_barriers_ev=members,
                method=str(row.get("method", "mlip_neb")),
                metadata=dict(row["metadata"]) if isinstance(row.get("metadata"), Mapping) else {},
            )
        )

    coads_entries: list[MLIPCoadsorptionSample] = []
    raw_coads = payload.get("coadsorption_samples", ())
    if isinstance(raw_coads, Sequence) and not isinstance(raw_coads, (str, bytes)):
        for row in raw_coads:
            if not isinstance(row, Mapping):
                raise TypeError("each coadsorption_samples item must be a mapping")
            emb = _resolve_npz_vector(
                row,
                inline_key="latent_embedding",
                npz_path_key="latent_embedding_npz",
                npz_array_key="latent_embedding_key",
                base_path=base_path,
                npz_cache=npz_cache,
            )
            coads_entries.append(
                MLIPCoadsorptionSample(
                    coverages=dict(row.get("coverages", {})),
                    differential_shifts_ev=dict(row.get("differential_shifts_ev", {})),
                    reaction_barrier_shifts_ev=dict(row.get("reaction_barrier_shifts_ev", {})),
                    latent_embedding=emb,
                    ensemble_std_ev=float(row.get("ensemble_std_ev", 0.0)),
                    site_id=str(row.get("site_id", "default")),
                )
            )

    field_entries: list[MLIPFieldResponseEntry] = []
    raw_fields = payload.get("field_responses", ())
    if isinstance(raw_fields, Mapping):
        field_rows = [
            {"target": str(k), **dict(v)} for k, v in raw_fields.items() if isinstance(v, Mapping)
        ]
    elif isinstance(raw_fields, Sequence) and not isinstance(raw_fields, (str, bytes)):
        field_rows = [dict(v) for v in raw_fields if isinstance(v, Mapping)]
    else:
        raise TypeError("MLIPBundle.field_responses must be a mapping or list")
    for row in field_rows:
        field_entries.append(
            MLIPFieldResponseEntry(
                target=str(row["target"]),
                target_kind=str(row.get("target_kind", "species")),
                fields_v_per_angstrom=tuple(row.get("fields_v_per_angstrom", ())),
                energies_ev=tuple(row.get("energies_ev", ())),
                pzc_v=float(row.get("pzc_v", 0.0)),
                double_layer_thickness_angstrom=float(
                    row.get("double_layer_thickness_angstrom", 1.0)
                ),
                ensemble_std_ev=float(row.get("ensemble_std_ev", 0.0)),
            )
        )

    for archive in npz_cache.values():
        archive.close()

    raw_gas_refs = payload.get("gas_references_ev", {})
    raw_lat_stats = payload.get("latent_reference_stats")
    raw_meta = payload.get("metadata")
    return MLIPBundle(
        bundle_id=str(payload.get("bundle_id", "mlip_bundle_v1")),
        origin=origin,
        schema_version=str(payload.get("schema_version", ML_MLIP_BUNDLE_SCHEMA_VERSION)),
        gas_references_ev=(
            {str(k): float(cast(Any, v)) for k, v in raw_gas_refs.items()}
            if isinstance(raw_gas_refs, Mapping)
            else {}
        ),
        species=tuple(species_entries),
        reactions=tuple(reaction_entries),
        coadsorption_samples=tuple(coads_entries),
        field_responses=tuple(field_entries),
        latent_reference_stats=(
            {str(k): v for k, v in raw_lat_stats.items()}
            if isinstance(raw_lat_stats, Mapping)
            else {}
        ),
        metadata=(
            {str(k): v for k, v in raw_meta.items()} if isinstance(raw_meta, Mapping) else {}
        ),
    )


def mlip_bundle_to_mapping(bundle: MLIPBundle) -> dict[str, object]:
    """Serialize an :class:`MLIPBundle` into a deterministic JSON-compatible dict."""

    origin_payload: dict[str, object] = {
        "engine": bundle.origin.engine,
        "head": bundle.origin.head,
        "task_name": bundle.origin.task_name,
        "functional_ref": bundle.origin.functional_ref,
        "checkpoint_sha256": bundle.origin.checkpoint_sha256,
        "ensemble_size": bundle.origin.ensemble_size,
        "latent_dim": bundle.origin.latent_dim,
        "metadata": dict(bundle.origin.metadata),
    }
    return {
        "kind": "hetkin_ml_mlip_bundle",
        "schema_version": bundle.schema_version,
        "bundle_id": bundle.bundle_id,
        "origin": origin_payload,
        "gas_references_ev": dict(bundle.gas_references_ev),
        "species": [
            {
                "species": item.species,
                "adsorption_energy_ev": item.adsorption_energy_ev,
                "ensemble_std_ev": item.ensemble_std_ev,
                "zpe_ts_correction_ev": item.zpe_ts_correction_ev,
                "hbond_correction_ev": item.hbond_correction_ev,
                "site_id": item.site_id,
                "site_weight": item.site_weight,
                "composition": dict(item.composition),
                "latent_embedding": list(item.latent_embedding),
                "ood_score": item.ood_score,
                "member_energies_ev": list(item.member_energies_ev),
                "metadata": dict(item.metadata),
            }
            for item in bundle.species
        ],
        "reactions": [
            {
                "reaction": item.reaction,
                "barrier_ev": item.barrier_ev,
                "reverse_barrier_ev": item.reverse_barrier_ev,
                "prefactor": item.prefactor,
                "reorganization_energy_ev": item.reorganization_energy_ev,
                "ensemble_std_ev": item.ensemble_std_ev,
                "ts_latent_embedding": list(item.ts_latent_embedding),
                "ood_score": item.ood_score,
                "member_barriers_ev": list(item.member_barriers_ev),
                "method": item.method,
                "metadata": dict(item.metadata),
            }
            for item in bundle.reactions
        ],
        "coadsorption_samples": [
            {
                "coverages": dict(sample.coverages),
                "differential_shifts_ev": dict(sample.differential_shifts_ev),
                "reaction_barrier_shifts_ev": dict(sample.reaction_barrier_shifts_ev),
                "latent_embedding": list(sample.latent_embedding),
                "ensemble_std_ev": sample.ensemble_std_ev,
                "site_id": sample.site_id,
            }
            for sample in bundle.coadsorption_samples
        ],
        "field_responses": [
            {
                "target": item.target,
                "target_kind": item.target_kind,
                "fields_v_per_angstrom": list(item.fields_v_per_angstrom),
                "energies_ev": list(item.energies_ev),
                "pzc_v": item.pzc_v,
                "double_layer_thickness_angstrom": item.double_layer_thickness_angstrom,
                "ensemble_std_ev": item.ensemble_std_ev,
            }
            for item in bundle.field_responses
        ],
        "latent_reference_stats": dict(bundle.latent_reference_stats),
        "metadata": dict(bundle.metadata),
    }


def load_mlip_bundle(path_or_mapping: str | Path | Mapping[str, object]) -> MLIPBundle:
    """Load an :class:`MLIPBundle` from a JSON file or mapping."""

    if isinstance(path_or_mapping, Mapping):
        return mlip_bundle_from_mapping(path_or_mapping)
    source = Path(path_or_mapping)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"{source} must contain a JSON object")
    return mlip_bundle_from_mapping(raw, base_path=source.parent)


def write_mlip_bundle(bundle: MLIPBundle, output_path: str | Path) -> Path:
    """Write an :class:`MLIPBundle` to formatted JSON."""

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(mlip_bundle_to_mapping(bundle), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


DATASET_ROW_CONTRACTS = (
    MLDatasetRowContract(
        name="steady_state",
        required_fields=("case_id", "features", "targets", "source_status", "reference_status"),
        target_family="surface_coverages/net_rates/selectivity/current",
    ),
    MLDatasetRowContract(
        name="trajectory",
        required_fields=("case_id", "trajectory_id", "step", "time_s", "features", "targets"),
        target_family="coverage_time_series/event_counts",
        status="experimental",
    ),
    MLDatasetRowContract(
        name="reaction_parameter",
        required_fields=("case_id", "reaction_id", "features", "targets", "reference_status"),
        target_family="barrier/thermo/prefactor corrections",
        status="experimental",
    ),
)


_COMPAT_EXPORTS: dict[str, tuple[str, str]] = {
    "PhysicsConstraintReport": (".constraints", "PhysicsConstraintReport"),
    "RateProvider": (".providers", "RateProvider"),
    "SurrogatePredictor": (".providers", "SurrogatePredictor"),
    "ThermoProvider": (".providers", "ThermoProvider"),
}


def __getattr__(name: str) -> Any:
    target = _COMPAT_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name, __package__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "DatasetCard",
    "DomainOfApplicability",
    "ML_DATASET_SCHEMA_VERSION",
    "ML_ACTIVE_LEARNING_SCHEMA_VERSION",
    "ML_CONSTRAINT_SCHEMA_VERSION",
    "ML_MODEL_SCHEMA_VERSION",
    "ML_KMC_ENSEMBLE_SCHEMA_VERSION",
    "ML_MLIP_BUNDLE_SCHEMA_VERSION",
    "ML_PARAMETER_PROPOSAL_SCHEMA_VERSION",
    "ML_PREDICTION_SCHEMA_VERSION",
    "ML_TRANSIENT_REPORT_SCHEMA_VERSION",
    "ML_TRANSIENT_SCHEMA_VERSION",
    "ML_VALIDATION_STATUSES",
    "MLIP_SUPPORTED_ENGINES",
    "DATASET_ROW_CONTRACTS",
    "KMCEnsembleDatasetReport",
    "MLDatasetRowContract",
    "MLFeatureSpec",
    "MLIPCoadsorptionSample",
    "MLIPFieldResponseEntry",
    "MLIPModelOrigin",
    "MLIPReactionEntry",
    "MLIPSpeciesEntry",
    "MLIPBundle",
    "MLModelRef",
    "MLTargetSpec",
    "MLValidationReport",
    "ModelCard",
    "ParameterProposal",
    "PhysicsConstraintSummaryRecord",
    "PredictionWithUncertainty",
    "TrainingDatasetSpec",
    "TransientResidualReport",
    "load_mlip_bundle",
    "mlip_bundle_from_mapping",
    "mlip_bundle_to_mapping",
    "write_mlip_bundle",
]
